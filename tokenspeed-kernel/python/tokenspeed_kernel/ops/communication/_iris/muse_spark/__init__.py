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


"""Muse Spark's prepared TP4/TP8 policy and decoder fusions."""

import enum

import torch
import torch.distributed as dist
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.attention.mha import OwnerHeads
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    HeadNorm,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.ops.communication._iris import (
    HEAP_HEADROOM_BYTES,
    MIN_HEAP_BYTES,
    IrisGroup,
    allocation_bytes,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication._iris.all_gather import (
    IrisAllGather,
    all_gather_columns_can_run,
    iris_fused_lamport_allgather_rmsnorm,
    iris_fused_lamport_allgather_rmsnorm_mxfp4,
    iris_fused_pull_allgather_rmsnorm_mxfp4,
    iris_pull_allgather_rows,
)
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    ProducerAllReduce,
    iris_arch_policy,
)
from tokenspeed_kernel.ops.communication._iris.broadcast import IrisBroadcast
from tokenspeed_kernel.ops.communication._iris.muse_spark import pre_expert
from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
    gluon_rmsnorm_mxfp4_packet_gfx950,
    iris_fused_lamport_allgather_rmsnorm_mxfp4_topk,
    iris_fused_owned_mlp_boundary_allgather_rows,
    iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs,
    iris_pack_moe_inputs,
    iris_pull_allgather_moe_inputs,
)
from tokenspeed_kernel.ops.communication._iris.muse_spark.all_to_all import (
    iris_a2a_fp8_qkv,
    iris_a2a_heads_to_owners,
    iris_a2a_transpose_qkvg,
    iris_fused_a2a_transpose_qkvg_norm_rope,
    iris_join_owner_heads,
)
from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
    iris_fused_lamport_allreduce_muse_attntail,
    iris_fused_lamport_twoshot_muse_attntail,
    iris_fused_pull_allgather_muse_attntail,
    iris_fused_sliding_attention_twoshot_muse_attntail,
)
from tokenspeed_kernel.ops.communication._iris.muse_spark.column_split import (
    iris_column_routed_rmsnorm_sum_return,
    iris_pull_allgather_sorted_mxfp4_slices,
)
from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
    iris_columns_lamport_allgather_muse_moetail,
    iris_fused_gemv_lamport_allgather_muse_moetail,
    iris_parts_lamport_allgather_muse_moetail,
)
from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
    _MUSE_ROUTED_TOPK,
    iris_fused_lamport_allreduce_routed_rmsnorm_sum,
    iris_fused_lamport_column_routed_rmsnorm_sum,
    iris_fused_lamport_twoshot_routed_rmsnorm_sum,
    iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum,
    iris_fused_routed_rmsnorm_sum_lamport_allgather,
    iris_routed_rmsnorm_weighted_sum_write_through,
)
from tokenspeed_kernel.ops.communication._iris.payload import (
    PAYLOAD_BLOCK,
    encode_int8_block16,
)
from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
    iris_pull_reduce_scatter,
)
from tokenspeed_kernel.ops.communication.iris import IrisAllReduce
from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid
from tokenspeed_kernel.ops.moe import gather_moe_routes
from tokenspeed_kernel.platform import current_platform, pdl_enabled

if current_platform().is_cdna4:
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        get_config as mha_decode_config,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        gluon_rowcta_bf16_gemv_geometry_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_mm_a16w16_column_shard_gfx950,
        supports_gluon_mm_a16w16_column_shard_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        SKINNY_PARTIAL_M,
        compile_gluon_mm_a16w16_skinny_parts_gfx950,
        launch_gluon_mm_a16w16_skinny_parts_gfx950,
        supports_gluon_mm_a16w16_skinny_parts_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (
        sorted_route_capacity,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import SplitRoutePlan

_MUSE_BOUNDARY_MAX_ROWS = 26
# The extra three-stage mailbox costs 96 KiB per row on every rank.
# Keep TP8 at 7.5 MiB for up to ten 8-row verification requests. Extending
# to all 168 whole-shard rows would reserve 15.75 MiB even on smaller runs.
# Projection through normalization was faster at 32–80 rows on MI355X.
# Larger batches use the plain two-shot and a separate boundary.
_MUSE_TP8_TWOSHOT_BOUNDARY_MAX_ROWS = 80
_MUSE_WEIGHTED_BOUNDARY_MAX_ROWS = 25
_MUSE_BOUNDARY_WIDTH = 8192
# Workgroups that push each small-boundary row; one more waits and normalizes.
_MUSE_BOUNDARY_SENDERS = 8
# From this many rows, staggering each sender's peer order spreads link load.
_MUSE_BOUNDARY_ROTATE_MIN_ROWS = 5
# Largest row count for the fused routed Lamport when the TP8 Lamport two-shot
# is prepared; above it, the separate routed norm plus the two-shot is faster.
_MUSE_ROUTED_LAMPORT_TWO_SHOT_MAX_ROWS = 32
# From this many rows the one-shot routed sum multiplies and adds in the order
# of the separate routed norm and reduction (its PORTABLE_MATH form).
_MUSE_ROUTED_PORTABLE_MATH_MIN_ROWS = 17
_MUSE_ROW_BOUNDARY_MIN_ROWS = 512
_MUSE_OWNED_MIN_ROWS = 192
_MUSE_ROW_SCATTER_PROGRAMS = 24
# The int8-block16 pull moves 1.25 bytes an element instead of 2, so its
# 4096-element tiles cover twice the elements of the BF16 tiles and the payload
# is half as many tiles; it runs more programs to keep enough loads in flight.
_MUSE_INT8_SCATTER_PROGRAMS = 64
# Elements one encode program covers.
_MUSE_ENCODE_BLOCK = 4096
# Prefill collective payload encodings (``payload`` of the owned-row
# collectives): BF16 as produced, or INT8 codes with FP32 block-16 scales.
MUSE_PAYLOADS = ("bf16", "int8-block16")
_MUSE_ROW_GATHER_PROGRAMS = 128
_MUSE_OWNED_MLP_FUSED_PROGRAMS = 64
_MUSE_TOPK = _MUSE_ROUTED_TOPK
_MUSE_ROUTE_WIDTH = 4096
# Dedicated routed two-shot mailbox bounds:
# - TP4: 48 is the smallest 16-row-aligned capacity above the one-shot Lamport
#   cutoff (43 rows on the tested heap); 256 caps the 3-stage mailbox at 12 MiB.
# - TP8 EP8: 24-64 rows in multiples of 8 (caps the 3-stage mailbox at 3 MiB).
_MUSE_ROUTED_TWOSHOT_MIN_CAPACITY_ROWS = 48
_MUSE_ROUTED_TWOSHOT_MAX_ROWS = 256
_MUSE_ROUTED_TWOSHOT_MIN_CAPACITY_ROWS_TP8 = 24
# Group size -> (smallest capacity, most rows) of the routed two-shot.
_MUSE_ROUTED_TWOSHOT_ROWS = {
    4: (_MUSE_ROUTED_TWOSHOT_MIN_CAPACITY_ROWS, _MUSE_ROUTED_TWOSHOT_MAX_ROWS),
    8: (_MUSE_ROUTED_TWOSHOT_MIN_CAPACITY_ROWS_TP8, 64),
}
# TP8 column-owned completion beat token-owner scatter and gather through
# 64 rows in MI355X graph replay. Each extra row costs 366 KiB per rank.
_MUSE_COLUMN_ROUTES_MAX_ROWS = 64
_MUSE_EXPERTS = 256
_MUSE_INTERMEDIATE = 4096
# In an 8-rank gather of an 8192-token prefill's intermediate, 48-64
# programs were fastest; 256 were slower (more concurrent peer reads slowed
# the links).
_MUSE_INTERMEDIATE_GATHER_PROGRAMS = 64
# The routed norm is latency bound: 256 programs were close to the best grid
# from 192 to 8192 tokens.
_MUSE_COLUMN_NORM_PROGRAMS = 256
# Decode rows whose post-expert tail projects in the gather's senders (column
# GEMV) at TP8/TP4. Rows match the single-row tail bit for bit within 1-8 rows.
_MUSE_MOETAIL_MAX_ROWS = 8
# Rows of one sender block when the senders sum the skinny GEMM's partials.
_MUSE_MOETAIL_PARTS_BLOCK_M = 64


class _MoetailProjection(enum.Enum):
    """Who projects this rank's columns for the fused MLP boundary."""

    # The exchange launch's senders, with a column GEMV.
    GEMV = enum.auto()
    # A GEMM before the exchange launch, which reads the finished columns.
    COLUMNS = enum.auto()
    # The skinny GEMM's main launch; the senders sum its split-K partials.
    PARTIALS = enum.auto()


# Most decode rows of the fused sliding attention tail: 8 and 16 verify rows
# (one or two requests). Its two-shot shards rows, so rows are a multiple of 8.
_MUSE_ATTNTAIL_MAX_ROWS = 16
# The tail launch is one workgroup per compute unit; its LDS reservation
# keeps the attention splits' units free of senders.
_MUSE_ATTNTAIL_PROGRAMS = 256
# Columns one owner workgroup of the attention tail reduces (8 per rank).
_MUSE_ATTNTAIL_OWNER_COLUMNS = 128
_MUSE_ATTNTAIL_RESERVED_LDS = 128 * 1024
# Up to this many rows, projecting only this rank's column shard feeds the
# Lamport column-gather MLP boundary at TP8. 9-32 rows use the bitwise
# column-shard decode GEMM; 33-64 rows use gemm.mm on the column shard
# (summation-order change vs the replicated full-width GEMM, cutting
# post_expert_proj weight reads 8x and fusing the boundary).
_MUSE_MOETAIL_COLUMN_MAX_ROWS = 64
# Columns each column-input sender pushes per row: 64 BF16 columns, so every
# push instruction writes whole 128-byte lines.
_MUSE_MOETAIL_COLUMN_OUTPUTS = 64


class MuseIrisState:
    """Compose prepared generic collectives and the model's boundary storage.

    All layers reuse these buffers in stream order. Reductions and gathers can
    return borrowed activations. No borrowed producer-buffer or pull-scratch
    view, nor the ready flags guarding it, may be live across an ordinary
    reduction on the group, including one the backend runs for another
    caller through ProducerAllReduce.reduce_ordinary, or across a column
    gather another caller runs through the installed gather (a draft's
    capture sink gathers its context columns at a layer boundary).
    The generic all-reduce retains its independent-output contract.
    Expert TP and EP use the same owned-row token cutoffs; each owner
    holds ceil(global rows / world size) rows, with padding masked.

    Owned-row exit waits. Each owned-row reduce-scatter and row or MoE-input
    gather waits at entry until every peer has launched it, so every peer has
    finished its earlier launches, and with them its reads of this rank's
    buffers. The exit wait only covers the source the launch itself reads:
    with ``exit_wait=False`` a peer may still read that source after this
    rank's launch returns, until the group's next collective passes its entry
    wait. A decode layer writes nothing into the open source in that window
    (P = producer buffer, H = its midpoint, S = pull scratch):

        launch (source peers read)     local writes before the next launch
        attention RS  P[:rows * 8192]  MoE packet P[H:]  (rows * 8192 <= H)
        MoE-input AG  P[H:]            routed sum P[:rows * 4096], or route
                                       staging, or the intermediate slice
        route RS      route staging    owner norms; route staging is next
                                       written by the next layer's experts
        routed-sum RS P[:rows * 4096]  post-expert P[H:], next input S
        row AG        S                o_proj P[:rows * 8192], tap P[H:]

    The column-split expert exchange (``gather_expert_intermediate``, then
    ``column_routed_rmsnorm_sum``) follows the MoE-input AG in place of the
    route or routed-sum RS. Both wait at entry for every peer, so they close
    the packet, and both keep their exit waits.

    At TP4 (``_MUSE_OWNED_MIN_ROWS`` to ``_MUSE_ROUTED_TWOSHOT_MAX_ROWS`` rows,
    ``rows % 4 == 0``, BF16 payload), the fused Lamport two-shot branch of
    ``reduce_scatter_owned_routed_rmsnorm_sum`` has no entry wait, ignores
    ``exit_wait``, and leaves no open producer source: every rank owns rows and
    returns only after polling all three peers' data from this launch on the
    same stream (including graph replay), which closes the preceding MoE-input
    packet.

    The residual boundary writes the next layer's input rows straight into S
    (``acquire_owned_gather_source``) with write-through stores, so the row
    gather neither stages them nor releases them before publishing.

    So these five launches may skip their exit waits where
    ``can_skip_owned_exit_waits`` holds; only the waits go, so the sums, their
    order and the bits do not change. Rows may differ between launches: each
    launch's entry orders it after every peer's previous one whatever the
    rows. Flag counters: each launch adds one to its per-program counter at
    entry, and a reduce-scatter that waits at exit adds one more (the gathers
    wait at exit on a second flag block with the entry's epoch). Every rank
    makes the same ``exit_wait`` choice for a launch, so the counters stay
    equal across ranks; waits compare epochs modulo 2**32 and pass on any
    epoch at or past their own. A forward's last owned-row collective keeps
    its wait: ordinary reductions, gathers and later forwards write both
    buffers before their own entry. The state records the source a launch
    leaves open and raises if one of its own calls writes into it
    (``_check_local_write``), so such a sequence fails on its first run or
    capture instead of racing. Generic collectives the comm backend runs on
    this group share the producer buffer and pull scratch without that
    check: none may run between an exit-free launch and the group's next
    owned-row collective.
    """

    # This is the smallest tested size that sped up both full and sliding attention.
    FP8_QKV_MIN_ROWS = 8192

    @staticmethod
    def heap_bytes(
        max_numel: int,
        *,
        world_size: int,
        enable_lamport: bool,
        owned_route_max_rows: int,
        intermediate_gather_max_rows: int,
        int8_payloads: bool,
    ) -> int:
        rows = min(max_numel // _MUSE_BOUNDARY_WIDTH, _MUSE_BOUNDARY_MAX_ROWS)
        size = ProducerAllReduce.heap_bytes(
            max_numel, world_size=world_size, enable_lamport=enable_lamport
        ) + IrisAllGather.heap_bytes(world_size)
        if enable_lamport:
            size += IrisBroadcast.heap_bytes(max_numel)
        if rows:
            size += allocation_bytes(
                (3, world_size, rows, _MUSE_BOUNDARY_WIDTH), torch.bfloat16
            )
        if max_numel >= _MUSE_ROW_BOUNDARY_MIN_ROWS * _MUSE_BOUNDARY_WIDTH:
            size += allocation_bytes(
                (_MUSE_ROW_SCATTER_PROGRAMS, world_size), torch.uint32
            )
            size += allocation_bytes(
                (2, _MUSE_ROW_GATHER_PROGRAMS, world_size), torch.uint32
            )
            if int8_payloads:
                for shape, dtype in MuseIrisState._int8_payload_buffers(
                    max_numel, world_size
                ):
                    size += allocation_bytes(shape, dtype)
        if owned_route_max_rows:
            size += allocation_bytes(
                (owned_route_max_rows, _MUSE_TOPK, _MUSE_ROUTE_WIDTH), torch.bfloat16
            )
            size += allocation_bytes(
                (_MUSE_ROW_SCATTER_PROGRAMS, world_size), torch.uint32
            )
        if intermediate_gather_max_rows:
            for shape, dtype in MuseIrisState._intermediate_gather_buffers(
                intermediate_gather_max_rows, world_size
            ):
                size += allocation_bytes(shape, dtype)
        column_rows = MuseIrisState._column_routes_max_rows(
            max_numel,
            world_size=world_size,
            enable_lamport=enable_lamport,
            owned_route_max_rows=owned_route_max_rows,
        )
        if column_rows:
            size += allocation_bytes(
                (MuseIrisState._column_routes_words(column_rows, world_size),),
                torch.uint32,
            )
        if MuseIrisState._attntail_supported(world_size, enable_lamport):
            for shape, dtype in MuseIrisState._attntail_buffers(world_size):
                size += allocation_bytes(shape, dtype)
        twoshot_rows = MuseIrisState._twoshot_boundary_max_rows(
            max_numel, world_size=world_size, enable_lamport=enable_lamport
        )
        if twoshot_rows:
            size += allocation_bytes(
                MuseIrisState._twoshot_boundary_region_shape(twoshot_rows, world_size),
                torch.bfloat16,
            )
        routed_ts_rows = MuseIrisState._routed_twoshot_max_rows(
            max_numel,
            world_size=world_size,
            enable_lamport=enable_lamport,
            owned_route_max_rows=owned_route_max_rows,
        )
        if routed_ts_rows:
            size += allocation_bytes(
                MuseIrisState._routed_twoshot_region_shape(routed_ts_rows, world_size),
                torch.bfloat16,
            )
        return size

    @staticmethod
    def _routed_twoshot_max_rows(
        max_numel: int,
        *,
        world_size: int,
        enable_lamport: bool,
        owned_route_max_rows: int,
    ) -> int:
        """Most rows the fused TP4/TP8 routed Lamport two-shot serves, or 0."""
        # Sharded experts finish their routes in the owned-row sum and never
        # reach this reduction, which only sums whole local experts.
        if owned_route_max_rows:
            return 0
        if not (
            current_platform().is_cdna4 and world_size in (4, 8) and enable_lamport
        ):
            return 0
        two_shot = ProducerAllReduce.lamport_two_shot_capacity(
            max_numel, world_size=world_size, enable_lamport=enable_lamport
        )
        min_rows, cap = _MUSE_ROUTED_TWOSHOT_ROWS[world_size]
        rows = min(cap, two_shot // _MUSE_ROUTE_WIDTH // world_size * world_size)
        return rows if rows >= min_rows else 0

    def _routed_twoshot_serves(
        self,
        num_tokens: int,
        topk: int,
        width: int,
        weight_offset: float,
        row_stride: int,
    ) -> bool:
        """Whether the fused TP4/TP8 Lamport two-shot serves this routed-sum launch.

        Requires ``weight_offset == 1.0`` (matching the one-shot Lamport kernel
        so unused weight offsets do not add JIT specializations) and
        ``row_stride % 8 == 0`` (the kernel's 16-byte BF16 vector alignment).
        """
        return (
            self.world_size in (4, 8)
            and self.routed_twoshot_region is not None
            and self.routed_twoshot_epochs is not None
            and self.routed_twoshot_peers is not None
            and 0 < num_tokens <= self.routed_twoshot_max_rows
            and num_tokens % self.world_size == 0
            and topk == _MUSE_TOPK
            and width == _MUSE_ROUTE_WIDTH
            and weight_offset == 1.0
            and row_stride % 8 == 0
        )

    def _launch_routed_twoshot(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        num_tokens: int,
        eps: float,
        weight_offset: float,
        *,
        reduce_scatter_only: bool,
        compile_only: bool,
    ) -> None:
        assert self.routed_twoshot_region is not None
        assert self.routed_twoshot_epochs is not None
        assert self.routed_twoshot_peers is not None
        kernel = iris_fused_lamport_twoshot_routed_rmsnorm_sum
        args = (
            routes,
            route_map,
            route_weights,
            norm_weight,
            output,
            self.routed_twoshot_region,
            self.routed_twoshot_epochs,
            self.routed_twoshot_peers,
            num_tokens,
            routes.stride(0),
            eps,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=self.world_size,
            WIDTH=_MUSE_ROUTE_WIDTH,
            MAX_SHARD_ROWS=self.routed_twoshot_max_rows // self.world_size,
            WEIGHT_OFFSET=weight_offset,
            REDUCE_SCATTER_ONLY=reduce_scatter_only,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            WAIT_STORES=self._arch.wait_stores,
            num_warps=8,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(num_tokens,)](*args, **options)

    @staticmethod
    def _routed_twoshot_region_shape(
        max_rows: int, world_size: int
    ) -> tuple[int, int, int, int]:
        """Shape of the fused TP4/TP8 routed two-shot mailbox region."""
        return (3, 2, world_size, max_rows // world_size * _MUSE_ROUTE_WIDTH)

    @staticmethod
    def _twoshot_boundary_max_rows(
        max_numel: int, *, world_size: int, enable_lamport: bool
    ) -> int:
        """Last whole-row batch per rank in the fused two-shot window, or 0."""
        if not (
            current_platform().is_cdna4 and world_size in (4, 8) and enable_lamport
        ):
            return 0
        two_shot = ProducerAllReduce.lamport_two_shot_capacity(
            max_numel, world_size=world_size, enable_lamport=enable_lamport
        )
        rows = two_shot // _MUSE_BOUNDARY_WIDTH // world_size * world_size
        if world_size == 8:
            rows = min(rows, _MUSE_TP8_TWOSHOT_BOUNDARY_MAX_ROWS)
        return rows if rows > _MUSE_BOUNDARY_MAX_ROWS else 0

    @staticmethod
    def _twoshot_boundary_region_shape(
        max_rows: int, world_size: int
    ) -> tuple[int, int, int, int]:
        """Shape of the fused two-shot boundary's mailbox region.

        [stage][reduce-scatter, all-gather][source rank][shard], sized for
        max_rows rows.
        """
        return (3, 2, world_size, max_rows // world_size * _MUSE_BOUNDARY_WIDTH)

    @staticmethod
    def _int8_payload_buffers(
        max_numel: int, world_size: int
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """Return the int8-block16 payload buffers in allocation order.

        They are the codes and scales of a full producer payload, and the
        payload reduce-scatter's ready flags.
        """
        return (
            ((max_numel,), torch.int8),
            ((triton.cdiv(max_numel, PAYLOAD_BLOCK),), torch.float32),
            ((_MUSE_INT8_SCATTER_PROGRAMS, world_size), torch.uint32),
        )

    @staticmethod
    def _attntail_supported(world_size: int, enable_lamport: bool) -> bool:
        """Whether the fused sliding attention tail is prepared (TP8 gfx950)."""
        return current_platform().is_cdna4 and world_size == 8 and enable_lamport

    @staticmethod
    def _attntail_buffers(
        world_size: int,
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """Symmetric buffers of the fused attention tail, in allocation order:
        the two-shot region [stage][reduce-scatter, all-gather][source][shard]
        (column shards of [rows, 8192 / world_size]) and the tagged norm sums
        [column owner][row][4]."""
        shard = _MUSE_ATTNTAIL_MAX_ROWS * _MUSE_BOUNDARY_WIDTH // world_size
        owners = _MUSE_BOUNDARY_WIDTH // _MUSE_ATTNTAIL_OWNER_COLUMNS
        return (
            ((3, 2, world_size, shard), torch.bfloat16),
            ((owners, _MUSE_ATTNTAIL_MAX_ROWS, 4), torch.int64),
        )

    @staticmethod
    def _column_routes_max_rows(
        max_numel: int,
        *,
        world_size: int,
        enable_lamport: bool,
        owned_route_max_rows: int,
    ) -> int:
        """Most tokens the column-owned expert TP8 route completion serves, or 0.

        Keep smaller heaps within their two-shot window. A full two-shot
        heap also serves larger batches directly from route staging.
        """
        two_shot = ProducerAllReduce.lamport_two_shot_capacity(
            max_numel, world_size=world_size, enable_lamport=enable_lamport
        )
        if world_size != 8 or not owned_route_max_rows or not two_shot:
            return 0
        rows = two_shot // (_MUSE_TOPK * _MUSE_ROUTE_WIDTH)
        # The column finisher uses the full two-shot limit to decide when
        # to clear negative zero. Only a full heap may cross that limit.
        if two_shot == ProducerAllReduce.LAMPORT_TWO_SHOT_MAX_ELEMENTS:
            rows = max(rows, _MUSE_COLUMN_ROUTES_MAX_ROWS)
        return min(rows, owned_route_max_rows)

    @staticmethod
    def _column_routes_words(max_rows: int, world_size: int) -> int:
        """32-bit words of the column-owned route mailboxes.

        Per stage (of three): peers' partial slices of this rank's columns
        ``[world_size - 1][max_rows * 8 routes][slice]``, every rank's
        completed slices ``[world_size][max_rows * 8][slice]``, and FP32 sums
        of squares ``[max_rows][source][route][column owner]``.
        """
        route_words = _MUSE_ROUTE_WIDTH // 2
        stage = max_rows * (
            (2 * world_size - 1) * route_words + world_size * world_size * _MUSE_TOPK
        )
        return 3 * stage

    @staticmethod
    def _intermediate_gather_buffers(
        max_rows: int, world_size: int
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """Shapes of the column-split exchange buffers, in allocation order."""
        sorted_rows = sorted_route_capacity(max_rows, _MUSE_EXPERTS, _MUSE_TOPK)
        slice_width = _MUSE_INTERMEDIATE // world_size
        return (
            ((sorted_rows, slice_width // 2), torch.uint8),
            ((triton.cdiv(sorted_rows, 32) * 32, slice_width // 32), torch.uint8),
            ((max_rows * _MUSE_TOPK,), torch.float32),
            ((max_rows, _MUSE_ROUTE_WIDTH // world_size), torch.bfloat16),
            ((2, _MUSE_INTERMEDIATE_GATHER_PROGRAMS, world_size), torch.uint32),
            ((3, _MUSE_COLUMN_NORM_PROGRAMS, world_size), torch.uint32),
        )

    def __init__(
        self,
        all_reduce: IrisAllReduce,
        *,
        enable_lamport: bool,
        owned_route_max_rows: int,
        intermediate_gather_max_rows: int,
        int8_payloads: bool,
    ):
        self._arch = iris_arch_policy()
        self.all_reduce = all_reduce
        self.world_size = all_reduce.world_size
        self.enable_lamport = enable_lamport
        self.reduction = ProducerAllReduce(
            all_reduce.producer_pull, enable_lamport=enable_lamport
        )
        self.gather = IrisAllGather(all_reduce.producer)
        # The fused routed Lamport's bound against the separate routed norm
        # plus two-shot was measured at TP8; TP4 keeps the one-shot window.
        self.routed_lamport_max_rows = (
            _MUSE_ROUTED_LAMPORT_TWO_SHOT_MAX_ROWS
            if self.world_size == 8 and self.reduction.lamport_two_shot_max_numel
            else self.reduction.lamport_max_numel // _MUSE_ROUTE_WIDTH
        )
        peers = all_reduce.peers
        capacity = all_reduce.producer_direct_max_numel
        self.broadcast = IrisBroadcast(peers, capacity) if enable_lamport else None
        self.boundary_max_rows = min(
            capacity // _MUSE_BOUNDARY_WIDTH, _MUSE_BOUNDARY_MAX_ROWS
        )
        self.row_boundary_supported = (
            capacity >= _MUSE_ROW_BOUNDARY_MIN_ROWS * _MUSE_BOUNDARY_WIDTH
            and all_reduce.producer_pull.scratch.numel()
            >= triton.cdiv(_MUSE_ROW_BOUNDARY_MIN_ROWS, self.world_size)
            * _MUSE_BOUNDARY_WIDTH
        )
        # Three rotating Lamport slots per row; 0x8000 (negative zero) marks empty.
        self.boundary_mailbox = (
            peers.ctx.empty(
                (3, self.world_size, self.boundary_max_rows, _MUSE_BOUNDARY_WIDTH),
                dtype=all_reduce.dtype,
            )
            if self.boundary_max_rows
            else None
        )
        if self.boundary_mailbox is not None:
            self.boundary_mailbox.view(torch.int16).fill_(-32768)
        self.boundary_epochs = (
            torch.zeros(
                (self.boundary_max_rows, _MUSE_BOUNDARY_SENDERS + 1),
                dtype=torch.int32,
                device=peers.device,
            )
            if self.boundary_max_rows
            else None
        )
        self.row_scatter_flags = (
            peers.ctx.zeros(
                (_MUSE_ROW_SCATTER_PROGRAMS, self.world_size), dtype=torch.uint32
            )
            if self.row_boundary_supported
            else None
        )
        self.row_gather_flags = (
            peers.ctx.zeros(
                (2, _MUSE_ROW_GATHER_PROGRAMS, self.world_size), dtype=torch.uint32
            )
            if self.row_boundary_supported
            else None
        )
        # int8-block16 payloads of the owned-row collectives (payload.py): the
        # codes and scales peers pull instead of BF16 rows, and the ready
        # flags of their reduce-scatter's wider grid.
        self.payload_codes, self.payload_scales, self.payload_scatter_flags = (
            [
                peers.ctx.zeros(shape, dtype=dtype)
                for shape, dtype in self._int8_payload_buffers(
                    capacity, self.world_size
                )
            ]
            if int8_payloads and self.row_boundary_supported
            else (None, None, None)
        )
        # The token owners' gate columns for the attention heads they gate
        # themselves (owned_gate_columns); prepared on request because only
        # --owned-attention-output all-to-all uses it (prepare_owned_gate).
        self.owned_gate: torch.Tensor | None = None
        # Expert TP stages raw routes separately from the producer buffer.
        self.owned_route_max_rows = owned_route_max_rows
        # Expert TP8 stages routes once they outgrow the Lamport two-shot.
        # Both column and token owners can complete routes from this buffer.
        # For the overlapping rows the model selects column owners first.
        self.route_scatter_min_rows: int | None = (
            self.reduction.lamport_two_shot_max_numel
            // (_MUSE_TOPK * _MUSE_ROUTE_WIDTH)
            + 1
            if self.world_size == 8 and self.reduction.lamport_two_shot_max_numel
            else None
        )
        self.owned_route_input = (
            peers.ctx.empty(
                (owned_route_max_rows, _MUSE_TOPK, _MUSE_ROUTE_WIDTH),
                dtype=torch.bfloat16,
            )
            if owned_route_max_rows
            else None
        )
        self.owned_route_output = (
            torch.empty(
                (
                    triton.cdiv(owned_route_max_rows, self.world_size),
                    _MUSE_TOPK,
                    _MUSE_ROUTE_WIDTH,
                ),
                dtype=torch.bfloat16,
                device=peers.device,
            )
            if owned_route_max_rows
            else None
        )
        self.owned_route_scatter_flags = (
            peers.ctx.zeros(
                (_MUSE_ROW_SCATTER_PROGRAMS, self.world_size), dtype=torch.uint32
            )
            if owned_route_max_rows
            else None
        )
        # Expert TP prefill with the down projection split by output columns:
        # this rank's sorted intermediate slice, the per-route partial sums
        # of squares, and its normalized output columns, all read by peers.
        self.intermediate_gather_max_rows = intermediate_gather_max_rows
        # The exchange serves owned rows only.
        self.intermediate_gather_min_rows = _MUSE_OWNED_MIN_ROWS
        buffers = (
            [
                peers.ctx.zeros(shape, dtype=dtype)
                for shape, dtype in self._intermediate_gather_buffers(
                    intermediate_gather_max_rows, self.world_size
                )
            ]
            if intermediate_gather_max_rows
            else [None] * 6
        )
        (
            self.intermediate_slice,
            self.intermediate_slice_scales,
            self.route_partial_squares,
            self.route_column_sums,
            self.intermediate_gather_flags,
            self.column_norm_flags,
        ) = buffers
        # Small expert TP8 decode batches complete each route's 512-column
        # slice on its owner rank (see
        # reduce_column_routed_rmsnorm_sum).
        self.column_routes_max_rows = self._column_routes_max_rows(
            all_reduce.producer_direct_max_numel,
            world_size=self.world_size,
            enable_lamport=enable_lamport,
            owned_route_max_rows=owned_route_max_rows,
        )
        self.column_routes_region = None
        self.column_routes_epochs = None
        self.column_routes_peer_addresses = None
        if self.column_routes_max_rows:
            # 0x80000000 (BF16 pair +0, -0; FP32 -0.0) marks an empty word.
            self.column_routes_region = peers.ctx.empty(
                (
                    self._column_routes_words(
                        self.column_routes_max_rows, self.world_size
                    ),
                ),
                dtype=torch.int32,
            )
            self.column_routes_region.fill_(-(2**31))
            self.column_routes_epochs = torch.zeros(
                (self.column_routes_max_rows, self.world_size),
                dtype=torch.int32,
                device=peers.device,
            )
            offset = self.column_routes_region.data_ptr() - peers.addresses[peers.rank]
            self.column_routes_peer_addresses = tuple(
                base + offset for base in peers.addresses[: self.world_size]
            )
        # The fused sliding attention tail (sliding_attention_boundary).
        self.attntail_region = None
        self.attntail_region_peers = None
        self.attntail_sums = None
        self.attntail_sums_peers = None
        self.attention_buffer = None
        self.attntail_epochs = None
        self.attntail_counters = None
        if self._attntail_supported(self.world_size, enable_lamport):
            region_shape, sums_shape = (
                shape for shape, _ in self._attntail_buffers(self.world_size)
            )
            self.attntail_region = peers.ctx.empty(region_shape, dtype=torch.bfloat16)
            # Empty two-shot words: BF16 +0 below -0 (iris_lamport_twoshot_clear's marker).
            self.attntail_region.view(torch.int32).fill_(-(2**31))
            self.attntail_sums = peers.ctx.zeros(sums_shape, dtype=torch.int64)
            base = peers.addresses[peers.rank]
            self.attntail_region_peers = tuple(
                address + self.attntail_region.data_ptr() - base
                for address in peers.addresses[: self.world_size]
            )
            self.attntail_sums_peers = tuple(
                address + self.attntail_sums.data_ptr() - base
                for address in peers.addresses[: self.world_size]
            )
            # The merged attention rows of up to 16 tokens x 1024 columns as
            # local Lamport BF16 words (empty: -0.0 in both halves).
            self.attention_buffer = torch.full(
                (_MUSE_ATTNTAIL_MAX_ROWS * 512,),
                -2147450880,
                dtype=torch.int32,
                device=peers.device,
            )
            # One epoch word per workgroup; every launch advances all of them.
            self.attntail_epochs = torch.zeros(
                _MUSE_ATTNTAIL_PROGRAMS, dtype=torch.int32, device=peers.device
            )
            # Split arrival counters, reset by each row block's merging split.
            self.attntail_counters = torch.zeros(
                _MUSE_ATTNTAIL_MAX_ROWS // 8 * 2, dtype=torch.int32, device=peers.device
            )
        # The fused two-shot boundary (all_reduce_symmetric_boundary past the
        # one-shot's rows): its own mailbox region, so the plain two-shot's
        # region and stage counters stay untouched, one stage word per sender
        # program and one per (owner, row slot) finisher. Its senders cover
        # 2048 elements each, so they cannot share the plain two-shot's
        # per-128-element stage words.
        self.twoshot_boundary_max_rows = self._twoshot_boundary_max_rows(
            capacity, world_size=self.world_size, enable_lamport=enable_lamport
        )
        # Byte range [begin, end) of this rank's symmetric storage that peers
        # may still read: the source of the last owned-row collective launched
        # without its exit wait, until the next one launches (see "Owned-row
        # exit waits" above).
        self._unfinished_peer_reads: tuple[int, int] | None = None
        self.twoshot_boundary_region: torch.Tensor | None = None
        self.twoshot_boundary_peers: tuple[int, ...] | None = None
        self.twoshot_boundary_sender_epochs: torch.Tensor | None = None
        self.twoshot_boundary_finisher_epochs: torch.Tensor | None = None
        if self.twoshot_boundary_max_rows:
            self.twoshot_boundary_region = peers.ctx.empty(
                self._twoshot_boundary_region_shape(
                    self.twoshot_boundary_max_rows, self.world_size
                ),
                dtype=torch.bfloat16,
            )
            # Empty two-shot words: low half +0, high half -0 (0x80000000),
            # iris_lamport_twoshot_clear's marker.
            self.twoshot_boundary_region.view(torch.int32).fill_(-(2**31))
            base = peers.addresses[peers.rank]
            self.twoshot_boundary_peers = tuple(
                address + self.twoshot_boundary_region.data_ptr() - base
                for address in peers.addresses[: self.world_size]
            )
            self.twoshot_boundary_sender_epochs = torch.zeros(
                4 * (self.twoshot_boundary_max_rows // self.world_size),
                dtype=torch.int32,
                device=peers.device,
            )
            # [owner][row slot], row slot < max rows / world size.
            self.twoshot_boundary_finisher_epochs = torch.zeros(
                self.world_size * (self.twoshot_boundary_max_rows // self.world_size),
                dtype=torch.int32,
                device=peers.device,
            )
        self.routed_twoshot_max_rows = self._routed_twoshot_max_rows(
            capacity,
            world_size=self.world_size,
            enable_lamport=enable_lamport,
            owned_route_max_rows=owned_route_max_rows,
        )
        self.routed_twoshot_region: torch.Tensor | None = None
        self.routed_twoshot_peers: tuple[int, ...] | None = None
        self.routed_twoshot_epochs: torch.Tensor | None = None
        if self.routed_twoshot_max_rows:
            self.routed_twoshot_region = peers.ctx.empty(
                self._routed_twoshot_region_shape(
                    self.routed_twoshot_max_rows, self.world_size
                ),
                dtype=torch.bfloat16,
            )
            self.routed_twoshot_region.view(torch.int32).fill_(-(2**31))
            base = peers.addresses[peers.rank]
            self.routed_twoshot_peers = tuple(
                address + self.routed_twoshot_region.data_ptr() - base
                for address in peers.addresses[: self.world_size]
            )
            self.routed_twoshot_epochs = torch.zeros(
                self.routed_twoshot_max_rows,
                dtype=torch.int32,
                device=peers.device,
            )

    def reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reduce an ordinary tensor in place using the prepared TP4/TP8 policy.

        The policy is ProducerAllReduce.reduce_ordinary, the same one the
        backend uses for ordinary all-reduces on this group. Payloads past the
        producer buffer are reduced in capacity-sized chunks. Views of this
        state's symmetric storage, and unaligned views, which it declines,
        take run directly.
        """
        numel = tensor.numel()
        assert tensor.dtype == self.all_reduce.dtype and tensor.is_contiguous()
        # Ordinary reductions write the producer buffer and pull scratch.
        self._check_local_write(self.all_reduce.producer.data)
        self._check_local_write(self.all_reduce.producer_pull.scratch)
        capacity = self.all_reduce.producer_direct_max_numel
        capacity -= capacity % (self.world_size * 8)
        assert capacity > 0 and numel % (self.world_size * 8) == 0
        # Oversized full-row fallbacks retain Iris without growing prepared state.
        flat = tensor.view(-1)
        for begin in range(0, numel, capacity):
            chunk = flat[begin : begin + capacity]
            if self.reduction.can_reduce_ordinary(chunk, rccl_fallback=False):
                self.reduction.reduce_ordinary(chunk)
                continue
            reduced = self.reduction.run(chunk, chunk, chunk.numel())
            if reduced.data_ptr() != chunk.data_ptr():
                chunk.copy_(reduced[: chunk.numel()])
        return tensor

    def reduce_outputs(
        self, tensors: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Consume consecutive producer views and return borrowed reduced views."""
        assert self.all_reduce.owns_outputs(tensors)
        # The producer wrote these views; the pull also writes pull scratch.
        for tensor in tensors:
            self._check_local_write(tensor)
        self._check_local_write(self.all_reduce.producer_pull.scratch)
        shapes = tuple(tuple(t.shape) for t in tensors)
        numel = sum(t.numel() for t in tensors)
        if numel % (self.world_size * 8):
            return self.all_reduce.all_reduce_symmetric(tensors)
        reduced = self.reduction.run(
            self.all_reduce.producer.data, self.gather.output, numel
        )
        return self.all_reduce.producer.views(reduced, shapes)

    def can_use_owned_rows(self, rows: int) -> bool:
        """Check capacity for splitting token rows across the group."""
        local_elements = triton.cdiv(rows, self.world_size) * _MUSE_BOUNDARY_WIDTH
        return (
            self.row_boundary_supported
            and _MUSE_OWNED_MIN_ROWS <= rows
            and rows * _MUSE_BOUNDARY_WIDTH <= self.all_reduce.producer_direct_max_numel
            and local_elements <= self.all_reduce.producer_pull.scratch.numel()
            and self.all_reduce.producer_direct_max_numel // 2 + local_elements
            <= self.all_reduce.producer_direct_max_numel
        )

    def can_skip_owned_exit_waits(self, rows: int) -> bool:
        """Whether owned-row collectives of ``rows`` tokens may skip their exit waits.

        True when the attention reduce-scatter's source, the producer prefix
        of ``rows`` full rows, stays below the MoE packet and post-expert
        region at the producer midpoint (see "Owned-row exit waits"). The
        caller must also follow a decode layer's launch order and end the
        forward with a waiting collective.
        """
        return (
            self.can_use_owned_rows(rows)
            and rows * _MUSE_BOUNDARY_WIDTH
            <= self.all_reduce.producer_direct_max_numel // 2
        )

    @staticmethod
    def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
        """The bytes [begin, end) a strided view can touch."""
        begin = tensor.data_ptr()
        if tensor.numel() == 0:
            return begin, begin
        last = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        return begin, begin + (last + 1) * tensor.element_size()

    def _check_local_write(self, tensor: torch.Tensor) -> None:
        """Refuse a local write into the source peers may still read."""
        reads = self._unfinished_peer_reads
        if reads is None:
            return
        begin, end = self._byte_span(tensor)
        if begin < reads[1] and reads[0] < end:
            raise RuntimeError(
                "an owned-row collective skipped its exit wait, and this rank "
                "writes its source before the group's next collective; launch "
                "that collective with exit_wait=True"
            )

    def _record_peer_reads(self, source: torch.Tensor, exit_wait: bool) -> None:
        """Record what peers may still read once an owned-row launch returns.

        Its entry wait orders it after every peer's previous launch, which
        closes the source that launch left open.
        """
        self._unfinished_peer_reads = None if exit_wait else self._byte_span(source)

    def _int8_block16(self, payload: str) -> bool:
        """Whether an owned-row collective's payload travels as int8-block16.

        That is INT8 codes with block-16 scales; ``payload`` is one of
        MUSE_PAYLOADS.
        """
        if payload not in MUSE_PAYLOADS:
            raise ValueError(f"unknown collective payload {payload!r}")
        if payload == "int8-block16" and self.payload_codes is None:
            raise RuntimeError("int8-block16 payloads were not prepared")
        return payload == "int8-block16"

    def _encode_payload(self, tensor: torch.Tensor) -> None:
        """Encode a contiguous BF16 payload into the int8-block16 buffers."""
        elements = tensor.numel()
        assert elements % PAYLOAD_BLOCK == 0 and elements <= self.payload_codes.numel()
        self._check_local_write(self.payload_codes[:elements])
        encode_int8_block16[(triton.cdiv(elements, _MUSE_ENCODE_BLOCK),)](
            tensor,
            self.payload_codes,
            self.payload_scales,
            elements,
            BLOCK=_MUSE_ENCODE_BLOCK,
            num_warps=8,
        )

    def acquire_owned_qkvg_output(self, rows: int) -> torch.Tensor:
        """Borrow the producer prefix until the QKVG transpose has completed."""
        assert self.can_use_owned_rows(rows)
        local_rows = triton.cdiv(rows, self.world_size)
        elements = local_rows * 18432
        assert elements <= self.all_reduce.producer_direct_max_numel
        output = self.all_reduce.producer.data[:elements].view(local_rows, 18432)
        self._check_local_write(output)
        return output

    def all_to_all_transpose_qkvg(
        self, tensor: torch.Tensor, rows: int, *, payload: str, gate: bool
    ) -> torch.Tensor:
        """Turn owned token rows into this rank's Q/K/V/gate head shard for all tokens.

        The source must be the completed producer-direct QKVG projection. The
        result owns its storage; the transpose exit protects input reuse by O.
        ``payload`` (MUSE_PAYLOADS) is the encoding peers pull. ``gate``:
        return [rows, 18432 / world_size] Q/K/V/gate; otherwise
        [rows, 10240 / world_size] Q/K/V, the gate staying with the token
        owners (``owned_gate_columns``).
        """
        expected = self.acquire_owned_qkvg_output(rows)
        assert (
            tensor.shape == expected.shape and tensor.data_ptr() == expected.data_ptr()
        )
        assert tensor.is_contiguous() and tensor.dtype == torch.bfloat16
        assert tensor.device == self.all_reduce.device
        int8_block16 = self._int8_block16(payload)
        if int8_block16:
            self._encode_payload(tensor)
        # The exchange waits at exit.
        self._record_peer_reads(tensor, True)
        width = (18432 if gate else 10240) // self.world_size
        output = torch.empty(
            (rows, width), dtype=tensor.dtype, device=self.all_reduce.device
        )
        iris_a2a_transpose_qkvg[(_MUSE_ROW_GATHER_PROGRAMS,)](
            self.payload_codes if int8_block16 else tensor,
            self.payload_scales if int8_block16 else None,
            output,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
            RANK=self.all_reduce.rank_in_group,
            WIDTH=width,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            BLOCK=2048,
            NUM_WARPS=4,
            INT8_BLOCK16=int8_block16,
            num_warps=4,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        return output

    def can_return_owner_heads(self, rows: int) -> bool:
        """Whether equal shards of QKVG and all heads fit in the producer."""
        return (
            self.world_size == 4
            and rows % self.world_size == 0
            and self.can_use_owned_rows(rows)
            and rows // self.world_size * (18432 + _MUSE_BOUNDARY_WIDTH)
            <= self.all_reduce.producer_direct_max_numel
        )

    def can_exchange_fp8_qkv(self, rows: int) -> bool:
        # One K/V transfer tile covers 16 local rows on each of four ranks.
        return (
            rows >= self.FP8_QKV_MIN_ROWS
            and rows % 64 == 0
            and self.can_return_owner_heads(rows)
            # The largest AMD buffer offset is the last byte of the FP8 packet.
            and rows * 2560 < 2**31
        )

    def _owner_heads_buffer(self, rows: int) -> torch.Tensor:
        assert self.can_return_owner_heads(rows)
        local_rows = rows // self.world_size
        data = self.all_reduce.producer.data
        start = local_rows * 18432
        end = start + local_rows * _MUSE_BOUNDARY_WIDTH
        assert end <= self.all_reduce.producer_direct_max_numel <= data.numel()
        assert data.is_contiguous() and data.dtype == torch.bfloat16
        heads = data[start:end].view(local_rows, _MUSE_BOUNDARY_WIDTH)
        self._check_local_write(heads)
        return heads

    def all_to_all_fp8_qkv(
        self,
        projected: torch.Tensor,
        norm: HeadNorm,
        rotary: Rotary | None,
        cache: HeadKVCache,
    ) -> torch.Tensor:
        """Prepare each owner's four head bundles, then exchange one byte per element.

        The sender uses the same per-head prologue with dense temporary slots.
        The FP8 packet occupies the first ``rows * 2560`` bytes of the return buffer.
        The gate stays live in the projection.
        """
        rows = cache.slots.numel()
        assert self.can_exchange_fp8_qkv(rows) and cache.scales is None
        expected = self.acquire_owned_qkvg_output(rows)
        assert (
            projected.shape == expected.shape
            and projected.data_ptr() == expected.data_ptr()
        )
        assert projected.is_contiguous() and projected.dtype == torch.bfloat16
        packet = (
            self._owner_heads_buffer(rows)
            .view(torch.float8_e4m3fn)
            .view(-1)[: rows * 2560]
        )
        query = packet[: rows * 2048].view(rows, 2048)
        key, value = packet[rows * 2048 :].view(2, rows, 4, 64).unbind()
        local = HeadKVCache(
            key, value, None, torch.arange(rows, device=projected.device)
        )
        q, k, v = projected.view(rows, 4608)[:, :2560].split((2048, 256, 256), dim=1)
        prepared = gqa_prologue(
            q,
            k,
            v,
            norm=norm,
            rotary=rotary,
            cache=local,
            query_dtype=torch.bfloat16,
            return_kv=False,
            solution=None,
            override=None,
        )
        # Preserve the BF16 rounding before the backend's FP8 query cast.
        query.copy_(prepared.q)
        output = torch.empty_like(query)
        self._record_peer_reads(packet, True)
        iris_a2a_fp8_qkv[(_MUSE_ROW_GATHER_PROGRAMS,)](
            packet.view(torch.int32),
            output.view(torch.int32),
            cache.k_cache.view(torch.int32),
            cache.v_cache.view(torch.int32),
            cache.slots,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[:4],
            rows // 4,
            RANK=self.all_reduce.rank_in_group,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            NUM_WARPS=4,
            WAIT_VMEM=self._arch.wait_vmem,
            num_warps=4,
        )
        return output

    def acquire_owner_heads(self, rows: int) -> OwnerHeads:
        """Borrow a return destination after the QKVG transpose's exit wait.

        On TP4 the QKVG projection and returned heads fit side by side in
        the producer. Keep the projection's gate columns live until gating,
        and consume the result before reusing the producer. The next
        transpose must wait for every owner before the next peer store.
        """
        heads = self._owner_heads_buffer(rows)
        # Resolve from this invocation's live heap. Only the addresses,
        # never the peer directory or a captured graph, travel to attention.
        rank = self.all_reduce.rank_in_group
        heaps = self.all_reduce.peers.addresses[: self.world_size]
        column = rank * (_MUSE_BOUNDARY_WIDTH // self.world_size)
        offset = heads.data_ptr() - heaps[rank] + column * heads.element_size()
        addresses = tuple(base + offset for base in heaps)
        assert len(set(addresses)) == self.world_size
        assert all(p > 2**32 and p % 32 == 0 for p in addresses)
        return OwnerHeads(addresses, heads, self._wait_owner_heads)

    def _wait_owner_heads(self) -> None:
        """Join the peer writes with the same two epochs as the return exchange."""
        self._join_owner_heads(compile_only=False)
        self._record_peer_reads(self.all_reduce.producer.data, True)

    def _join_owner_heads(self, *, compile_only: bool) -> None:
        args = (
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            NUM_WARPS=4,
            WAIT_VMEM=self._arch.wait_vmem,
            num_warps=4,
        )
        if compile_only:
            iris_join_owner_heads.warmup(*args, grid=(1,), **options)
        else:
            iris_join_owner_heads[(_MUSE_ROW_GATHER_PROGRAMS,)](*args, **options)

    def prepare_owned_gate(self) -> None:
        """Allocate the token owners' gate buffer once, for every row count
        the owned-row layout serves.

        Called while the model prepares its collectives, before the KV cache
        is sized, so each layer's gate reuses this storage instead of
        allocating its own: [ceil(owned-row limit / world_size), 8192] BF16.
        """
        if self.owned_gate is not None:
            return
        # Startup's largest forward can exceed the owned-row capacity.
        if self.world_size == 4:
            self._join_owner_heads(compile_only=True)
        max_rows = self.all_reduce.producer_direct_max_numel // _MUSE_BOUNDARY_WIDTH
        self.owned_gate = torch.empty(
            (triton.cdiv(max_rows, self.world_size), _MUSE_BOUNDARY_WIDTH),
            dtype=torch.bfloat16,
            device=self.all_reduce.device,
        )

    def warmup_owner_head_gate(self, eps: float) -> None:
        """Warm the gate on one local row of the initialized producer.

        Triton specializes both inputs on whether their storage fits in
        2 GiB. Other reservations can take the shared heap past that limit
        even when the ordinary exchange and copied gate fit.
        The TP4 gate uses 32 local heads of width 64.

        Args:
            eps: The attention layers' RMSNorm epsilon. It must match the
                serving value because Triton specializes the kernel on it.
        """
        rows = _MUSE_OWNED_MIN_ROWS
        if not self.can_return_owner_heads(rows):
            return
        projection = self.acquire_owned_qkvg_output(rows).view(-1, 4608)
        heads = self.acquire_owner_heads(rows).output.view(-1, 2048)
        out = self.acquire_owned_gate(rows).view(-1, 2048)
        weightless_rmsnorm_gated_sigmoid(
            heads[:1], projection[:1, 2560:], 32, 64, eps, pdl_enabled(), out=out[:1]
        )

    def acquire_owned_gate(self, rows: int) -> torch.Tensor:
        """Borrow the token owners' gate rows, [ceil(rows / world_size), 8192].

        A view of the buffer ``prepare_owned_gate`` allocated; every layer
        reuses it, so consume it before the next layer's attention.
        """
        assert self.owned_gate is not None and self.can_use_owned_rows(rows)
        return self.owned_gate[: triton.cdiv(rows, self.world_size)]

    def owned_gate_columns(self, tensor: torch.Tensor, rows: int) -> torch.Tensor:
        """Copy this rank's owned rows of every rank's gate out of the QKVG
        projection, for the owner to gate the heads ``all_to_all_heads_to_owners``
        returns.

        tensor is the producer-direct QKVG projection the transposes read
        (``acquire_owned_qkvg_output``); the copy outlives the producer's
        reuse. Returns the ``acquire_owned_gate`` view [ceil(rows /
        world_size), 8192], rank r's gate at columns r * 8192 / world_size
        like the returned heads, zero padding rows (their heads are zero too).
        """
        local_rows = triton.cdiv(rows, self.world_size)
        assert tensor.shape == (local_rows, 18432) and tensor.is_contiguous()
        bundles = tensor.view(local_rows, self.world_size, 18432 // self.world_size)
        gate = self.acquire_owned_gate(rows)
        gate.view(local_rows, self.world_size, -1).copy_(
            bundles[:, :, 10240 // self.world_size :]
        )
        valid = max(
            0, min(local_rows, rows - self.all_reduce.rank_in_group * local_rows)
        )
        gate[valid:].zero_()
        return gate

    def all_to_all_heads_to_owners(
        self, heads: torch.Tensor, rows: int
    ) -> torch.Tensor:
        """Turn this rank's attention heads of all rows into owned rows of all heads.

        heads is BF16 [rows, 8192 / world_size], this rank's attention output. Returns [ceil(rows / world_size), 8192] for this rank's token
        rows, rank r's heads at columns r * 8192 / world_size, zero padding
        rows: the input of the full output projection on the token owner.
        The heads pass through the producer prefix, which the exchange's exit
        frees for the next producer.
        """
        if not self.can_use_owned_rows(rows):
            raise ValueError(
                f"all_to_all_heads_to_owners: {rows} rows are outside the owned-row "
                f"layout this state was prepared for"
            )
        width = _MUSE_BOUNDARY_WIDTH // self.world_size
        if heads.shape != (rows, width) or heads.dtype != torch.bfloat16:
            raise ValueError(
                f"all_to_all_heads_to_owners: heads must be BF16 [{rows}, {width}], "
                f"got {heads.dtype} {tuple(heads.shape)}"
            )
        assert heads.device == self.all_reduce.device
        source = self.all_reduce.producer.data[: rows * width].view(rows, width)
        self._check_local_write(source)
        source.copy_(heads)
        # The exchange waits at exit.
        self._record_peer_reads(source, True)
        local_rows = triton.cdiv(rows, self.world_size)
        output = torch.empty(
            (local_rows, _MUSE_BOUNDARY_WIDTH),
            dtype=heads.dtype,
            device=self.all_reduce.device,
        )
        valid = max(
            0, min(local_rows, rows - self.all_reduce.rank_in_group * local_rows)
        )
        # The exchange leaves padding rows unwritten; zeros keep their
        # projection finite.
        output[valid:].zero_()
        # One wave covers 64 lanes x 8 BF16 of a row.
        num_warps = width // 512
        iris_a2a_heads_to_owners[(_MUSE_ROW_GATHER_PROGRAMS,)](
            source,
            output,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
            RANK=self.all_reduce.rank_in_group,
            WIDTH=width,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        return output

    def all_to_all_transpose_qkvg_norm_rope(
        self,
        tensor: torch.Tensor,
        rows: int,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        eps: float,
        q_scale: float,
        *,
        payload: str,
        gate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return owned QKVG as contiguous, normalized prefill Q/K and V/gate.

        PagedAttention stores these prepared K/V rows through its prologue.
        Peer reads finish before the output projection reuses the input.
        ``payload`` (MUSE_PAYLOADS) is the encoding peers pull. Without
        ``gate`` the gate is not exchanged and comes back None; the token
        owners keep it (``owned_gate_columns``).
        """
        expected = self.acquire_owned_qkvg_output(rows)
        assert (
            tensor.shape == expected.shape and tensor.data_ptr() == expected.data_ptr()
        )
        assert tensor.is_contiguous() and tensor.dtype == torch.bfloat16
        assert tensor.device == self.all_reduce.device
        assert positions.shape == (rows,) and positions.is_contiguous()
        assert (
            positions.dtype in (torch.int32, torch.int64)
            and positions.device == self.all_reduce.device
        )
        assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] in (0, 64)
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.device == self.all_reduce.device
        int8_block16 = self._int8_block16(payload)
        if int8_block16:
            self._encode_payload(tensor)
        # The exchange waits at exit.
        self._record_peer_reads(tensor, True)
        outputs = tuple(
            torch.empty(
                (rows, width // self.world_size),
                dtype=tensor.dtype,
                device=self.all_reduce.device,
            )
            for width in ((8192, 1024, 1024, 8192) if gate else (8192, 1024, 1024))
        ) + (() if gate else (None,))
        iris_fused_a2a_transpose_qkvg_norm_rope[(_MUSE_ROW_GATHER_PROGRAMS,)](
            self.payload_codes if int8_block16 else tensor,
            self.payload_scales if int8_block16 else None,
            *outputs,
            positions,
            cos_sin_cache,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
            RANK=self.all_reduce.rank_in_group,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            ROPE=cos_sin_cache.shape[1] == 64,
            GATE=gate,
            EPS=eps,
            Q_SCALE=q_scale,
            NUM_WARPS=8,
            INT8_BLOCK16=int8_block16,
            num_warps=8,
            enable_fp_fusion=False,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        return outputs

    def acquire_owned_post_expert_output(self, rows: int, width: int) -> torch.Tensor:
        """Borrow the producer buffer after the region holding pre-expert rows."""
        assert self.can_use_owned_rows(rows) and width == _MUSE_BOUNDARY_WIDTH
        local_rows = triton.cdiv(rows, self.world_size)
        start = self.all_reduce.producer_direct_max_numel // 2
        output = self.all_reduce.producer.data[start : start + local_rows * width].view(
            local_rows, width
        )
        self._check_local_write(output)
        return output

    def reduce_scatter_owned_rows(
        self, tensor: torch.Tensor, *, payload: str, exit_wait: bool
    ) -> torch.Tensor:
        """Reduce full BF16 rows onto their token owners.

        ``payload`` (MUSE_PAYLOADS) is the encoding peers pull. ``exit_wait``
        finishes every peer's reads of the producer rows before returning;
        without it see "Owned-row exit waits" (BF16 payloads only).
        """
        rows, width = tensor.shape
        assert self.can_use_owned_rows(rows) and width in (4096, 8192)
        assert tensor.is_contiguous() and tensor.dtype == torch.bfloat16
        assert tensor.device == self.all_reduce.device
        int8_block16 = self._int8_block16(payload)
        source = self.all_reduce.producer.data[: tensor.numel()]
        if int8_block16:
            self._encode_payload(tensor)
        else:
            # Also when a producer wrote the rows in place: its write must not
            # have overwritten a source peers may still read.
            self._check_local_write(source)
            if tensor.data_ptr() != source.data_ptr():
                source.copy_(tensor.view(-1))
        return self._pull_reduce_scatter(
            rows,
            width,
            int8_block16=int8_block16,
            writes_through=False,
            exit_wait=exit_wait,
        )

    def _pull_reduce_scatter(
        self,
        rows: int,
        width: int,
        *,
        int8_block16: bool,
        writes_through: bool,
        exit_wait: bool,
    ) -> torch.Tensor:
        """Reduce producer BF16 rows, or their int8-block16 payload, to owners.

        Each token owner receives its rows' sums in pull scratch. The sums are
        stored after the entry wait, when no peer reads this rank's scratch.
        """
        if int8_block16 and not exit_wait:
            raise ValueError("int8-block16 reduce-scatters wait at exit")
        self._record_peer_reads(
            self.all_reduce.producer.data[: rows * width], exit_wait
        )
        local_rows = triton.cdiv(rows, self.world_size)
        output = self.all_reduce.producer_pull.scratch[: local_rows * width].view(
            local_rows, width
        )
        self._launch_pull_reduce_scatter(
            output,
            rows,
            width,
            int8_block16=int8_block16,
            writes_through=writes_through,
            exit_wait=exit_wait,
            compile_only=False,
        )
        return output

    def _launch_pull_reduce_scatter(
        self,
        output: torch.Tensor,
        rows: int,
        width: int,
        *,
        int8_block16: bool,
        writes_through: bool,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_pull_reduce_scatter
        programs = (
            _MUSE_INT8_SCATTER_PROGRAMS if int8_block16 else _MUSE_ROW_SCATTER_PROGRAMS
        )
        args = (
            self.payload_codes if int8_block16 else self.all_reduce.producer.data,
            self.payload_scales if int8_block16 else None,
            output,
            self.payload_scatter_flags if int8_block16 else self.row_scatter_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=width,
            # One int8-block16 tile moves the bytes of a 2048-element BF16 one.
            BLOCK=4096 if int8_block16 else 2048,
            PROGRAMS=programs,
            NUM_WARPS=4,
            EXIT_BARRIER=exit_wait,
            PRODUCER_WRITES_THROUGH=writes_through,
            INT8_BLOCK16=int8_block16,
            num_warps=4,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(programs,)](*args, **options)

    def acquire_owned_route_input(self, rows: int) -> torch.Tensor:
        """Borrow BF16 ``[rows * 8, 4096]`` route staging for an expert producer.

        Write it on the stream of the next ``reduce_scatter_owned_routes``, which
        then skips staging.
        """
        assert 0 < rows <= self.owned_route_max_rows
        staged = self.owned_route_input[:rows]
        self._check_local_write(staged)
        return staged.view(rows * _MUSE_TOPK, _MUSE_ROUTE_WIDTH)

    def reduce_scatter_owned_routes(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        rows: int,
        *,
        exit_wait: bool,
    ) -> torch.Tensor:
        """Sum expert TP route partials onto token owners before route norms.

        ``routes`` holds this rank's partial outputs; ``route_map`` maps
        canonical token/route order to its rows, else ``routes`` is canonical
        and contiguous; an ``acquire_owned_route_input`` view skips staging, other
        overlapping sources are rejected. Returns borrowed BF16 ``[ceil(rows/P), 8, 4096]``
        routes with zero padding rows; consume them before the next call.
        ``exit_wait`` finishes peers' reads of the route staging before
        returning; without it see "Owned-row exit waits".
        """
        assert 0 < rows <= self.owned_route_max_rows
        assert (
            routes.dtype == torch.bfloat16 and routes.device == self.all_reduce.device
        )
        staged = self.owned_route_input[:rows]
        self._check_local_write(staged)
        if route_map is None:
            assert routes.is_contiguous() and routes.numel() == staged.numel()
            if routes.data_ptr() != staged.data_ptr():
                size = staged.numel() * staged.element_size()
                if (
                    routes.data_ptr() < staged.data_ptr() + size
                    and staged.data_ptr() < routes.data_ptr() + size
                ):
                    raise ValueError("route staging must not overlap its source")
                staged.copy_(routes.view_as(staged))
        else:
            gather_moe_routes(
                routes, route_map, rows, _MUSE_TOPK, _MUSE_ROUTE_WIDTH, output=staged
            )
        output = self.owned_route_output[: triton.cdiv(rows, self.world_size)]
        self._record_peer_reads(staged, exit_wait)
        self._launch_route_scatter(
            staged, output, rows, exit_wait=exit_wait, compile_only=False
        )
        return output

    def _launch_route_scatter(
        self,
        staged: torch.Tensor,
        output: torch.Tensor,
        rows: int,
        *,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_pull_reduce_scatter
        args = (
            staged,
            None,
            output,
            self.owned_route_scatter_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        # Partition whole tokens: all eight routes must reach the same owner.
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=_MUSE_TOPK * _MUSE_ROUTE_WIDTH,
            BLOCK=2048,
            PROGRAMS=_MUSE_ROW_SCATTER_PROGRAMS,
            NUM_WARPS=4,
            EXIT_BARRIER=exit_wait,
            PRODUCER_WRITES_THROUGH=False,
            INT8_BLOCK16=False,
            num_warps=4,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_ROW_SCATTER_PROGRAMS,)](*args, **options)

    def split_routed_sum(
        self,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        stream: torch.cuda.Stream,
        *,
        compile_only: bool,
    ) -> "SplitRoutePlan | None":
        """Prepare two waiting BF16 pulls into adjacent halves of pull scratch.

        All ranks must agree on the expert layout before requesting a split.
        Each pass writes the same producer prefix. The consumer stream orders
        the first pull's exit wait before the second pass overwrites it.
        """
        rows = route_weights.shape[0]
        half_rows = rows // 2
        owner_rows = rows // 4
        half_owner_rows = owner_rows // 2
        if not (
            rows in (16384, 24576)
            and self.world_size == 4
            and self.can_use_owned_rows(rows)
            and self.can_use_owned_rows(half_rows)
            and route_weights.shape == (rows, 8)
            and route_weights.dtype == torch.float32
            and route_weights.is_contiguous()
            and norm_weight.shape == (4096,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
            and norm_weight.device
            == route_weights.device
            == stream.device
            == self.all_reduce.device
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None

        producer = self.all_reduce.producer.data
        source = producer[: half_rows * 4096]
        output = self.all_reduce.producer_pull.scratch[: owner_rows * 4096].view(
            owner_rows, 4096
        )
        self._check_local_write(source)
        self._check_local_write(output)

        def consume(
            routes: torch.Tensor, route_map: torch.Tensor, half: int
        ) -> torch.Tensor:
            if half == 0:
                assert (
                    routes.shape == (rows * 8, 4096) and routes.dtype == torch.bfloat16
                )
                assert route_map.shape == (rows * 8,) and route_map.dtype == torch.int32
                for value in (routes, route_map, route_weights, norm_weight):
                    assert (
                        value.device == self.all_reduce.device and value.is_contiguous()
                    )
                    begin, end = self._byte_span(value)
                    for buffer in (source, output):
                        lo, hi = self._byte_span(buffer)
                        assert (
                            end <= lo or hi <= begin
                        ), "split route input overlaps collective storage"
            kernel = iris_routed_rmsnorm_weighted_sum_write_through
            args = (
                routes,
                route_map,
                route_weights,
                norm_weight,
                producer,
                None,
                None,
                routes.stride(0),
            )
            options = dict(
                EPS=eps,
                WEIGHT_OFFSET=weight_offset,
                INT8_BLOCK16=False,
                WAIT_STORES=self._arch.wait_stores,
                OWNER_HALF=half,
                HALF_OWNER_ROWS=half_owner_rows,
                num_warps=8,
            )
            if compile_only:
                kernel.warmup(*args, grid=(half_rows,), **options)
            else:
                kernel[(half_rows,)](*args, **options)
                self._record_peer_reads(source, exit_wait=True)
            self._launch_pull_reduce_scatter(
                output[half * half_owner_rows : (half + 1) * half_owner_rows],
                half_rows,
                4096,
                int8_block16=False,
                writes_through=True,
                exit_wait=True,
                compile_only=compile_only,
            )
            return output

        return SplitRoutePlan(self.all_reduce.rank_in_group, rows, stream, consume)

    def reduce_scatter_owned_routed_rmsnorm_sum(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor,
        num_tokens: int,
        topk: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        *,
        payload: str,
        exit_wait: bool,
    ) -> torch.Tensor | None:
        """Normalize and weight expert routes, then reduce to this rank's rows.

        Expert inputs must not overlap the shared producer buffer. The result
        borrows pull scratch until the next producer or collective call.
        ``payload`` (MUSE_PAYLOADS) is the encoding peers pull. ``exit_wait``
        finishes peers' reads of the weighted sums before returning; without
        it see "Owned-row exit waits". At TP4 (``_MUSE_OWNED_MIN_ROWS`` to
        ``_MUSE_ROUTED_TWOSHOT_MAX_ROWS`` rows, ``rows % 4 == 0``, BF16
        payload), the fused Lamport two-shot branch ignores ``exit_wait``,
        closes the preceding MoE-input packet by polling all three peers' data
        on the same stream, and leaves no open producer source.
        """
        if not (
            self.can_use_owned_rows(num_tokens)
            and topk == 8
            and routes.ndim == 2
            and routes.shape[1] == 4096
            and routes.is_contiguous()
            and routes.dtype == torch.bfloat16
            and route_map.shape == (num_tokens * topk,)
            and route_map.dtype == torch.int32
            and route_map.is_contiguous()
            and route_weights.shape == (num_tokens, topk)
            and route_weights.dtype == torch.float32
            and route_weights.is_contiguous()
            and norm_weight.shape == (4096,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
            and all(
                value.device == self.all_reduce.device
                for value in (routes, route_map, route_weights, norm_weight)
            )
        ):
            return None
        begin = self.all_reduce.producer.data.data_ptr()
        end = begin + num_tokens * 4096 * 2
        assert all(
            value.data_ptr() + value.numel() * value.element_size() <= begin
            or value.data_ptr() >= end
            for value in (routes, route_map, route_weights, norm_weight)
        ), "expert inputs must not alias the owned routed-sum prefix"
        int8_block16 = self._int8_block16(payload)
        if (
            not int8_block16
            and self.world_size == 4
            and self._routed_twoshot_serves(
                num_tokens, topk, norm_weight.shape[0], weight_offset, routes.stride(0)
            )
        ):
            local_rows = num_tokens // self.world_size
            output = self.all_reduce.producer_pull.scratch[
                : local_rows * _MUSE_ROUTE_WIDTH
            ].view(local_rows, _MUSE_ROUTE_WIDTH)
            self._launch_routed_twoshot(
                routes,
                route_map,
                route_weights,
                norm_weight,
                output,
                num_tokens,
                eps,
                weight_offset,
                reduce_scatter_only=True,
                compile_only=False,
            )
            # Safe under single-stream execution (including graph replay):
            # rows % 4 == 0 gives every rank at least one row, so each returns
            # only after polling all three peers' data from this launch, closing
            # the preceding MoE-input packet; the fused kernel reads no producer
            # buffer, so no peer reads remain open on return.
            self._record_peer_reads(output, True)
            return output
        if not int8_block16:
            self._check_local_write(self.all_reduce.producer.data[: num_tokens * 4096])
        # With int8-block16 the sum writes the payload codes and scales itself
        # (the pulls read only those), saving the BF16 rows' store and the
        # separate encode; its ordinary stores publish with release ordering.
        iris_routed_rmsnorm_weighted_sum_write_through[(num_tokens,)](
            routes,
            route_map,
            route_weights,
            norm_weight,
            self.all_reduce.producer.data,
            self.payload_codes if int8_block16 else None,
            self.payload_scales if int8_block16 else None,
            routes.stride(0),
            EPS=eps,
            WEIGHT_OFFSET=weight_offset,
            INT8_BLOCK16=int8_block16,
            num_warps=8,
            WAIT_STORES=self._arch.wait_stores,
            OWNER_HALF=-1,
            HALF_OWNER_ROWS=0,
        )
        # Otherwise the local producer uses write-through stores; peer reads
        # need no cache writeback.
        return self._pull_reduce_scatter(
            num_tokens,
            4096,
            int8_block16=int8_block16,
            writes_through=not int8_block16,
            exit_wait=exit_wait,
        )

    def can_gather_expert_intermediate(self, rows: int) -> bool:
        """Whether expert TP prefill of ``rows`` tokens exchanges intermediates.

        The alternative to ``reduce_scatter_owned_routes``: every rank gathers
        the sorted MXFP4 intermediate slices, projects its share of the
        output columns, and ``column_routed_rmsnorm_sum`` returns owned rows.
        Depends only on the row count and prepared capacity, so every rank
        decides alike.
        """
        return (
            self.intermediate_gather_min_rows
            <= rows
            <= self.intermediate_gather_max_rows
            and self.can_use_owned_rows(rows)
        )

    def acquire_expert_intermediate(
        self, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow this rank's symmetric slot for its sorted intermediate slice.

        Returns uint8 rows ``[capacity, 4096 / (2 P)]`` and contiguous scale
        panels ``[capacity rounded up to 32, 4096 / (32 P)]`` for P ranks.
        Write them on the stream of the next ``gather_expert_intermediate``.
        """
        assert self.can_gather_expert_intermediate(rows)
        self._check_local_write(self.intermediate_slice)
        self._check_local_write(self.intermediate_slice_scales)
        return self.intermediate_slice, self.intermediate_slice_scales

    def gather_expert_intermediate(
        self, routes, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather every rank's sorted intermediate slice into full-width rows.

        ``routes`` is the sorted-route handle the gate/up GEMM returned for
        the acquired slot; every rank sorted the same top-k IDs in their
        fixed order. Returns independent uint8 ``[sorted rows, 2048]`` rows,
        rank r's slice at bytes ``[r * 2048 / P, (r + 1) * 2048 / P)``, and
        ``[sorted rows rounded up to 32, 128]`` scale panels: the layout the
        gate/up GEMM writes for the full intermediate. Padding rows are left
        unset. Peers finish reading the slot before this returns.
        """
        assert self.can_gather_expert_intermediate(rows) and routes.rows == rows
        sorted_rows = routes.sorted_ids.shape[0]
        device = self.all_reduce.device
        output = torch.empty(
            (sorted_rows, _MUSE_INTERMEDIATE // 2), dtype=torch.uint8, device=device
        )
        output_scales = torch.empty(
            (triton.cdiv(sorted_rows, 32) * 32, _MUSE_INTERMEDIATE // 32),
            dtype=torch.uint8,
            device=device,
        )
        # Its entry waits for every peer, which closes a source the previous
        # owned-row launch left open (the MoE-input packet); it waits at exit.
        self._record_peer_reads(self.intermediate_slice, True)
        self._launch_intermediate_gather(
            routes.sorted_ids,
            routes.num_valid_ids,
            output,
            output_scales,
            rows,
            compile_only=False,
        )
        return output, output_scales

    def column_routed_rmsnorm_sum(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        rows: int,
    ) -> torch.Tensor:
        """Normalize column-split routes and return owned rows of weighted sums.

        ``routes`` holds this rank's ``4096 / P`` output columns of every
        route, BF16 ``[rows * 8, 4096 / P]`` in token/slot order. Each route's
        RMSNorm over all 4096 columns (gain applied first) uses FP32 partial
        sums of squares added in rank order, so all ranks scale alike; the
        weighted slot sums follow the portable routed sum's order. Returns
        independent BF16 ``[ceil(rows / P), 4096]`` owned rows, padding rows
        zero. Peers finish reading this rank's buffers before it returns.
        """
        assert self.can_gather_expert_intermediate(rows)
        width = _MUSE_ROUTE_WIDTH // self.world_size
        assert routes.shape == (rows * _MUSE_TOPK, width) and routes.is_contiguous()
        assert routes.dtype == torch.bfloat16
        assert route_weights.shape == (rows, _MUSE_TOPK)
        assert route_weights.dtype == torch.float32 and route_weights.is_contiguous()
        assert norm_weight.shape == (_MUSE_ROUTE_WIDTH,)
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
        assert all(
            value.device == self.all_reduce.device
            for value in (routes, route_weights, norm_weight)
        )
        output = torch.empty(
            (triton.cdiv(rows, self.world_size), _MUSE_ROUTE_WIDTH),
            dtype=torch.bfloat16,
            device=self.all_reduce.device,
        )
        # Waits for every peer before and after its exchange, as above.
        self._record_peer_reads(self.route_partial_squares, True)
        self._launch_column_norm(
            routes,
            route_weights,
            norm_weight,
            output,
            rows,
            eps,
            weight_offset,
            compile_only=False,
        )
        return output

    def warmup_expert_intermediate_exchange(
        self, norm_weight: torch.Tensor, eps: float, weight_offset: float
    ) -> None:
        """Compile the intermediate gather and column-split routed norm.

        Startup may never run an owned-row batch before serving, and the
        first one would compile both while peers wait in the exchange.
        """
        if not self.intermediate_gather_max_rows:
            return
        device = self.all_reduce.device
        rows = self.intermediate_gather_min_rows
        self._launch_intermediate_gather(
            torch.zeros((32,), dtype=torch.int32, device=device),
            torch.zeros((2,), dtype=torch.int32, device=device),
            torch.empty(
                (32, _MUSE_INTERMEDIATE // 2), dtype=torch.uint8, device=device
            ),
            torch.empty(
                (32, _MUSE_INTERMEDIATE // 32), dtype=torch.uint8, device=device
            ),
            rows,
            compile_only=True,
        )
        self._launch_column_norm(
            torch.empty(
                (rows * _MUSE_TOPK, _MUSE_ROUTE_WIDTH // self.world_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            torch.empty((rows, _MUSE_TOPK), dtype=torch.float32, device=device),
            norm_weight,
            torch.empty((rows, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device),
            rows,
            eps,
            weight_offset,
            compile_only=True,
        )

    def _launch_intermediate_gather(
        self,
        sorted_ids: torch.Tensor,
        num_valid_ids: torch.Tensor,
        output: torch.Tensor,
        output_scales: torch.Tensor,
        rows: int,
        *,
        compile_only: bool,
    ) -> None:
        kernel = iris_pull_allgather_sorted_mxfp4_slices
        slice_width = _MUSE_INTERMEDIATE // self.world_size
        args = (
            self.intermediate_slice.view(torch.int32),
            self.intermediate_slice_scales.view(torch.int32),
            sorted_ids,
            num_valid_ids,
            output.view(torch.int32),
            output_scales.view(torch.int32),
            self.intermediate_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            SLICE_WORDS=slice_width // 8,
            PANEL_WORDS=slice_width // 4,
            FLAG_ROWS=_MUSE_INTERMEDIATE_GATHER_PROGRAMS,
            BLOCK=1024,
            NUM_WARPS=4,
            num_warps=4,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_INTERMEDIATE_GATHER_PROGRAMS,)](*args, **options)

    def _launch_column_norm(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        rows: int,
        eps: float,
        weight_offset: float,
        *,
        compile_only: bool,
    ) -> None:
        kernel = iris_column_routed_rmsnorm_sum_return
        args = (
            routes,
            route_weights,
            norm_weight,
            self.route_partial_squares,
            self.route_column_sums,
            output,
            self.column_norm_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=_MUSE_ROUTE_WIDTH,
            EPS=eps,
            WEIGHT_OFFSET=weight_offset,
            FLAG_ROWS=_MUSE_COLUMN_NORM_PROGRAMS,
            NUM_WARPS=4,
            num_warps=4,
            WAIT_STORES=self._arch.wait_stores,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_COLUMN_NORM_PROGRAMS,)](*args, **options)

    def acquire_owned_gather_source(self, rows: int) -> torch.Tensor:
        """Borrow the pull-scratch rows ``all_gather_owned_rows`` gathers from.

        BF16 ``[ceil(rows / world_size), 8192]``: a producer that writes this
        rank's rows here, with write-through stores, saves the gather its
        staging copy and lets it skip the release
        (``producer_writes_through=True``). Write it on the stream of the
        next gather, after the previous collective's result in pull scratch
        has been consumed.
        """
        assert self.can_use_owned_rows(rows)
        local_rows = triton.cdiv(rows, self.world_size)
        source = self.all_reduce.producer_pull.scratch[
            : local_rows * _MUSE_BOUNDARY_WIDTH
        ].view(local_rows, _MUSE_BOUNDARY_WIDTH)
        self._check_local_write(source)
        return source

    def all_gather_owned_rows(
        self,
        tensor: torch.Tensor,
        rows: int,
        producer_writes_through: bool,
        *,
        exit_wait: bool,
    ) -> torch.Tensor:
        """Gather each rank's BF16 token rows into complete projection inputs.

        A symmetric source is gathered in place; anything else is staged in
        pull scratch first. ``exit_wait`` finishes every peer's reads of this
        rank's rows before returning. Without it the rows must lie in pull
        scratch, which the output projection that follows does not write
        (see "Owned-row exit waits").
        """
        assert self.can_use_owned_rows(rows)
        local_rows = triton.cdiv(rows, self.world_size)
        assert tensor.shape == (local_rows, _MUSE_BOUNDARY_WIDTH)
        assert tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
        assert tensor.device == self.all_reduce.device
        pointer = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()

        def within(buffer: torch.Tensor) -> bool:
            return (
                buffer.data_ptr() <= pointer
                and pointer + size <= buffer.data_ptr() + buffer.numel() * 2
            )

        scratch = self.all_reduce.producer_pull.scratch
        if within(self.all_reduce.producer.data):
            if not exit_wait:
                raise ValueError(
                    "an owned-row gather without its exit wait must read pull "
                    "scratch, not the producer buffer"
                )
        elif not within(scratch):
            staging = scratch[: tensor.numel()].view_as(tensor)
            self._check_local_write(staging)
            staging.copy_(tensor)
            tensor = staging
            producer_writes_through = False
        self._record_peer_reads(tensor, exit_wait)
        output = torch.empty(
            (rows, _MUSE_BOUNDARY_WIDTH),
            dtype=tensor.dtype,
            device=self.all_reduce.device,
        )
        self._launch_row_gather(
            tensor,
            output,
            rows,
            producer_writes_through=producer_writes_through,
            exit_wait=exit_wait,
            compile_only=False,
        )
        return output

    def can_fuse_owned_mlp_boundary_all_gather(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor | None,
        rows: int,
    ) -> bool:
        """Whether the owned-row MLP boundary and next-input row gather can fuse."""
        if (
            not current_platform().is_cdna4
            # Timed at TP4 only.
            or self.world_size != 4
            or post_weight is None
            or pre_weight is None
            or not self.can_use_owned_rows(rows)
        ):
            return False
        local_rows = triton.cdiv(rows, self.world_size)
        if local_rows > _MUSE_OWNED_MLP_FUSED_PROGRAMS:
            return False
        device = self.all_reduce.device
        return (
            stream.shape == (local_rows, _MUSE_BOUNDARY_WIDTH)
            and branch.shape == (local_rows, _MUSE_BOUNDARY_WIDTH)
            and stream.dtype == torch.float32
            and branch.dtype == torch.bfloat16
            and post_weight.shape == (_MUSE_BOUNDARY_WIDTH,)
            and post_weight.dtype == torch.bfloat16
            and pre_weight.shape == (_MUSE_BOUNDARY_WIDTH,)
            and pre_weight.dtype == torch.bfloat16
            and alpha.shape == (_MUSE_BOUNDARY_WIDTH,)
            and alpha.dtype == torch.float32
            and beta.shape == (_MUSE_BOUNDARY_WIDTH,)
            and beta.dtype == torch.float32
            and stream.is_contiguous()
            and branch.is_contiguous()
            and post_weight.is_contiguous()
            and pre_weight.is_contiguous()
            and alpha.is_contiguous()
            and beta.is_contiguous()
            and stream.device == device
            and branch.device == device
            and post_weight.device == device
            and pre_weight.device == device
            and alpha.device == device
            and beta.device == device
        )

    def fuse_owned_mlp_boundary_all_gather(
        self,
        stream: torch.Tensor,
        branch: torch.Tensor,
        post_weight: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        pre_eps: float,
        pre_weight_offset: float,
        rows: int,
        *,
        exit_wait: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the owned-row MLP boundary and all-gather the next attention input."""
        assert self.can_fuse_owned_mlp_boundary_all_gather(
            stream, branch, post_weight, alpha, beta, pre_weight, rows
        )
        scratch = self.acquire_owned_gather_source(rows)
        self._record_peer_reads(scratch, exit_wait)
        out_stream = torch.empty_like(stream)
        output = torch.empty(
            (rows, _MUSE_BOUNDARY_WIDTH),
            dtype=torch.bfloat16,
            device=self.all_reduce.device,
        )
        self._launch_fused_owned_mlp_boundary_all_gather(
            branch,
            stream,
            post_weight,
            alpha,
            beta,
            pre_weight,
            out_stream,
            scratch,
            output,
            rows,
            post_eps,
            post_weight_offset,
            pre_eps,
            pre_weight_offset,
            exit_wait=exit_wait,
            compile_only=False,
        )
        return out_stream, output

    def _launch_fused_owned_mlp_boundary_all_gather(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        out_stream: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        rows: int,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
        *,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_owned_mlp_boundary_allgather_rows
        args = (
            branch,
            stream,
            post_weight,
            alpha,
            beta,
            pre_weight,
            out_stream,
            scratch,
            output,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
            float(post_eps),
            float(post_weight_offset),
            float(pre_eps),
            float(pre_weight_offset),
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=_MUSE_BOUNDARY_WIDTH,
            EXIT_BARRIER=exit_wait,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            NUM_WARPS=16,
            WAIT_VMEM=self._arch.wait_vmem,
            num_warps=16,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_OWNED_MLP_FUSED_PROGRAMS,)](*args, **options)

    def _launch_row_gather(
        self,
        source: torch.Tensor,
        output: torch.Tensor,
        rows: int,
        *,
        producer_writes_through: bool,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_pull_allgather_rows
        args = (
            source,
            output,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=source.shape[1],
            PRODUCER_WRITES_THROUGH=producer_writes_through,
            EXIT_BARRIER=exit_wait,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            BLOCK=2048,
            NUM_WARPS=4,
            num_warps=4,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_ROW_GATHER_PROGRAMS,)](*args, **options)

    def all_gather_owned_stream_bf16(
        self, stream: torch.Tensor, rows: int
    ) -> torch.Tensor:
        """Round each rank's FP32 residual rows to BF16 and gather full rows.

        The rounded rows are written straight into the post-expert region of
        the producer buffer, so the gather skips the staging copy it makes for
        a separate BF16 tensor, and a row gather that skipped its exit wait
        may still be read from pull scratch meanwhile. This gather waits at
        exit: a draft's capture sink may run another collective on the group
        next. ``stream`` must not alias the post-expert region. Returns
        independent ``[rows, 8192]`` BF16 storage.
        """
        assert self.can_use_owned_rows(rows)
        local_rows = triton.cdiv(rows, self.world_size)
        assert stream.shape == (local_rows, _MUSE_BOUNDARY_WIDTH)
        assert stream.dtype == torch.float32 and stream.is_contiguous()
        assert stream.device == self.all_reduce.device
        staging = self.acquire_owned_post_expert_output(rows, _MUSE_BOUNDARY_WIDTH)
        begin, size = staging.data_ptr(), staging.numel() * staging.element_size()
        assert (
            stream.data_ptr() + stream.numel() * stream.element_size() <= begin
            or begin + size <= stream.data_ptr()
        ), "the FP32 stream must not alias its BF16 staging"
        staging.copy_(stream)
        return self.all_gather_owned_rows(staging, rows, False, exit_wait=True)

    @staticmethod
    def _pack_owned_mxfp4(
        data: torch.Tensor,
        norm: tuple[torch.Tensor, float, float],
        ids: torch.Tensor,
        weights: torch.Tensor,
        packet: torch.Tensor,
        valid_rows: int,
        *,
        compile_only: bool,
    ) -> None:
        weight, eps, offset = norm
        rows, width = data.shape
        # The CDNA4 buffer stores use int32 offsets within the packet.
        assert width == 4096 and rows * 2240 == packet.numel() < 2**31
        kernel = gluon_rmsnorm_mxfp4_packet_gfx950
        args = (
            data,
            weight,
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packet,
            valid_rows,
            width,
            eps,
            offset,
            width,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), num_warps=8)
        else:
            kernel[(rows,)](*args, num_warps=8)

    def gather_owned_moe_inputs(
        self,
        data: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        rows: int,
        valid_rows: int,
        *,
        exit_wait: bool,
        packet_norm: tuple[torch.Tensor, float, float] | None,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor
    ]:
        """Gather pre-expert activations, expert IDs, and weights in one packed buffer.

        With a norm (weight, epsilon, offset), normalize BF16 inputs and
        quantize directly into the packet. Otherwise pack the supplied rows.
        The packet is staged in the producer buffer's post-expert region.
        ``exit_wait`` finishes peers' reads of it before returning; without
        it see "Owned-row exit waits".
        """
        assert self.can_use_owned_rows(rows)
        local_rows = triton.cdiv(rows, self.world_size)
        assert valid_rows == min(
            local_rows, max(0, rows - self.all_reduce.rank_in_group * local_rows)
        )
        assert data.shape == (local_rows, 4096) and data.dtype == torch.bfloat16
        quantized = packet_norm is not None
        sources = (data, ids, weights)
        if packet_norm is not None:
            weight = packet_norm[0]
            assert weight.shape == (4096,) and weight.is_contiguous()
            sources += (weight,)
        if quantized:
            output = torch.empty(
                (rows, 2048), dtype=torch.uint8, device=self.all_reduce.device
            )
            output_scales = torch.empty(
                (triton.cdiv(rows, 32), 4096),
                dtype=torch.uint8,
                device=self.all_reduce.device,
            ).T
            result = (output, output_scales)
        else:
            output = torch.empty(
                (rows, 4096), dtype=torch.bfloat16, device=self.all_reduce.device
            )
            output_scales = output.view(torch.uint8)
            result = output
        assert ids.shape == weights.shape == (local_rows, 8)
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        assert all(value.device == self.all_reduce.device for value in sources)
        assert all(value.is_contiguous() for value in (data, ids, weights))
        packet_bytes = 2240 if quantized else 8256
        byte_count = local_rows * packet_bytes
        # The previous collective either waited at exit or read another region
        # (the acquire checks), so no peer still reads the packet region.
        packet = self.acquire_owned_post_expert_output(rows, 8192).view(torch.uint8)
        packet = packet.reshape(-1)[:byte_count]
        packet_begin, packet_end = packet.data_ptr(), packet.data_ptr() + byte_count
        assert all(
            value.data_ptr() + value.numel() * value.element_size() <= packet_begin
            or value.data_ptr() >= packet_end
            for value in sources
        ), "pre-expert inputs and routes must not alias the packet staging region"
        route_storage = torch.empty(
            (2, rows, 8), dtype=torch.int32, device=self.all_reduce.device
        )
        output_ids, output_weights = (
            route_storage[0],
            route_storage[1].view(torch.float32),
        )
        if packet_norm is not None:
            self._pack_owned_mxfp4(
                data, packet_norm, ids, weights, packet, valid_rows, compile_only=False
            )
        else:
            iris_pack_moe_inputs[(triton.cdiv(byte_count, 2048),)](
                data.view(torch.uint8),
                ids.view(torch.uint8),
                weights.view(torch.uint8),
                packet,
                local_rows,
                valid_rows,
                BLOCK=2048,
                NUM_WARPS=4,
                num_warps=4,
            )
        self._record_peer_reads(packet, exit_wait)
        self._launch_moe_input_gather(
            packet,
            output.view(torch.uint8),
            output_scales,
            output_ids.view(torch.uint8),
            output_weights.view(torch.uint8),
            rows,
            quantized=quantized,
            exit_wait=exit_wait,
            compile_only=False,
        )
        return result, output_ids, output_weights

    @staticmethod
    def _moe_input_gather_num_warps(world_size: int, *, quantized: bool) -> int:
        # At 16 bytes per lane, two subgroups cover the 2048-byte tile.
        # Four repeat the peer loads but still help some TP8 BF16 batches.
        return 2 if world_size == 4 or (world_size == 8 and quantized) else 4

    def _launch_moe_input_gather(
        self,
        packet: torch.Tensor,
        output: torch.Tensor,
        output_scales: torch.Tensor,
        output_ids: torch.Tensor,
        output_weights: torch.Tensor,
        rows: int,
        *,
        quantized: bool,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_pull_allgather_moe_inputs
        args = (
            packet,
            output,
            output_scales,
            output_ids,
            output_weights,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
        )
        num_warps = self._moe_input_gather_num_warps(
            self.world_size, quantized=quantized
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            QUANTIZED=quantized,
            EXIT_BARRIER=exit_wait,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            BLOCK=2048,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
            WAIT_VMEM=self._arch.wait_vmem,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_ROW_GATHER_PROGRAMS,)](*args, **options)

    def can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
        self,
        local_input: torch.Tensor,
        norm_weight: torch.Tensor,
        bias: torch.Tensor,
        experts: int,
        topk: int,
        rows: int,
    ) -> bool:
        """Whether RMSNorm + MXFP4 quant + biased-sigmoid top-k + owned MoE gather
        can fuse into one launch.

        It reads no data, so a caller can decide before the router runs; the
        launch takes the router's FP32 ``(local rows, experts)`` logits.
        """
        return (
            current_platform().is_cdna4
            # Timed at TP4 only.
            and self.world_size == 4
            and rows > 0
            and local_input.shape == (triton.cdiv(rows, self.world_size), 4096)
            and local_input.dtype == torch.bfloat16
            and local_input.is_contiguous()
            and local_input.device == self.all_reduce.device
            and norm_weight.shape == (4096,)
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
            and norm_weight.device == self.all_reduce.device
            and bias.shape == (experts,)
            and bias.dtype == torch.float32
            and bias.is_contiguous()
            and bias.device == self.all_reduce.device
            and triton.next_power_of_2(experts) == experts <= 1024
            and topk == 8
            and experts >= topk
            # Keep 1 CTA per owned row (<= _MUSE_ROW_GATHER_PROGRAMS); larger
            # prefill batches saturate all 256 CUs better in the unfused path.
            and rows <= _MUSE_ROW_GATHER_PROGRAMS * self.world_size
            and self.can_use_owned_rows(rows)
        )

    def gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
        self,
        local_input: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        logits: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        routed_scaling_factor: float,
        rows: int,
        valid_rows: int,
        *,
        exit_wait: bool,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """RMSNorm + MXFP4 quantize + biased-sigmoid top-k + all-gather owned MoE rows in one launch."""
        local_rows = triton.cdiv(rows, self.world_size)
        assert local_input.shape == (local_rows, 4096)
        assert valid_rows == min(
            local_rows, max(0, rows - self.all_reduce.rank_in_group * local_rows)
        )
        experts = bias.shape[0]
        assert self.can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            local_input, norm_weight, bias, experts, topk, rows
        )
        assert logits.shape == (local_rows, experts)
        assert logits.dtype == torch.float32 and logits.is_contiguous()
        assert logits.device == self.all_reduce.device
        device = self.all_reduce.device
        output = torch.empty((rows, 2048), dtype=torch.uint8, device=device)
        output_scales = torch.empty(
            (triton.cdiv(rows, 32), 4096), dtype=torch.uint8, device=device
        ).T
        packet_bytes = 2240
        byte_count = local_rows * packet_bytes
        packet = self.acquire_owned_post_expert_output(rows, 8192).view(torch.uint8)
        packet = packet.reshape(-1)[:byte_count]
        packet_begin, packet_end = packet.data_ptr(), packet.data_ptr() + byte_count
        assert all(
            value.data_ptr() + value.numel() * value.element_size() <= packet_begin
            or value.data_ptr() >= packet_end
            for value in (local_input, norm_weight, logits, bias)
        ), "pre-expert inputs and router tensors must not alias the packet staging region"
        route_storage = torch.empty((2, rows, 8), dtype=torch.int32, device=device)
        output_ids, output_weights = (
            route_storage[0],
            route_storage[1].view(torch.float32),
        )
        self._record_peer_reads(packet, exit_wait)
        self._launch_fused_rmsnorm_mxfp4_topk_moe_input_gather(
            local_input,
            norm_weight,
            logits,
            bias,
            packet,
            output,
            output_scales,
            output_ids.view(torch.uint8),
            output_weights.view(torch.uint8),
            rows,
            valid_rows,
            eps,
            weight_offset,
            routed_scaling_factor,
            experts=bias.shape[0],
            topk=topk,
            exit_wait=exit_wait,
            compile_only=False,
        )
        return (output, output_scales), output_ids, output_weights

    def _launch_fused_rmsnorm_mxfp4_topk_moe_input_gather(
        self,
        local_input: torch.Tensor,
        norm_weight: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        packet: torch.Tensor,
        output: torch.Tensor,
        output_scales: torch.Tensor,
        output_ids: torch.Tensor,
        output_weights: torch.Tensor,
        rows: int,
        valid_rows: int,
        eps: float,
        weight_offset: float,
        routed_scaling_factor: float,
        *,
        experts: int,
        topk: int,
        exit_wait: bool,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs
        args = (
            local_input,
            norm_weight,
            logits,
            bias,
            packet,
            output,
            output_scales,
            output_ids,
            output_weights,
            self.row_gather_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rows,
            valid_rows,
            float(eps),
            float(weight_offset),
            float(routed_scaling_factor),
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            EXIT_BARRIER=exit_wait,
            FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
            NUM_WARPS=8,
            WAIT_VMEM=self._arch.wait_vmem,
            EXPERTS=experts,
            TOPK=topk,
            num_warps=8,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(_MUSE_ROW_GATHER_PROGRAMS,)](*args, **options)

    def warmup_owned_rows(
        self, *, packet_norm: tuple[torch.Tensor, float, float] | None
    ) -> None:
        """Compile the owned-row packet producer and exit-free collectives.

        Only decode (and verify) layers skip the exit waits, and startup's
        warm prefill takes the waiting variants; decode capture may not reach
        the owned-row window, so the first such batch would compile them while
        peers wait at entry. Covers each launch ``exit_wait=False`` reaches:
        the attention (8192) and expert (4096) reduce-scatters, the routed-sum
        one with its write-through producer, the expert TP route
        reduce-scatter, the BF16 and MXFP4 MoE-input gathers, the row gather
        with and without a write-through source, and at TP4 on CDNA4 both exit-wait
        variants of the two fused launches (norm, quantization and top-k with
        the MoE-input gather; MLP boundary with the row gather).
        """
        rows = _MUSE_OWNED_MIN_ROWS
        if not self.can_use_owned_rows(rows):
            return
        device = self.all_reduce.device
        local_rows = triton.cdiv(rows, self.world_size)
        packet = self.acquire_owned_post_expert_output(rows, 8192).view(torch.uint8)
        routes = torch.empty((2, rows, 8), dtype=torch.int32, device=device)
        if packet_norm is not None:
            # The projection allocates its output separately. A large Iris heap
            # would give a scratch view a different pointer-range specialization.
            self._pack_owned_mxfp4(
                torch.empty((local_rows, 4096), dtype=torch.bfloat16, device=device),
                packet_norm,
                routes[0],
                routes[1].view(torch.float32),
                packet.reshape(-1)[: local_rows * 2240],
                local_rows,
                compile_only=True,
            )
        if not self.can_skip_owned_exit_waits(rows):
            return
        scratch = self.all_reduce.producer_pull.scratch
        for width, writes_through in ((8192, False), (4096, False), (4096, True)):
            self._launch_pull_reduce_scatter(
                scratch[: local_rows * width].view(local_rows, width),
                rows,
                width,
                int8_block16=False,
                writes_through=writes_through,
                exit_wait=False,
                compile_only=True,
            )
        if self.owned_route_max_rows >= rows:
            self._launch_route_scatter(
                self.owned_route_input[:rows],
                self.owned_route_output[:local_rows],
                rows,
                exit_wait=False,
                compile_only=True,
            )
        for quantized in (False, True):
            output = torch.empty(
                (rows, 2048 if quantized else 8192), dtype=torch.uint8, device=device
            )
            output_scales = (
                torch.empty(
                    (triton.cdiv(rows, 32), 4096), dtype=torch.uint8, device=device
                ).T
                if quantized
                else output
            )
            self._launch_moe_input_gather(
                packet.reshape(-1),
                output,
                output_scales,
                routes[0].view(torch.uint8),
                routes[1].view(torch.uint8),
                rows,
                quantized=quantized,
                exit_wait=False,
                compile_only=True,
            )
        if current_platform().is_cdna4 and self.world_size == 4:
            fused_in = torch.empty(
                (local_rows, 4096), dtype=torch.bfloat16, device=device
            )
            fused_w = torch.empty((4096,), dtype=torch.bfloat16, device=device)
            fused_logits = torch.empty(
                (local_rows, 256), dtype=torch.float32, device=device
            )
            fused_bias = torch.empty((256,), dtype=torch.float32, device=device)
            fused_out = torch.empty((rows, 2048), dtype=torch.uint8, device=device)
            fused_scales = torch.empty(
                (triton.cdiv(rows, 32), 4096), dtype=torch.uint8, device=device
            ).T
            for exit_wait in (False, True):
                self._launch_fused_rmsnorm_mxfp4_topk_moe_input_gather(
                    fused_in,
                    fused_w,
                    fused_logits,
                    fused_bias,
                    packet.reshape(-1),
                    fused_out,
                    fused_scales,
                    routes[0].view(torch.uint8),
                    routes[1].view(torch.uint8),
                    rows,
                    local_rows,
                    1e-6,
                    1.0,
                    1.0,
                    experts=256,
                    topk=8,
                    exit_wait=exit_wait,
                    compile_only=True,
                )
        source = self.acquire_owned_gather_source(rows)
        output = torch.empty(
            (rows, _MUSE_BOUNDARY_WIDTH), dtype=torch.bfloat16, device=device
        )
        for writes_through in (False, True):
            self._launch_row_gather(
                source,
                output,
                rows,
                producer_writes_through=writes_through,
                exit_wait=False,
                compile_only=True,
            )
        if current_platform().is_cdna4 and self.world_size == 4:
            # The served branch is the experts' output in the producer: Triton
            # keys on whether a tensor's storage fits a 2 GiB buffer, and the
            # Iris heap may not.
            mlp_branch = self.acquire_owned_post_expert_output(
                rows, _MUSE_BOUNDARY_WIDTH
            )
            mlp_stream = torch.empty(
                (local_rows, _MUSE_BOUNDARY_WIDTH),
                dtype=torch.float32,
                device=device,
            )
            mlp_out_stream = torch.empty_like(mlp_stream)
            mlp_w = torch.empty(
                (_MUSE_BOUNDARY_WIDTH,), dtype=torch.bfloat16, device=device
            )
            mlp_gate = torch.empty(
                (_MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device
            )
            for exit_wait in (False, True):
                self._launch_fused_owned_mlp_boundary_all_gather(
                    mlp_branch,
                    mlp_stream,
                    mlp_w,
                    mlp_gate,
                    mlp_gate,
                    mlp_w,
                    mlp_out_stream,
                    source,
                    output,
                    rows,
                    1e-6,
                    1.0,
                    1e-6,
                    1.0,
                    exit_wait=exit_wait,
                    compile_only=True,
                )

    def _twoshot_boundary_serves(self, rows: int) -> bool:
        """Whether the fused two-shot boundary takes rows.

        Only past the one-shot boundary's rows, and only where the unfused
        path reduces with the Lamport two-shot, whose sum order it keeps. The
        rows must split into whole rows a rank: a finisher reads its row from
        one shard's all-gather slot, and with rows % world_size != 0 a row
        straddles two shards. Decode and verify rows (8 a request) always
        split; other counts fall back to the two-shot and the separate
        boundary kernel, with the same bits.
        """
        return (
            self.boundary_max_rows < rows <= self.twoshot_boundary_max_rows
            and rows % self.world_size == 0
            and self.reduction.lamport_two_shot_serves(rows * _MUSE_BOUNDARY_WIDTH)
        )

    def can_all_reduce_symmetric_boundary(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
    ) -> bool:
        """Whether a fused all-reduce + boundary serves these rows.

        Each fused kernel reduces in the order of the all-reduce it replaces at
        that row count, so the fused result is the unfused one.
        """
        max_rows = (
            min(self.boundary_max_rows, _MUSE_WEIGHTED_BOUNDARY_MAX_ROWS)
            if post_weight is not None
            else self.boundary_max_rows
        )
        if (
            branch.ndim != 2
            or not (
                0 < branch.shape[0] <= max_rows
                or (
                    post_weight is None
                    and self._twoshot_boundary_serves(branch.shape[0])
                )
                or (
                    self.row_boundary_supported
                    and post_weight is None
                    and branch.shape[0] >= _MUSE_ROW_BOUNDARY_MIN_ROWS
                    and triton.cdiv(branch.shape[0], self.world_size)
                    * _MUSE_BOUNDARY_WIDTH
                    <= self.all_reduce.producer_pull.scratch.numel()
                )
            )
            or branch.shape[1] != _MUSE_BOUNDARY_WIDTH
            or branch.dtype != torch.bfloat16
            or not self.all_reduce.owns_outputs((branch,))
            or stream.shape != branch.shape
            or stream.dtype != torch.float32
            or stream.device != branch.device
            or not stream.is_contiguous()
        ):
            return False
        for value, dtype in (
            (pre_weight, torch.bfloat16),
            (alpha, torch.float32),
            (beta, torch.float32),
        ):
            if (
                value.shape != (_MUSE_BOUNDARY_WIDTH,)
                or value.dtype != dtype
                or value.device != branch.device
                or not value.is_contiguous()
            ):
                return False
        return post_weight is None or (
            post_weight.shape == (_MUSE_BOUNDARY_WIDTH,)
            and post_weight.dtype == torch.bfloat16
            and post_weight.device == branch.device
            and post_weight.is_contiguous()
        )

    def all_reduce_symmetric_boundary(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reduce the attention output, update the residual, and normalize for MoE.

        The FP32 normalized rows feed the router; BF16 rows feed the pre-expert projection.
        """
        assert self.can_all_reduce_symmetric_boundary(
            branch, stream, post_weight, alpha, beta, pre_weight
        )
        rows, width = branch.shape
        if rows >= _MUSE_ROW_BOUNDARY_MIN_ROWS:
            assert self.all_reduce.producer_pull.scratch is not None
            assert self.row_scatter_flags is not None
            assert self.row_gather_flags is not None
            local_rows = triton.cdiv(rows, self.world_size)
            shard = self.all_reduce.producer_pull.scratch[: local_rows * width]
            iris_pull_reduce_scatter[(_MUSE_ROW_SCATTER_PROGRAMS,)](
                branch,
                None,
                shard,
                self.row_scatter_flags,
                self.all_reduce.peers.addresses[: self.world_size],
                ROWS=rows,
                RANK=self.all_reduce.rank_in_group,
                WIDTH=width,
                BLOCK=2048,
                PROGRAMS=_MUSE_ROW_SCATTER_PROGRAMS,
                NUM_WARPS=4,
                EXIT_BARRIER=False,
                PRODUCER_WRITES_THROUGH=False,
                INT8_BLOCK16=False,
                num_warps=4,
                WAIT_VMEM=self._arch.wait_vmem,
            )
            out_stream = torch.empty_like(stream)
            pre_fp32 = torch.empty_like(stream)
            pre_bf16 = torch.empty_like(branch)
            iris_fused_pull_allgather_muse_attntail[(_MUSE_ROW_GATHER_PROGRAMS,)](
                shard,
                stream,
                alpha,
                beta,
                pre_weight,
                out_stream,
                pre_fp32,
                pre_bf16,
                self.row_gather_flags,
                self.all_reduce.peers.addresses[: self.world_size],
                rows=rows,
                local_rows=local_rows,
                RANK=self.all_reduce.rank_in_group,
                WIDTH=width,
                POST_EPS=post_eps,
                PRE_EPS=pre_eps,
                PRE_WEIGHT_OFFSET=pre_weight_offset,
                FLAG_ROWS=_MUSE_ROW_GATHER_PROGRAMS,
                ELEMENTS_PER_THREAD=8,
                NUM_WARPS=16,
                num_warps=16,
                WAIT_VMEM=self._arch.wait_vmem,
            )
            return out_stream, pre_fp32, pre_bf16
        out_stream = torch.empty_like(stream)
        pre_fp32 = torch.empty_like(stream)
        pre_bf16 = torch.empty_like(branch)
        if post_weight is None and self._twoshot_boundary_serves(rows):
            self._launch_twoshot_boundary(
                branch,
                stream,
                alpha,
                beta,
                pre_weight,
                out_stream,
                pre_fp32,
                pre_bf16,
                post_eps,
                pre_eps,
                pre_weight_offset,
                rows=rows,
                compile_only=False,
            )
            return out_stream, pre_fp32, pre_bf16
        if rows > self.boundary_max_rows:
            raise ValueError(
                f"no fused boundary serves {rows} rows "
                f"(post-norm weight: {post_weight is not None})"
            )
        self._launch_lamport_boundary(
            branch,
            stream,
            post_weight,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            post_eps,
            post_weight_offset,
            pre_eps,
            pre_weight_offset,
            rotate_peers=rows >= _MUSE_BOUNDARY_ROTATE_MIN_ROWS,
            compile_only=False,
        )
        return out_stream, pre_fp32, pre_bf16

    def warmup_symmetric_boundary(
        self,
        post_weight: torch.Tensor | None,
        pre_weight: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> None:
        """Compile the boundary kernels without running them.

        These are the small-boundary Lamport push for each peer order and the
        fused two-shot boundary.

        Rows pick the peer order at launch (staggered from
        ``_MUSE_BOUNDARY_ROTATE_MIN_ROWS`` rows), and startup's warmup and
        capture may reach only one side, so the first batch on the other side
        would compile it while peers wait in the exchange. The two-shot
        boundary has one binary for all of its rows, which capture may not
        reach either.
        """
        if (
            not self.boundary_max_rows
            or self.all_reduce.producer is None
            or self.all_reduce.producer.data is None
        ):
            return
        device = self.all_reduce.device
        if self.twoshot_boundary_max_rows and post_weight is None:
            rows = self.twoshot_boundary_max_rows
            branch = self.all_reduce.acquire_outputs(((rows, _MUSE_BOUNDARY_WIDTH),))[0]
            stream = torch.empty(branch.shape, dtype=torch.float32, device=device)
            alpha = torch.empty(
                (_MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device
            )
            self._launch_twoshot_boundary(
                branch,
                stream,
                alpha,
                torch.empty_like(alpha),
                pre_weight,
                torch.empty_like(stream),
                torch.empty_like(stream),
                torch.empty_like(branch),
                post_eps,
                pre_eps,
                pre_weight_offset,
                rows=rows,
                compile_only=True,
            )
        # The serving branch is the producer output view; its storage is part
        # of the specialization, so warm with the same view.
        branch = self.all_reduce.acquire_outputs(((1, _MUSE_BOUNDARY_WIDTH),))[0]
        stream = torch.empty(branch.shape, dtype=torch.float32, device=device)
        alpha = torch.empty((_MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device)
        beta = torch.empty_like(alpha)
        for rotate_peers in (
            (False, True)
            if self.boundary_max_rows >= _MUSE_BOUNDARY_ROTATE_MIN_ROWS
            else (False,)
        ):
            self._launch_lamport_boundary(
                branch,
                stream,
                post_weight,
                alpha,
                beta,
                pre_weight,
                torch.empty_like(stream),
                torch.empty_like(stream),
                torch.empty_like(branch),
                post_eps,
                post_weight_offset,
                pre_eps,
                pre_weight_offset,
                rotate_peers=rotate_peers,
                compile_only=True,
            )

    def warmup_moetail_boundary(
        self,
        post_weight: torch.Tensor,
        pre_weight: torch.Tensor | None,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> None:
        """Compile the TP4/TP8 column-sharded MLP boundary kernels without peer sync.

        Covers every row bucket of the three ``_MoetailProjection`` launches in
        the intermediate-layer (``HAS_PRE=True``) and last-layer forms, and the
        GEMMs that project the columns past ``_MUSE_MOETAIL_MAX_ROWS`` rows.
        """
        reduction = self.reduction
        if not (
            current_platform().is_cdna4
            and self.world_size in (4, 8)
            and reduction.lamport_region is not None
            and reduction.lamport_epochs is not None
        ):
            return
        from tokenspeed_kernel.ops.gemm import mm

        device = post_weight.device
        rank = self.all_reduce.rank_in_group
        local_width = _MUSE_BOUNDARY_WIDTH // self.world_size
        outputs = _MUSE_MOETAIL_COLUMN_OUTPUTS
        stream = torch.empty(
            (1, _MUSE_BOUNDARY_WIDTH), dtype=torch.float32, device=device
        )
        alpha = torch.empty((_MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device)
        beta = torch.empty((_MUSE_BOUNDARY_WIDTH,), dtype=torch.float32, device=device)
        cols = torch.empty((1, local_width), dtype=torch.bfloat16, device=device)
        out_s = torch.empty_like(stream)
        out_b = torch.empty(
            (1, _MUSE_BOUNDARY_WIDTH), dtype=torch.bfloat16, device=device
        )
        variants: list[tuple[bool, torch.Tensor, float, float]] = [
            (False, post_weight, 0.0, 0.0)
        ]
        if pre_weight is not None:
            variants.append((True, pre_weight, pre_eps, pre_weight_offset))
        col_buckets = (16, 32, 64) if self.world_size == 8 else (16, 32)
        for block_m in col_buckets:
            if block_m * local_width > reduction.lamport_capacity:
                continue
            for has_pre, pre_w, p_eps, p_off in variants:
                iris_columns_lamport_allgather_muse_moetail.warmup(
                    cols,
                    reduction.lamport_region,
                    reduction.lamport_epochs,
                    reduction.lamport_peer_addresses[: self.world_size],
                    stream,
                    post_weight,
                    alpha,
                    beta,
                    pre_w,
                    out_s,
                    out_b if has_pre else cols,
                    1,
                    grid=(1,),
                    RANK=rank,
                    WORLD_SIZE=self.world_size,
                    LOCAL_WIDTH=local_width,
                    MAX_ELEMENTS=reduction.lamport_capacity,
                    BLOCK_M=block_m,
                    OUTPUTS=outputs,
                    POST_EPS=post_eps,
                    POST_WEIGHT_OFFSET=post_weight_offset,
                    PRE_EPS=p_eps,
                    PRE_WEIGHT_OFFSET=p_off,
                    HAS_PRE=has_pre,
                    PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                    num_warps=16,
                )
        # Local-only warmup of the column-shard projections (no peer sync).
        dummy_w = torch.zeros(
            (local_width, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device
        )
        block_k, waves = gluon_rowcta_bf16_gemv_geometry_gfx950(
            _MUSE_BOUNDARY_WIDTH, _MUSE_ROUTE_WIDTH
        )
        dummy_x1 = torch.zeros(
            (1, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device
        )
        block_m = 1
        while (
            block_m <= _MUSE_MOETAIL_MAX_ROWS
            and block_m * local_width <= reduction.lamport_capacity
        ):
            for has_pre, pre_w, p_eps, p_off in variants:
                iris_fused_gemv_lamport_allgather_muse_moetail.warmup(
                    dummy_x1,
                    dummy_w,
                    reduction.lamport_region,
                    reduction.lamport_epochs,
                    reduction.lamport_peer_addresses[: self.world_size],
                    stream,
                    post_weight,
                    alpha,
                    beta,
                    pre_w,
                    out_s,
                    out_b if has_pre else dummy_x1,
                    1,
                    grid=(1,),
                    RANK=rank,
                    WORLD_SIZE=self.world_size,
                    K=_MUSE_ROUTE_WIDTH,
                    LOCAL_WIDTH=local_width,
                    MAX_ELEMENTS=reduction.lamport_capacity,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    WAVES_PER_OUTPUT=waves,
                    POST_EPS=post_eps,
                    POST_WEIGHT_OFFSET=post_weight_offset,
                    PRE_EPS=p_eps,
                    PRE_WEIGHT_OFFSET=p_off,
                    HAS_PRE=has_pre,
                    PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                    num_warps=16,
                    **extern_compile_options(),
                )
            block_m *= 2
        if 16 * local_width <= reduction.lamport_capacity and (
            supports_gluon_mm_a16w16_column_shard_gfx950(
                16, _MUSE_BOUNDARY_WIDTH, local_width, _MUSE_ROUTE_WIDTH
            )
        ):
            dummy_x16 = torch.zeros(
                (16, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device
            )
            dummy_c16 = torch.empty(
                (16, local_width), dtype=torch.bfloat16, device=device
            )
            launch_gluon_mm_a16w16_column_shard_gfx950(dummy_x16, dummy_w, dummy_c16)
        if self.world_size == 8 and 64 * local_width <= reduction.lamport_capacity:
            for warm_m in (33, 64):
                dummy_xm = torch.zeros(
                    (warm_m, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device
                )
                dummy_cm = torch.empty(
                    (warm_m, local_width), dtype=torch.bfloat16, device=device
                )
                mm(dummy_xm, dummy_w, out=dummy_cm)
        if (
            self.world_size == 4
            and _MUSE_MOETAIL_PARTS_BLOCK_M * local_width <= reduction.lamport_capacity
        ):
            compile_gluon_mm_a16w16_skinny_parts_gfx950(dummy_w)
            skinny_x = torch.zeros(
                (_MUSE_MOETAIL_PARTS_BLOCK_M, _MUSE_ROUTE_WIDTH),
                dtype=torch.bfloat16,
                device=device,
            )
            partials, split_k = launch_gluon_mm_a16w16_skinny_parts_gfx950(
                skinny_x, dummy_w
            )
            fp8 = torch.empty(
                (1, _MUSE_BOUNDARY_WIDTH), dtype=torch.float8_e4m3fn, device=device
            )
            scale = torch.empty((1,), dtype=torch.float32, device=device)
            forms = [(*variant, False) for variant in variants]
            if pre_weight is not None:
                forms.append((True, pre_weight, pre_eps, pre_weight_offset, True))
            for has_pre, pre_w, p_eps, p_off, w_fp8 in forms:
                iris_parts_lamport_allgather_muse_moetail.warmup(
                    partials,
                    reduction.lamport_region,
                    reduction.lamport_epochs,
                    reduction.lamport_peer_addresses[: self.world_size],
                    stream,
                    post_weight,
                    alpha,
                    beta,
                    pre_w,
                    out_s,
                    out_b if has_pre else post_weight,
                    fp8 if w_fp8 else post_weight,
                    scale if w_fp8 else alpha,
                    1,
                    grid=(1,),
                    RANK=rank,
                    WORLD_SIZE=self.world_size,
                    LOCAL_WIDTH=local_width,
                    PARTIAL_M=SKINNY_PARTIAL_M,
                    SPLIT_K=split_k,
                    MAX_ELEMENTS=reduction.lamport_capacity,
                    BLOCK_M=_MUSE_MOETAIL_PARTS_BLOCK_M,
                    OUTPUTS=outputs,
                    POST_EPS=post_eps,
                    POST_WEIGHT_OFFSET=post_weight_offset,
                    PRE_EPS=p_eps,
                    PRE_WEIGHT_OFFSET=p_off,
                    HAS_PRE=has_pre,
                    WRITE_FP8=w_fp8,
                    PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                    num_warps=16,
                )

    def _launch_lamport_boundary(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        out_stream: torch.Tensor,
        pre_fp32: torch.Tensor,
        pre_bf16: torch.Tensor,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
        *,
        rotate_peers: bool,
        compile_only: bool,
    ) -> None:
        assert self.boundary_mailbox is not None
        assert self.boundary_epochs is not None
        kernel = iris_fused_lamport_allreduce_muse_attntail
        args = (
            branch,
            self.boundary_mailbox,
            stream,
            post_weight if post_weight is not None else branch,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            self.boundary_epochs,
            self.all_reduce.peers.addresses[: self.world_size],
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=self.all_reduce.world_size,
            WIDTH=branch.shape[1],
            MAX_ROWS=self.boundary_max_rows,
            POST_EPS=post_eps,
            POST_WEIGHT_OFFSET=post_weight_offset,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            POST_HAS_WEIGHT=post_weight is not None,
            SENDERS=_MUSE_BOUNDARY_SENDERS,
            ROTATE_PEERS=rotate_peers,
            ELEMENTS_PER_THREAD=8,
            NUM_WARPS=16,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=16,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(branch.shape[0], _MUSE_BOUNDARY_SENDERS + 1)](*args, **options)

    def _launch_twoshot_boundary(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        out_stream: torch.Tensor,
        pre_fp32: torch.Tensor,
        pre_bf16: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        pre_weight_offset: float,
        *,
        rows: int,
        compile_only: bool,
    ) -> None:
        """Launch the fused two-shot boundary for ``rows`` rows.

        The kernel is ``iris_fused_lamport_twoshot_muse_attntail``, on
        ``rows`` rows of producer output. ``branch`` is the producer view, so
        the kernel reads the same input as the unfused two-shot
        (``reduce_outputs``) would.
        """
        if self.twoshot_boundary_region is None:
            raise RuntimeError("the fused two-shot boundary is not prepared")
        if not 0 < rows <= self.twoshot_boundary_max_rows or rows % self.world_size:
            raise ValueError(f"the fused two-shot boundary cannot serve {rows} rows")
        if branch.data_ptr() != self.all_reduce.producer.data.data_ptr():
            raise ValueError("the fused two-shot boundary reads the producer view")
        kernel = iris_fused_lamport_twoshot_muse_attntail
        args = (
            branch,
            self.twoshot_boundary_region,
            stream,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            self.twoshot_boundary_sender_epochs,
            self.twoshot_boundary_finisher_epochs,
            self.twoshot_boundary_peers,
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=self.world_size,
            WIDTH=_MUSE_BOUNDARY_WIDTH,
            MAX_SHARD_ELEMENTS=self.twoshot_boundary_region.shape[-1],
            MAX_LOCAL_ROWS=self.twoshot_boundary_max_rows // self.world_size,
            POST_EPS=post_eps,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            # One 16-wave program normalizes a whole row in the Triton
            # boundary's reduce layout (16 warps), which keeps the norms' bits.
            ELEMENTS_PER_THREAD=_MUSE_BOUNDARY_WIDTH // (64 * 16),
            NUM_WARPS=16,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=16,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            # Four 2048-element senders cover each shard row on every rank.
            senders = 4 * (rows // self.world_size)
            kernel[(senders + rows,)](*args, **options)

    def _sliding_attention_config(
        self,
        rows: int,
        requests: int,
        k_cache: torch.Tensor,
        max_seqlen_k: int,
        window_left: int,
        softmax_scale: float,
    ):
        """The sliding split-decode config the fused tail serves for rows FP8
        query rows of 16 heads of 64 from requests requests, or None. The tail
        serves 8 verify rows per request only: plain decode (one row per
        request) declines."""
        if (
            self.attntail_region is None
            or k_cache.dtype != torch.float8_e4m3fn
            or rows != 8 * requests
            or not 0 < rows <= _MUSE_ATTNTAIL_MAX_ROWS
            or window_left < 0
        ):
            return None
        config = mha_decode_config(
            # Only the query's shape and dtype select the config.
            q=torch.empty((rows, 16, 64), dtype=torch.float8_e4m3fn, device="meta"),
            k_cache=k_cache,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=8,
            window_left=window_left,
            softmax_scale=softmax_scale,
        )
        # The tail runs the 4-wave, one-row-block sliding split with the merge.
        if (
            not config.is_sliding
            or config.num_row_blocks != 1
            or config.num_warps != 4
            or config.num_kv_splits < 2
            or config.num_kv_heads != 2
        ):
            return None
        return config

    def can_sliding_attention_boundary(
        self,
        rows: int,
        requests: int,
        k_cache: torch.Tensor,
        max_seqlen_k: int,
        window_left: int,
        softmax_scale: float,
        weight: torch.Tensor,
        stream: torch.Tensor,
    ) -> bool:
        """Whether sliding_attention_boundary serves rows decode rows of
        requests requests (the length of the cache's seq_lens).

        TP8 gfx950, FP8 KV, 8 or 16 verify rows of 16 query heads of 64, the
        4-wave sliding split, and this rank's [8192, 1024] BF16 o_proj.
        """
        return (
            self._sliding_attention_config(
                rows, requests, k_cache, max_seqlen_k, window_left, softmax_scale
            )
            is not None
            and weight.shape == (_MUSE_BOUNDARY_WIDTH, 1024)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and stream.shape == (rows, _MUSE_BOUNDARY_WIDTH)
            and stream.dtype == torch.float32
            and stream.is_contiguous()
        )

    def sliding_attention_boundary(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        max_seqlen_k: int,
        window_left: int,
        softmax_scale: float,
        gate: torch.Tensor,
        weight: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor | None,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        gate_eps: float,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sliding decode attention through the attention boundary in one launch.

        Attends the prepared FP8 query over the cache, applies the gated
        per-head norm, projects through this rank's o_proj, all-reduces the
        partials (two-shot), updates the FP32 residual and normalizes it for
        MoE. Returns the FP32 residual, the FP32 router input and the BF16
        pre-expert input, as all_reduce_symmetric_boundary does after
        attention, weightless_rmsnorm_gated_sigmoid and the projection.
        gate is the [rows, 1024] gate logits (a strided view is fine).
        """
        rows = q.shape[0]
        config = self._sliding_attention_config(
            rows,
            cache_seqlens.shape[0],
            k_cache,
            max_seqlen_k,
            window_left,
            softmax_scale,
        )
        assert config is not None and q.shape == (rows, 16, 64)
        assert q.dtype == torch.float8_e4m3fn and gate.stride(1) == 1
        splits = config.num_kv_splits
        mid_o = torch.empty(
            (rows, config.num_q_heads, splits, config.head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        mid_lse = torch.empty(
            (rows, config.num_q_heads, splits), dtype=torch.float32, device=q.device
        )
        out_stream = torch.empty_like(stream)
        pre_fp32 = torch.empty_like(stream)
        pre_bf16 = torch.empty(stream.shape, dtype=torch.bfloat16, device=q.device)
        iris_fused_sliding_attention_twoshot_muse_attntail[(_MUSE_ATTNTAIL_PROGRAMS,)](
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            mid_o,
            mid_lse,
            self.attntail_counters,
            gate,
            gate.stride(0),
            weight,
            self.attention_buffer,
            self.attntail_epochs,
            self.attntail_region,
            self.attntail_region_peers,
            self.attntail_sums,
            self.attntail_sums_peers,
            stream,
            post_weight if post_weight is not None else pre_weight,
            alpha,
            beta,
            pre_weight,
            out_stream,
            pre_fp32,
            pre_bf16,
            rows,
            Q_STRIDE_B=q.stride(0),
            Q_STRIDE_H=q.stride(1),
            Q_STRIDE_D=q.stride(2),
            SM_SCALE=config.sm_scale,
            PAGE_TABLE_STRIDE=page_table.stride(0),
            PAGE_SIZE=config.page_size,
            NUM_KV_SPLITS=splits,
            MAX_SEQLEN_Q=8,
            NUM_Q_HEADS=config.num_q_heads,
            NUM_KV_HEADS=config.num_kv_heads,
            HEAD_DIM=config.head_dim,
            BLOCK_M=config.block_m,
            BLOCK_N=config.block_n,
            WINDOW_LEFT=config.window_left,
            IS_FP8=True,
            NUM_REQUESTS=config.num_requests,
            WIDTH=_MUSE_BOUNDARY_WIDTH,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=self.world_size,
            MAX_SHARD_ELEMENTS=self.attntail_region.shape[-1],
            MAX_ROWS=_MUSE_ATTNTAIL_MAX_ROWS,
            # (row, part) finishers: 8 per row at 8 rows, 4 at 16 (CU budget).
            PARTS=8 if rows <= 8 else 4,
            GATE_EPS=gate_eps,
            POST_EPS=post_eps,
            POST_WEIGHT_OFFSET=post_weight_offset,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            POST_HAS_WEIGHT=post_weight is not None,
            RESERVED_LDS=_MUSE_ATTNTAIL_RESERVED_LDS,
            NUM_STAGES=config.num_stages,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=config.num_warps,
            **extern_compile_options(),
        )
        return out_stream, pre_fp32, pre_bf16

    def _moetail_rows_projection(self, rows: int) -> _MoetailProjection | None:
        """Return who projects ``rows`` in the fused tail, or None past its rows."""
        reduction = self.reduction
        if (
            not current_platform().is_cdna4
            or self.world_size not in (4, 8)
            or rows < 1
            or reduction.lamport_region is None
        ):
            return None
        local_width = _MUSE_BOUNDARY_WIDTH // self.world_size
        bucket_fits = (
            1 << (rows - 1).bit_length()
        ) * local_width <= reduction.lamport_capacity
        if rows <= _MUSE_MOETAIL_MAX_ROWS:
            # Senders repeat the replicated GEMV's per-output reduction, each
            # storing an even number of outputs in its 16 subgroups.
            block_k, waves = gluon_rowcta_bf16_gemv_geometry_gfx950(
                _MUSE_BOUNDARY_WIDTH, _MUSE_ROUTE_WIDTH
            )
            fits = (
                bucket_fits
                and 8 % waves == 0
                and block_k % (64 * waves) == 0
                and _MUSE_ROUTE_WIDTH % block_k == 0
            )
            return _MoetailProjection.GEMV if fits else None
        if self.world_size == 8:
            fits = rows <= _MUSE_MOETAIL_COLUMN_MAX_ROWS and bucket_fits
            return _MoetailProjection.COLUMNS if fits else None
        if supports_gluon_mm_a16w16_column_shard_gfx950(
            rows, _MUSE_BOUNDARY_WIDTH, local_width, _MUSE_ROUTE_WIDTH
        ):
            return _MoetailProjection.COLUMNS if bucket_fits else None
        fits = (
            # A sender block is at least one whole mailbox block of rows.
            max(rows, _MUSE_MOETAIL_PARTS_BLOCK_M) * local_width
            <= reduction.lamport_capacity
            and supports_gluon_mm_a16w16_skinny_parts_gfx950(
                rows, local_width, _MUSE_ROUTE_WIDTH
            )
        )
        return _MoetailProjection.PARTIALS if fits else None

    def _moetail_projection(
        self,
        rows: int,
        weight: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor | None,
    ) -> _MoetailProjection | None:
        """Return who projects ``rows`` in the fused tail, or None if it does not apply."""
        projection = self._moetail_rows_projection(rows)
        if (
            projection is None
            or weight.shape != (_MUSE_BOUNDARY_WIDTH, _MUSE_ROUTE_WIDTH)
            or weight.dtype != torch.bfloat16
            or weight.device != self.all_reduce.device
            or not weight.is_contiguous()
            or stream.shape != (rows, _MUSE_BOUNDARY_WIDTH)
            or stream.dtype != torch.float32
            or stream.device != weight.device
            or not stream.is_contiguous()
        ):
            return None
        vectors = [(post_weight, torch.bfloat16), (alpha, torch.float32)]
        vectors.append((beta, torch.float32))
        if pre_weight is not None:
            vectors.append((pre_weight, torch.bfloat16))
        if not all(
            value is not None
            and value.shape == (_MUSE_BOUNDARY_WIDTH,)
            and value.dtype == dtype
            and value.device == weight.device
            and value.is_contiguous()
            for value, dtype in vectors
        ):
            return None
        return projection

    def can_gemv_all_gather_boundary(
        self,
        rows: int,
        weight: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor | None,
    ) -> bool:
        """Check the decode post-expert projection, gather and boundary contract.

        ``weight`` is the replicated ``[8192, 4096]`` projection; the rows are
        gathered through the Lamport one-shot mailbox. TP8 takes up to
        ``_MUSE_MOETAIL_COLUMN_MAX_ROWS`` rows, TP4 as many as
        the skinny GEMM's partials.
        """
        return (
            self._moetail_projection(
                rows, weight, stream, post_weight, alpha, beta, pre_weight
            )
            is not None
        )

    def gemv_all_gather_boundary_writes_fp8(self, rows: int) -> bool:
        """Whether ``gemv_all_gather_boundary`` can write the FP8 rows of ``rows``.

        Only the launch that sums the skinny GEMM's partials has that form.
        """
        return self._moetail_rows_projection(rows) is _MoetailProjection.PARTIALS

    def gemv_all_gather_boundary(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        stream: torch.Tensor,
        post_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor | None,
        post_eps: float,
        post_weight_offset: float,
        pre_eps: float,
        pre_weight_offset: float,
        *,
        step: torch.Tensor | None = None,
        entry: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        write_fp8: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Project this rank's columns of each row, gather the rows, update the residual.

        Returns ``(out_stream, pre_bf16, pre_fp8_pair)``. Up to
        ``_MUSE_MOETAIL_MAX_ROWS`` rows each row matches the replicated
        single-row GEMV; 9-32 rows match the replicated decode GEMM; TP8
        33-64 rows project each rank's column shard via ``gemm.mm``; TP4
        33-152 rows project each rank's 2,048-column shard via skinny
        ``SPLIT_K=8`` partials summed inside the Lamport push. When
        ``write_fp8`` is True (requires ``pre_weight`` and
        ``gemv_all_gather_boundary_writes_fp8(rows)``),
        also writes per-row FP8 E4M3 codes and FP32 scale in the same launch,
        matching ``post_norm_residual_pre_norm_bf16_fp8`` bit for bit.

        For the boundary before the first monokernel, pass an entry tuple
        of FP32 owned residual output, int32 request end lengths, int32 row
        lengths output and chain length. For the boundary after the last
        monokernel, pass its step counter instead. Program zero advances it
        once and the pre-norm uses the final affine RMSNorm reduction order.
        """
        projection = self._moetail_projection(
            x.shape[0], weight, stream, post_weight, alpha, beta, pre_weight
        )
        assert projection is not None
        rows = x.shape[0]
        assert x.shape == (rows, _MUSE_ROUTE_WIDTH) and x.dtype == torch.bfloat16
        assert x.is_contiguous() and x.device == weight.device
        if write_fp8 and (
            pre_weight is None or not self.gemv_all_gather_boundary_writes_fp8(rows)
        ):
            raise ValueError(
                f"the FP8 rows need the skinny GEMM's partials and a next norm, "
                f"got TP{self.world_size}, {rows} rows, {pre_weight is not None=}"
            )
        if pre_weight is None:
            # Unused without a next norm: one specialization for every caller.
            pre_eps = pre_weight_offset = 0.0
        rank = self.all_reduce.rank_in_group
        local_width = _MUSE_BOUNDARY_WIDTH // self.world_size
        owned = ends = lengths = chain = None
        if entry is not None:
            owned, ends, lengths, chain = entry
            if not (
                step is None
                and pre_weight is not None
                and owned.shape == (rows, local_width)
                and owned.dtype == torch.float32
                and chain > 0
                and rows % chain == 0
                and ends.shape == (rows // chain,)
                and lengths.shape == (rows,)
                and ends.dtype == lengths.dtype == torch.int32
                and all(
                    t.is_contiguous() and t.device == x.device
                    for t in (owned, ends, lengths)
                )
            ):
                raise ValueError("Invalid monokernel entry buffers or chain length")
        if step is not None and not (
            pre_weight is not None
            and step.shape == (2,)
            and step.dtype == torch.int32
            and step.device == x.device
            and step.is_contiguous()
        ):
            raise ValueError("The last boundary needs a gain and an int32 step pair")
        reduction = self.reduction
        out_stream = torch.empty_like(stream)
        pre_bf16 = (
            torch.empty(stream.shape, dtype=torch.bfloat16, device=stream.device)
            if pre_weight is not None
            else None
        )
        local_weight = weight[rank * local_width : (rank + 1) * local_width]
        if projection is _MoetailProjection.PARTIALS:
            if entry is not None or step is not None:
                raise ValueError("The partials launch has no monokernel boundary")
            pre_fp8_pair: tuple[torch.Tensor, torch.Tensor] | None = None
            if write_fp8:
                pre_fp8_pair = (
                    torch.empty(
                        stream.shape, dtype=torch.float8_e4m3fn, device=stream.device
                    ),
                    torch.empty((rows,), dtype=torch.float32, device=stream.device),
                )
            partials, split_k = launch_gluon_mm_a16w16_skinny_parts_gfx950(
                x, local_weight
            )
            outputs = _MUSE_MOETAIL_COLUMN_OUTPUTS
            block_m = _MUSE_MOETAIL_PARTS_BLOCK_M
            senders = triton.cdiv(rows, block_m) * (local_width // outputs)
            iris_parts_lamport_allgather_muse_moetail[(senders + rows,)](
                partials,
                reduction.lamport_region,
                reduction.lamport_epochs,
                reduction.lamport_peer_addresses[: self.world_size],
                stream,
                post_weight,
                alpha,
                beta,
                pre_weight if pre_weight is not None else post_weight,
                out_stream,
                pre_bf16 if pre_bf16 is not None else post_weight,
                pre_fp8_pair[0] if pre_fp8_pair is not None else post_weight,
                pre_fp8_pair[1] if pre_fp8_pair is not None else alpha,
                rows,
                RANK=rank,
                WORLD_SIZE=self.world_size,
                LOCAL_WIDTH=local_width,
                PARTIAL_M=SKINNY_PARTIAL_M,
                SPLIT_K=split_k,
                MAX_ELEMENTS=reduction.lamport_capacity,
                BLOCK_M=block_m,
                OUTPUTS=outputs,
                POST_EPS=post_eps,
                POST_WEIGHT_OFFSET=post_weight_offset,
                PRE_EPS=pre_eps,
                PRE_WEIGHT_OFFSET=pre_weight_offset,
                HAS_PRE=pre_weight is not None,
                WRITE_FP8=write_fp8,
                PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                num_warps=16,
            )
            return out_stream, pre_bf16, pre_fp8_pair
        if projection is _MoetailProjection.COLUMNS:
            from tokenspeed_kernel.ops.gemm import mm

            columns = torch.empty(
                rows, local_width, dtype=torch.bfloat16, device=x.device
            )
            if supports_gluon_mm_a16w16_column_shard_gfx950(
                rows, weight.shape[0], local_width, weight.shape[1]
            ):
                launch_gluon_mm_a16w16_column_shard_gfx950(x, local_weight, columns)
            else:
                result = mm(x, local_weight, out=columns)
                if result.data_ptr() != columns.data_ptr():
                    columns.copy_(result)
            outputs = _MUSE_MOETAIL_COLUMN_OUTPUTS
            # Sixteen-subgroup senders of `outputs` columns each, then one
            # reducer per row.
            iris_columns_lamport_allgather_muse_moetail[
                (local_width // outputs + rows,)
            ](
                columns,
                reduction.lamport_region,
                reduction.lamport_epochs,
                reduction.lamport_peer_addresses[: self.world_size],
                stream,
                post_weight,
                alpha,
                beta,
                pre_weight if pre_weight is not None else post_weight,
                out_stream,
                # Unused without a next norm: pass this launch's own columns, as
                # the warmup does, so the compiled form does not depend on `x`.
                pre_bf16 if pre_bf16 is not None else columns,
                rows,
                step_ptr=step,
                owned_ptr=owned,
                lens_ptr=ends,
                row_lens_ptr=lengths,
                chain=chain,
                RANK=rank,
                WORLD_SIZE=self.world_size,
                LOCAL_WIDTH=local_width,
                MAX_ELEMENTS=reduction.lamport_capacity,
                BLOCK_M=1 << (rows - 1).bit_length(),
                OUTPUTS=outputs,
                POST_EPS=post_eps,
                POST_WEIGHT_OFFSET=post_weight_offset,
                PRE_EPS=pre_eps,
                PRE_WEIGHT_OFFSET=pre_weight_offset,
                HAS_PRE=pre_weight is not None,
                PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                num_warps=16,
            )
            return out_stream, pre_bf16, None
        block_k, waves = gluon_rowcta_bf16_gemv_geometry_gfx950(*weight.shape)
        # Sixteen-subgroup programs of 16 // waves outputs each, then one
        # reducer per row.
        iris_fused_gemv_lamport_allgather_muse_moetail[
            (local_width * waves // 16 + rows,)
        ](
            x,
            local_weight,
            reduction.lamport_region,
            reduction.lamport_epochs,
            reduction.lamport_peer_addresses[: self.world_size],
            stream,
            post_weight,
            alpha,
            beta,
            pre_weight if pre_weight is not None else post_weight,
            out_stream,
            pre_bf16 if pre_bf16 is not None else x,
            rows,
            step_ptr=step,
            owned_ptr=owned,
            lens_ptr=ends,
            row_lens_ptr=lengths,
            chain=chain,
            RANK=rank,
            WORLD_SIZE=self.world_size,
            K=_MUSE_ROUTE_WIDTH,
            LOCAL_WIDTH=local_width,
            MAX_ELEMENTS=reduction.lamport_capacity,
            BLOCK_M=1 << (rows - 1).bit_length(),
            BLOCK_K=block_k,
            WAVES_PER_OUTPUT=waves,
            POST_EPS=post_eps,
            POST_WEIGHT_OFFSET=post_weight_offset,
            PRE_EPS=pre_eps,
            PRE_WEIGHT_OFFSET=pre_weight_offset,
            HAS_PRE=pre_weight is not None,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=16,
            # The device library of the GEMV's per-step pin (_extern.arithmetic_fence).
            **extern_compile_options(),
        )
        return out_stream, pre_bf16, None

    def can_all_reduce_routed_rmsnorm_sum(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor,
        num_tokens: int,
        topk: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        weight_offset: float,
    ) -> bool:
        """Check the gfx950 TP4/TP8 routed-normalization collective contract."""
        width = int(norm_weight.shape[0]) if norm_weight.ndim == 1 else 0
        return (
            current_platform().is_cdna4
            and self.world_size in (4, 8)
            and self.all_reduce.dtype == torch.bfloat16
            and 0 < num_tokens
            and routes.ndim == 2
            and (
                num_tokens <= 16
                or (
                    num_tokens <= self.routed_lamport_max_rows
                    and topk == 8
                    and width == 4096
                    and weight_offset == 1.0
                    and self.reduction.lamport_region is not None
                    and self.reduction.lamport_epochs is not None
                    and num_tokens * width <= self.reduction.lamport_max_numel
                )
                or self._routed_twoshot_serves(
                    num_tokens, topk, width, weight_offset, routes.stride(0)
                )
            )
            and topk > 0
            and routes.dtype == torch.bfloat16
            and routes.device == self.all_reduce.device
            and routes.stride(1) == 1
            and routes.shape[0] >= num_tokens * topk
            and routes.shape[1] >= width
            and route_map.shape == (num_tokens * topk,)
            and route_map.dtype == torch.int32
            and route_map.device == self.all_reduce.device
            and route_map.is_contiguous()
            and route_weights.shape == (num_tokens, topk)
            and route_weights.dtype == torch.float32
            and route_weights.device == self.all_reduce.device
            and route_weights.is_contiguous()
            and width > 0
            and width <= 65536
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.device == self.all_reduce.device
            and norm_weight.is_contiguous()
            and self.all_reduce.producer.data is not None
            and self.gather.output is not None
            and self.all_reduce.producer_pull.ready_flags is not None
            and num_tokens * width <= self.all_reduce.producer_direct_max_numel
            and (
                num_tokens <= self.all_reduce.producer_pull.ready_flags.shape[0]
                or self._routed_twoshot_serves(
                    num_tokens, topk, width, weight_offset, routes.stride(0)
                )
            )
        )

    def all_reduce_routed_rmsnorm_sum(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor,
        num_tokens: int,
        topk: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> torch.Tensor:
        """Normalize and sum local routes while reducing the result across TP4/TP8."""
        if not self.can_all_reduce_routed_rmsnorm_sum(
            routes,
            route_map,
            num_tokens,
            topk,
            route_weights,
            norm_weight,
            weight_offset,
        ):
            raise RuntimeError("unsupported Iris routed-normalization collective")
        if (
            (self.world_size == 4 and num_tokens > self.routed_lamport_max_rows)
            or (
                self.world_size == 8
                and num_tokens >= _MUSE_ROUTED_TWOSHOT_MIN_CAPACITY_ROWS_TP8
            )
        ) and self._routed_twoshot_serves(
            num_tokens, topk, norm_weight.shape[0], weight_offset, routes.stride(0)
        ):
            assert self.gather.output is not None
            output = self.gather.output[: num_tokens * _MUSE_ROUTE_WIDTH].view(
                num_tokens, _MUSE_ROUTE_WIDTH
            )
            self._launch_routed_twoshot(
                routes,
                route_map,
                route_weights,
                norm_weight,
                output,
                num_tokens,
                eps,
                weight_offset,
                reduce_scatter_only=False,
                compile_only=False,
            )
            return output
        if (
            topk == 8
            and norm_weight.shape[0] == 4096
            and weight_offset == 1.0
            and self.reduction.lamport_region is not None
            and self.reduction.lamport_epochs is not None
            and num_tokens * 4096 <= self.reduction.lamport_max_numel
        ):
            assert self.gather.output is not None
            self._launch_routed_lamport(
                routes,
                route_map,
                route_weights,
                norm_weight,
                num_tokens,
                eps,
                compile_only=False,
            )
            return self.gather.output[: num_tokens * 4096].view(num_tokens, 4096)
        assert self.all_reduce.producer.data is not None
        assert self.gather.output is not None
        assert self.all_reduce.producer_pull.ready_flags is not None
        width = int(norm_weight.shape[0])
        block = triton.next_power_of_2(width)
        num_warps = 8
        iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum[(num_tokens,)](
            routes,
            route_map,
            route_weights,
            norm_weight,
            self.all_reduce.producer.data,
            self.gather.output,
            self.all_reduce.producer_pull.ready_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rank=self.all_reduce.rank_in_group,
            width=width,
            row_stride=routes.stride(0),
            topk=topk,
            eps=eps,
            weight_offset=weight_offset,
            block=block,
            num_warps=num_warps,
        )
        return self.gather.output[: num_tokens * width].view(num_tokens, width)

    def can_reduce_column_routed_rmsnorm_sum(self, rows: int) -> bool:
        """Whether expert TP8 completes ``rows`` tokens' routes column-owned.

        Depends only on the row count and prepared capacity, so every rank
        decides alike.
        """
        return 0 < rows <= self.column_routes_max_rows

    def reduce_column_routed_rmsnorm_sum(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> torch.Tensor:
        """Sum expert TP8 partial routes, normalize, weight and sum them, in one launch.

        ``routes`` holds this rank's partial routes, contiguous BF16
        ``[rows * 8, 4096]`` in token and route order. Rank q completes
        columns ``[512q, 512q + 512)`` of every route as the Lamport two-shot
        all-reduce would and publishes them to every rank; every rank then
        applies the routed RMSNorm (gain first; inverse RMS bitwise equal to
        the portable kernel's) and the weighted route sum (within one BF16 ULP
        of the portable kernel's). Returns independent BF16 ``[rows, 4096]``,
        equal on every rank. The final BF16 sum retains the sign of zero
        through the two-shot window. Above it, negative zero becomes
        positive zero to match the token-owner gather.
        """
        rows = route_weights.shape[0]
        assert self.can_reduce_column_routed_rmsnorm_sum(rows)
        assert routes.shape == (rows * _MUSE_TOPK, _MUSE_ROUTE_WIDTH)
        assert routes.dtype == torch.bfloat16 and routes.is_contiguous()
        assert route_weights.shape == (rows, _MUSE_TOPK)
        assert route_weights.dtype == torch.float32 and route_weights.is_contiguous()
        assert norm_weight.shape == (_MUSE_ROUTE_WIDTH,)
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
        assert all(
            value.device == self.all_reduce.device
            for value in (routes, route_weights, norm_weight)
        )
        output = torch.empty(
            (rows, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=routes.device
        )
        # Per token: a sender per (route, peer), a completer per route and a
        # finisher per column owner.
        programs = _MUSE_TOPK * (self.world_size - 1) + _MUSE_TOPK + self.world_size
        iris_fused_lamport_column_routed_rmsnorm_sum[(rows * programs,)](
            routes,
            route_weights,
            norm_weight,
            output,
            self.column_routes_region,
            self.column_routes_epochs,
            self.column_routes_peer_addresses,
            rows,
            RANK=self.all_reduce.rank_in_group,
            MAX_ROWS=self.column_routes_max_rows,
            EPS=eps,
            WEIGHT_OFFSET=weight_offset,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=1,
        )
        return output

    def can_reduce_scatter_routed_rmsnorm_sum_all_gather(self, rows: int) -> bool:
        """Whether expert TP8 can complete ``rows`` tokens' routes on their owners.

        Depends only on the row count and prepared capacity, so every rank
        decides alike; a producer may then write into
        ``acquire_owned_route_input`` before the reduction.
        """
        return (
            self.world_size == 8
            and self.reduction.lamport_region is not None
            and self.route_scatter_min_rows is not None
            and self.route_scatter_min_rows <= rows < _MUSE_OWNED_MIN_ROWS
            and rows <= self.owned_route_max_rows
            and triton.cdiv(rows, self.world_size) * _MUSE_ROUTE_WIDTH
            <= self.reduction.lamport_max_numel
        )

    def reduce_scatter_routed_rmsnorm_sum_all_gather(
        self,
        routes: torch.Tensor,
        rows: int,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> torch.Tensor:
        """Sum expert TP routes on token owners, normalize there, gather the sums.

        ``routes`` holds this rank's canonical partial routes
        ``[rows * 8, 4096]``, ideally written into ``acquire_owned_route_input``.
        ``reduce_scatter_owned_routes`` completes each owner's
        ceil(rows / 8) tokens; the owner applies the routed RMSNorm and
        weighted sum in the portable path's order (equal up to BF16
        rounding) and the BF16 ``[rows, 4096]`` sums are gathered through
        the Lamport one-shot mailbox into independent storage.
        """
        assert self.can_reduce_scatter_routed_rmsnorm_sum_all_gather(rows)
        assert route_weights.shape == (rows, _MUSE_TOPK)
        assert route_weights.dtype == torch.float32 and route_weights.is_contiguous()
        assert norm_weight.shape == (_MUSE_ROUTE_WIDTH,)
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
        assert all(
            value.device == self.all_reduce.device
            for value in (route_weights, norm_weight)
        )
        # The Lamport mailbox gather that follows has no entry wait, so this
        # reduce-scatter waits at exit for peers' reads of the route input.
        owned = self.reduce_scatter_owned_routes(routes, None, rows, exit_wait=True)
        output = torch.empty(
            (rows, _MUSE_ROUTE_WIDTH),
            dtype=torch.bfloat16,
            device=self.all_reduce.device,
        )
        self._launch_route_sum_gather(
            owned,
            route_weights,
            norm_weight,
            output,
            rows,
            eps,
            weight_offset,
            compile_only=False,
        )
        return output

    def _launch_routed_lamport(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        num_tokens: int,
        eps: float,
        *,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_lamport_allreduce_routed_rmsnorm_sum
        args = (
            routes,
            route_map,
            route_weights,
            norm_weight,
            self.gather.output,
            self.reduction.lamport_region,
            self.reduction.lamport_epochs,
            self.reduction.lamport_peer_addresses[: self.world_size],
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=_MUSE_ROUTE_WIDTH,
            row_stride=routes.stride(0),
            EPS=eps,
            MAX_ELEMENTS=self.reduction.lamport_capacity,
            PORTABLE_MATH=num_tokens >= _MUSE_ROUTED_PORTABLE_MATH_MIN_ROWS,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            num_warps=1,
            WAIT_STORES=self._arch.wait_stores,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(num_tokens * (_MUSE_ROUTE_WIDTH // 512),)](*args, **options)

    def warmup_routed_lamport(
        self, norm_weight: torch.Tensor, eps: float, weight_offset: float
    ) -> None:
        """Compile the one-shot routed sum's PORTABLE_MATH form without running it.

        Few batches take it, such as a TP8 prefill of 17 to 23 rows, and
        startup's warmup prefill and decode capture may reach none of them.
        """
        rows = min(
            self.routed_lamport_max_rows,
            self.reduction.lamport_max_numel // _MUSE_ROUTE_WIDTH,
        )
        if rows < _MUSE_ROUTED_PORTABLE_MATH_MIN_ROWS:
            return
        device = self.all_reduce.device
        routes = torch.empty(
            (rows * _MUSE_TOPK, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device
        )
        route_map = torch.empty((rows * _MUSE_TOPK,), dtype=torch.int32, device=device)
        route_weights = torch.empty(
            (rows, _MUSE_TOPK), dtype=torch.float32, device=device
        )
        if not self.can_all_reduce_routed_rmsnorm_sum(
            routes,
            route_map,
            rows,
            _MUSE_TOPK,
            route_weights,
            norm_weight,
            weight_offset,
        ):
            return
        self._launch_routed_lamport(
            routes,
            route_map,
            route_weights,
            norm_weight,
            rows,
            eps,
            compile_only=True,
        )

    def _warmup_routed_twoshot(self) -> None:
        """Compile both fused Lamport two-shot routed-sum variants at startup."""
        if self.routed_twoshot_region is None:
            return
        device = self.all_reduce.device
        routed_rows = self.routed_twoshot_max_rows
        dummy_routes = torch.empty(
            (routed_rows * _MUSE_TOPK, _MUSE_ROUTE_WIDTH),
            dtype=torch.bfloat16,
            device=device,
        )
        dummy_map = torch.empty(
            (routed_rows * _MUSE_TOPK,), dtype=torch.int32, device=device
        )
        dummy_weights = torch.empty(
            (routed_rows, _MUSE_TOPK), dtype=torch.float32, device=device
        )
        dummy_norm = torch.empty(
            (_MUSE_ROUTE_WIDTH,), dtype=torch.bfloat16, device=device
        )
        # Use the outputs of the served launches: Triton keys on whether a
        # tensor's storage fits a 2 GiB buffer, and the Iris heap may not. TP8
        # serves only the all-reduce form.
        forms = [(False, routed_rows, self.gather.output)]
        if self.world_size == 4:
            forms.append(
                (
                    True,
                    routed_rows // self.world_size,
                    self.all_reduce.producer_pull.scratch,
                )
            )
        for reduce_scatter_only, out_rows, buffer in forms:
            assert buffer is not None
            self._launch_routed_twoshot(
                dummy_routes,
                dummy_map,
                dummy_weights,
                dummy_norm,
                buffer[: out_rows * _MUSE_ROUTE_WIDTH].view(
                    out_rows, _MUSE_ROUTE_WIDTH
                ),
                routed_rows,
                1e-6,
                1.0,
                reduce_scatter_only=reduce_scatter_only,
                compile_only=True,
            )

    def warmup_reduce_outputs(self) -> None:
        """Compile the two-shot pull that ``reduce_outputs`` takes between
        the Lamport two-shot and owned-row windows, and any prepared fused
        routed two-shot variants, without running them."""
        self.reduction.warmup_pull_two_shot(self.gather.output)
        self._warmup_routed_twoshot()

    def warmup_reduce_scatter_routed_rmsnorm_sum_all_gather(
        self, norm_weight: torch.Tensor, eps: float, weight_offset: float
    ) -> None:
        """Compile the owner-side route norm and gather without running it.

        Startup's warmup prefill takes owned rows, and decode capture may not
        reach the row window, so the first such batch would compile it.
        """
        rows = self.route_scatter_min_rows
        if rows is None or not self.can_reduce_scatter_routed_rmsnorm_sum_all_gather(
            rows
        ):
            return
        device = self.all_reduce.device
        self._launch_route_sum_gather(
            self.owned_route_output[: triton.cdiv(rows, self.world_size)],
            torch.empty((rows, _MUSE_TOPK), dtype=torch.float32, device=device),
            norm_weight,
            torch.empty((rows, _MUSE_ROUTE_WIDTH), dtype=torch.bfloat16, device=device),
            rows,
            eps,
            weight_offset,
            compile_only=True,
        )

    def _launch_route_sum_gather(
        self,
        owned: torch.Tensor,
        route_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        rows: int,
        eps: float,
        weight_offset: float,
        *,
        compile_only: bool,
    ) -> None:
        kernel = iris_fused_routed_rmsnorm_sum_lamport_allgather
        args = (
            owned,
            route_weights,
            norm_weight,
            output,
            self.reduction.lamport_region,
            self.reduction.lamport_epochs,
            self.reduction.lamport_peer_addresses[: self.world_size],
            rows,
        )
        options = dict(
            RANK=self.all_reduce.rank_in_group,
            WIDTH=_MUSE_ROUTE_WIDTH,
            EPS=eps,
            WEIGHT_OFFSET=weight_offset,
            MAX_ELEMENTS=self.reduction.lamport_capacity,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            WAIT_STORES=self._arch.wait_stores,
            num_warps=8,
        )
        if compile_only:
            kernel.warmup(*args, grid=(1,), **options)
        else:
            kernel[(owned.shape[0],)](*args, **options)

    def can_all_gather_rmsnorm_mxfp4_quant(
        self,
        local: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        """Check the TP4/TP8 gather-and-quantize contract."""
        if (
            not current_platform().is_cdna4
            or self.world_size not in (4, 8)
            or local.ndim != 2
            or local.dtype != torch.bfloat16
            or local.device != self.all_reduce.device
            or self.all_reduce.dtype != torch.bfloat16
            or not local.is_contiguous()
            or weight.shape != (local.shape[1] * self.all_reduce.world_size,)
            or weight.dtype != local.dtype
            or weight.device != local.device
            or not weight.is_contiguous()
        ):
            return False
        # The Lamport variant is limited only by mailbox capacity; the pull
        # variant stages rows in producer storage and needs one ready flag per
        # row.
        if self._lamport_gathers_rmsnorm_mxfp4(local):
            return True
        return (
            self.all_reduce.producer.data is not None
            and self.gather.ready_flags is not None
            and local.shape[0] <= self.gather.ready_flags.shape[0]
        ) and all_gather_columns_can_run(
            world_size=self.all_reduce.world_size,
            num_tokens=local.shape[0],
            local_hidden_size=local.shape[1],
            dtype=local.dtype,
            max_bytes=self.all_reduce.producer_direct_max_numel * local.element_size(),
        )

    def _lamport_gathers_rmsnorm_mxfp4(self, local: torch.Tensor) -> bool:
        """Whether the gather-and-quantize takes the Lamport mailbox variant."""
        rows, local_width = local.shape
        total_width = local_width * self.world_size
        return (
            self.reduction.lamport_region is not None
            and self.reduction.lamport_epochs is not None
            and local_width % 512 == 0
            and triton.next_power_of_2(total_width) == total_width
            and total_width % 1024 == 0
            and rows * local_width <= self.reduction.lamport_capacity
        )

    def can_all_gather_rmsnorm(self, local: torch.Tensor, weight: torch.Tensor) -> bool:
        """Check the TP4/TP8 gather-and-normalize contract (BF16 output)."""
        return (
            current_platform().is_cdna4
            and self.world_size in (4, 8)
            and local.ndim == 2
            and local.dtype == torch.bfloat16
            and local.device == self.all_reduce.device
            and local.is_contiguous()
            and weight.shape == (local.shape[1] * self.world_size,)
            and weight.dtype == local.dtype
            and weight.device == local.device
            and weight.is_contiguous()
            and self._lamport_gathers_rmsnorm_mxfp4(local)
            # The BF16 output matches the separate norm within one ulp, not
            # bit for bit, so it stays inside the one-shot window it is
            # tested in; the rest of the slot serves only the bit-exact
            # quantizing gather.
            and local.shape[0] * local.shape[1] <= self.reduction.lamport_max_numel
            # Four waves push one word of the shard each and poll whole
            # 16-column runs of the row.
            and local.shape[1] // 2 >= 256
            and local.shape[1] * self.world_size % (16 * 256) == 0
        )

    def all_gather_rmsnorm(
        self,
        local: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> torch.Tensor:
        """Gather feature shards and return their RMSNorm as BF16 rows.

        ``affine_rmsnorm`` of the gathered rows within one BF16 ulp (a rare
        element rounds the other way), and a negative zero arrives as zero.

        Args:
            local: Contiguous BF16 ``[rows, width / world]`` shard.
            weight: BF16 ``[width]`` norm weight.
            eps: Epsilon added to the variance.
            weight_offset: Center added to ``weight``.

        Returns:
            A new BF16 ``[rows, width]`` tensor.
        """
        if not self.can_all_gather_rmsnorm(local, weight):
            raise RuntimeError("unsupported Iris gather-and-RMSNorm fusion")
        if local.data_ptr() % 4:
            # Rank-local fallback could split ranks across protocols.
            raise ValueError(
                "iris_fused_lamport_allgather_rmsnorm reads BF16 pairs as 32-bit "
                f"words; local starts at byte {local.data_ptr() % 4} of a word"
            )
        rows, local_width = local.shape
        total_width = local_width * self.world_size
        output = local.new_empty((rows, total_width))
        iris_fused_lamport_allgather_rmsnorm[(rows,)](
            local,
            weight,
            output,
            self.reduction.lamport_region,
            self.reduction.lamport_epochs,
            self.reduction.lamport_peer_addresses[: self.world_size],
            rank=self.all_reduce.rank_in_group,
            local_width=local_width,
            total_width=total_width,
            eps=eps,
            weight_offset=weight_offset,
            max_elements=self.reduction.lamport_capacity,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            WAIT_STORES=self._arch.wait_stores,
            num_warps=4,
        )
        return output

    def can_all_gather_rmsnorm_mxfp4_quant_topk(
        self,
        local: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
    ) -> bool:
        """Check the Lamport gather-and-quantize that also routes its rows.

        The rows' FP32 logits must be contiguous ``[rows, bias.shape[0]]``.
        """
        experts = bias.shape[0] if bias.ndim == 1 else -1
        return (
            self.can_all_gather_rmsnorm_mxfp4_quant(local, weight)
            and self._lamport_gathers_rmsnorm_mxfp4(local)
            # The gfx950 top-k body takes power-of-two expert and top-k counts.
            and triton.next_power_of_2(experts) == experts <= 1024
            and triton.next_power_of_2(topk) == topk <= min(16, experts)
            and bias.dtype == torch.float32
            and bias.is_contiguous()
            and bias.device == local.device
        )

    def all_gather_rmsnorm_mxfp4_quant_topk(
        self,
        local: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        logits: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
        routed_scaling_factor: float,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Gather and quantize the expert inputs, and route the rows, in one launch.

        Returns the MXFP4 rows and scales of :meth:`all_gather_rmsnorm_mxfp4_quant`
        and the FP32 weights and int32 ids of the gfx950 biased-sigmoid top-k
        (normalized, then scaled by ``routed_scaling_factor``).
        """
        if not self.can_all_gather_rmsnorm_mxfp4_quant_topk(
            local, weight, bias, topk
        ) or (
            logits.shape != (local.shape[0], bias.shape[0])
            or logits.dtype != torch.float32
            or not logits.is_contiguous()
            or logits.device != local.device
        ):
            raise RuntimeError("unsupported Iris gather, MXFP4 and top-k fusion")
        if local.data_ptr() % 4:
            # Rank-local fallback could split ranks across protocols.
            raise ValueError(
                "iris_fused_lamport_allgather_rmsnorm_mxfp4_topk reads BF16 pairs "
                f"as 32-bit words; local starts at byte {local.data_ptr() % 4} of a word"
            )
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
            empty_swizzled_cdna4_mxfp4_scale,
        )

        rows, local_width = local.shape
        total_width = local_width * self.world_size
        packed = torch.empty(
            (rows, total_width // 2), dtype=torch.uint8, device=local.device
        )
        scales = empty_swizzled_cdna4_mxfp4_scale(
            rows, total_width // 32, device=local.device
        )
        topk_ids = torch.empty((rows, topk), dtype=torch.int32, device=local.device)
        topk_weights = torch.empty(
            (rows, topk), dtype=torch.float32, device=local.device
        )
        iris_fused_lamport_allgather_rmsnorm_mxfp4_topk[(2 * rows,)](
            local,
            weight,
            packed,
            scales,
            self.reduction.lamport_region,
            self.reduction.lamport_epochs,
            self.reduction.lamport_peer_addresses[: self.world_size],
            scales.stride(0),
            scales.stride(1),
            logits,
            bias,
            topk_ids,
            topk_weights,
            rows,
            rank=self.all_reduce.rank_in_group,
            local_width=local_width,
            total_width=total_width,
            eps=eps,
            weight_offset=weight_offset,
            max_elements=self.reduction.lamport_capacity,
            PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
            WAIT_STORES=self._arch.wait_stores,
            EXPERTS=logits.shape[1],
            TOPK=topk,
            ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
            num_warps=1,
        )
        return (packed, scales), topk_weights, topk_ids

    def can_route_and_quantize(
        self,
        hidden_states: torch.Tensor,
        projection: torch.Tensor,
        router_input: torch.Tensor,
        router_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        bias: torch.Tensor,
        topk: int,
    ) -> bool:
        """Check :meth:`route_and_quantize`: the pre-expert GEMM and the router as parts."""
        if hidden_states.ndim != 2 or projection.ndim != 2 or router_weight.ndim != 2:
            return False
        rows, hidden = hidden_states.shape
        # The gather's checks look at the shard's shape, dtype and device only.
        local = projection.new_empty((rows, projection.shape[0]))
        return (
            current_platform().is_cdna4
            and pre_expert.supports_parts(
                rows, projection.shape[0], hidden, router_weight.shape[0]
            )
            and hidden_states.dtype == projection.dtype == torch.bfloat16
            and router_input.dtype == router_weight.dtype == torch.float32
            and projection.shape[1] == router_weight.shape[1] == hidden
            and router_input.shape == hidden_states.shape
            and router_weight.shape[0] == bias.shape[0]
            and all(
                t.is_contiguous()
                for t in (hidden_states, projection, router_input, router_weight)
            )
            and hidden_states.device
            == projection.device
            == router_input.device
            == router_weight.device
            and self.can_all_gather_rmsnorm_mxfp4_quant_topk(
                local, norm_weight, bias, topk
            )
        )

    def route_and_quantize(
        self,
        hidden_states: torch.Tensor,
        projection: torch.Tensor,
        router_input: torch.Tensor,
        router_weight: torch.Tensor,
        multiplier: float,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        bias: torch.Tensor,
        topk: int,
        routed_scaling_factor: float,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Project, gather and quantize the expert inputs and route the rows in two launches.

        ``hidden_states @ projection.T`` is this rank's shard of the expert
        inputs, ``router_input @ router_weight.T * multiplier`` the FP32 logits.
        Returns the MXFP4 rows and scales, the logits, and the top-k weights and
        ids, as the router, the GEMM and
        :meth:`all_gather_rmsnorm_mxfp4_quant_topk` do, with their bits.

        ``hidden_states`` and ``projection`` must also start on 16-byte
        boundaries, as whole-row slices do: the GEMM launcher rejects other
        views, which :meth:`can_route_and_quantize` does not check.
        """
        if not self.can_route_and_quantize(
            hidden_states,
            projection,
            router_input,
            router_weight,
            norm_weight,
            bias,
            topk,
        ):
            raise RuntimeError("unsupported Iris router, pre-expert GEMM and gather")
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
            empty_swizzled_cdna4_mxfp4_scale,
        )

        rows, hidden = hidden_states.shape
        local_width = projection.shape[0]
        total_width = local_width * self.world_size
        device = hidden_states.device
        packed = torch.empty((rows, total_width // 2), dtype=torch.uint8, device=device)
        scales = empty_swizzled_cdna4_mxfp4_scale(
            rows, total_width // 32, device=device
        )
        logits = torch.empty(
            (rows, router_weight.shape[0]), dtype=torch.float32, device=device
        )
        topk_weights = torch.empty((rows, topk), dtype=torch.float32, device=device)
        topk_ids = torch.empty((rows, topk), dtype=torch.int32, device=device)
        gemm_parts, router_parts = pre_expert.launch_parts(
            hidden_states, projection, router_input, router_weight
        )
        pre_expert.launch_gather_parts(
            gemm_parts,
            router_parts,
            norm_weight,
            (packed, scales, logits, topk_weights, topk_ids),
            bias,
            (
                self.reduction.lamport_region,
                self.reduction.lamport_epochs,
                self.reduction.lamport_peer_addresses[: self.world_size],
            ),
            hidden=hidden,
            local_width=local_width,
            rank=self.all_reduce.rank_in_group,
            eps=eps,
            weight_offset=weight_offset,
            multiplier=multiplier,
            routed_scaling_factor=routed_scaling_factor,
            max_elements=self.reduction.lamport_capacity,
            signal_store=self._arch.peer_signal_store,
            wait_stores=self._arch.wait_stores,
        )
        return (packed, scales), logits, topk_weights, topk_ids

    def warmup_route_and_quantize(
        self,
        projection: torch.Tensor,
        router_weight: torch.Tensor,
        multiplier: float,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        bias: torch.Tensor,
        topk: int,
        routed_scaling_factor: float,
    ) -> None:
        """Compile :meth:`route_and_quantize` for every row count it serves.

        Decode capture may not reach every row bucket. Every rank must call it:
        the launches exchange rows.
        """
        for rows in pre_expert.ROW_BUCKETS:
            hidden_states = projection.new_zeros((rows, projection.shape[1]))
            router_input = router_weight.new_zeros((rows, projection.shape[1]))
            if self.can_route_and_quantize(
                hidden_states,
                projection,
                router_input,
                router_weight,
                norm_weight,
                bias,
                topk,
            ):
                self.route_and_quantize(
                    hidden_states,
                    projection,
                    router_input,
                    router_weight,
                    multiplier,
                    norm_weight,
                    eps,
                    weight_offset,
                    bias,
                    topk,
                    routed_scaling_factor,
                )

    def all_gather_rmsnorm_mxfp4_quant(
        self,
        local: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather feature shards and return normalized MXFP4 rows."""
        if not self.can_all_gather_rmsnorm_mxfp4_quant(local, weight):
            raise RuntimeError("unsupported Iris gather-and-MXFP4 fusion")
        rows, local_width = local.shape
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
            empty_swizzled_cdna4_mxfp4_scale,
        )

        total_width = local_width * self.world_size
        packed = torch.empty(
            (rows, total_width // 2), dtype=torch.uint8, device=local.device
        )
        scales = empty_swizzled_cdna4_mxfp4_scale(
            rows, total_width // 32, device=local.device
        )
        if self._lamport_gathers_rmsnorm_mxfp4(local):
            if local.data_ptr() % 4:
                # Rank-local fallback could split ranks across protocols.
                raise ValueError(
                    "iris_fused_lamport_allgather_rmsnorm_mxfp4 reads BF16 pairs as "
                    f"32-bit words; local starts at byte {local.data_ptr() % 4} of a word"
                )
            # Sentinel mailboxes replace both peer rendezvous of the pull path.
            iris_fused_lamport_allgather_rmsnorm_mxfp4[(rows,)](
                local,
                weight,
                packed,
                scales,
                self.reduction.lamport_region,
                self.reduction.lamport_epochs,
                self.reduction.lamport_peer_addresses[: self.world_size],
                rank=self.all_reduce.rank_in_group,
                local_width=local_width,
                total_width=total_width,
                eps=eps,
                weight_offset=weight_offset,
                scale_stride_linear=scales.stride(0),
                scale_stride_mblock=scales.stride(1),
                max_elements=self.reduction.lamport_capacity,
                PEER_SIGNAL_STORE_CACHE=self._arch.peer_signal_store,
                WAIT_STORES=self._arch.wait_stores,
                num_warps=1,
            )
            return packed, scales
        assert self.all_reduce.producer.data is not None
        assert self.gather.ready_flags is not None
        iris_fused_pull_allgather_rmsnorm_mxfp4[(rows,)](
            local,
            self.all_reduce.producer.data,
            weight,
            packed,
            scales,
            self.gather.ready_flags,
            self.all_reduce.peers.addresses[: self.world_size],
            rank=self.all_reduce.rank_in_group,
            local_width=local_width,
            total_width=total_width,
            eps=eps,
            weight_offset=weight_offset,
            scale_stride_linear=scales.stride(0),
            scale_stride_mblock=scales.stride(1),
            block_k=triton.next_power_of_2(total_width),
            input_published=(
                rows == 1
                and local.data_ptr()
                == self.all_reduce.producer.data.data_ptr()
                + self.all_reduce.rank_in_group * local_width * local.element_size()
            ),
            num_warps=8,
        )
        return packed, scales


def prepare_muse_communication(
    *,
    group: dist.ProcessGroup,
    rank_in_group: int,
    staged_max_numel: int,
    producer_direct_max_numel: int,
    enable_lamport: bool,
    owned_route_max_rows: int,
    intermediate_gather_max_rows: int,
    int8_payloads: bool,
    all_reduce: IrisAllReduce | None,
    device: torch.device,
) -> MuseIrisState:
    """Prepare one group's generic operations and Muse fusions before capture.

    Capacities count elements. An existing generic all-reduce can be reused only
    if its fixed capacities cover the request. The first preparation sizes the
    shared heap; Iris's allocator enforces later allocations.
    """
    if all_reduce is not None:
        if (
            all_reduce.staged_max_numel < staged_max_numel
            or all_reduce.producer_direct_max_numel < producer_direct_max_numel
        ):
            raise RuntimeError("Iris all-reduce was prepared below Muse's capacities")
        if (
            all_reduce.group is not group
            or all_reduce.device != device
            or all_reduce.dtype != torch.bfloat16
        ):
            raise ValueError("Muse requires the prepared group's BF16 all-reduce")
        capacity = all_reduce.producer_direct_max_numel
    else:
        capacity = producer_direct_max_numel
    # The owned-row and pull kernels index the producer buffer, its pull
    # scratch (one rank's share of it) and the gather output (its size)
    # through AMD buffer instructions: int32 element offsets that become
    # 32-bit byte offsets from each buffer's base. Buffers below 2**31 bytes
    # keep both in range.
    if capacity * torch.bfloat16.itemsize > 2**31 - 1:
        raise ValueError(
            f"Muse producer capacity of {capacity} BF16 elements exceeds the "
            f"{2**31 - 1} bytes 32-bit buffer offsets address"
        )
    # Route reduce-scatter uses the same 32-bit byte offsets into a
    # separate BF16 buffer, with all routes for one token in each row.
    route_elements = owned_route_max_rows * _MUSE_TOPK * _MUSE_ROUTE_WIDTH
    if route_elements * torch.bfloat16.itemsize > 2**31 - 1:
        raise ValueError(
            f"Muse route capacity of {owned_route_max_rows} rows exceeds the "
            f"{2**31 - 1} bytes 32-bit buffer offsets address"
        )
    size = MuseIrisState.heap_bytes(
        capacity,
        world_size=group.size(),
        enable_lamport=enable_lamport,
        owned_route_max_rows=owned_route_max_rows,
        intermediate_gather_max_rows=intermediate_gather_max_rows,
        int8_payloads=int8_payloads,
    )
    if all_reduce is None:
        capacities = (staged_max_numel, capacity, group.size(), torch.bfloat16)
        size += IrisAllReduce.heap_bytes(*capacities)
        ctx = get_or_create_context(
            heap_size=max(MIN_HEAP_BYTES, size + HEAP_HEADROOM_BYTES)
            + IrisAllReduce.lamport_heap_bytes(*capacities)
        )
        peers = IrisGroup(ctx, group, rank_in_group, device)
        all_reduce = IrisAllReduce(peers, staged_max_numel, capacity, torch.bfloat16)
    state = MuseIrisState(
        all_reduce,
        enable_lamport=enable_lamport,
        owned_route_max_rows=owned_route_max_rows,
        intermediate_gather_max_rows=intermediate_gather_max_rows,
        int8_payloads=int8_payloads,
    )
    all_reduce.peers.finish_prepare()
    return state
