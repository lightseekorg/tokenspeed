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

"""Kimi-K3's prepared Iris fusions, shared by sequential decoder layers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.warmup import kernel_launcher

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce


# Decode rows served by the fused replicated paths: the Lamport two-shot
# reduce and the gathered MoE tail. Above it, rows shard. 192 covers 48
# requests' 4-token verify; the model's gather-tail and SiTU warp-decode
# bounds and the comm's sharded-prefix floor follow it.
K3_FUSED_DECODE_MAX_ROWS = 192
# Decode rows with a gathered column-parallel MoE up-projection; GEMV senders to 4 rows.
_K3_GATHER_MAX_ROWS = K3_FUSED_DECODE_MAX_ROWS
_K3_GATHER_GEMV_MAX_ROWS = 4
_K3_GATHER_LATENT = 3584
_K3_GATHER_LOCAL_WIDTH = 896
_K3_GATHER_NUM_WARPS = 8
_K3_GATHER_WAVES_PER_OUTPUT = 2
_K3_GATHER_BLOCK_K = 512
_K3_GATHER_MFMA_CHUNK = 64
# MFMA gathers that also mix the next attention input: the AttnRes fast path's rows.
_K3_GATHER_MIX_MAX_ROWS = 32
# Block snapshots a bank finisher scores per cross-wave reduction.
_K3_GATHER_BANK_CHUNK = 4
# An MFMA sender reuses its LDS weight block over a run of row tiles; the
# block copy costs about half a tile, paid again by every wave of senders.
_K3_GATHER_MAX_RUN = 3
_K3_GATHER_COPY_TILES = 0.5
# The decode MoE input projection: [router; routed; shared gate; shared up].
_K3_HIDDEN = 7168
_K3_ROUTER = 896
_K3_LATENT = 3584
_K3_SHARED = 768
_K3_PACKED_INPUT_ROWS = _K3_ROUTER + _K3_LATENT + 2 * _K3_SHARED
_K3_LATENT_GEMM_NUM_WARPS = 2
# From these rows through the latent gather's, the projection's row tiles
# stream a rank's columns over a ring, and a column tile's row tiles share an
# XCD: 64 rows on four waves four deep, then 128 rows on eight waves (four
# along M) three deep, which reads the weight tile half as often.
_K3_LATENT_GEMM_RING_MIN_ROWS = 17
_K3_LATENT_GEMM_TALL_MIN_ROWS = 65
# One-shot Lamport window (it also sums MoE top-k slots) and latent gather row limits.
_K3_LAMPORT_MAX_ROWS = 7
# The latent gather's input stays replicated under a row-sharded tail, so it
# also serves 48 requests' 6-token verify.
_K3_LATENT_GATHER_MAX_ROWS = 288
# The latent gather routes up to this many rows; wider batches take the separate
# routing launch.
_K3_LATENT_ROUTED_MAX_ROWS = 16
# The FP8 scale rendezvous spans its slots with gl.arange, so a power of two.
_K3_LATENT_SYNC_ROWS = 1 << (_K3_LATENT_GATHER_MAX_ROWS - 1).bit_length()
# From 8 rows the Lamport two-shot all-reduce wins; 1024-element tiles need even rows.
_K3_TWO_SHOT_MIN_ROWS = 8
_K3_TWO_SHOT_MAX_ROWS = K3_FUSED_DECODE_MAX_ROWS
_K3_TWO_SHOT_ALIGN = 8 * 128


def _k3_lamport_numel(producer_direct_max_numel: int) -> int:
    """Elements of K3's Lamport mailbox: the routed/shared all-reduce's
    window, and the decode MoE input gather's 1024 elements a row through
    its rows where the producer buffer holds them."""
    rows = min(producer_direct_max_numel // (3584 + 7168), _K3_LAMPORT_MAX_ROWS)
    if not rows:
        return 0
    gather = max(
        _K3_LATENT_GATHER_MAX_ROWS * 1024,
        -(-_K3_GATHER_MAX_ROWS // 16) * 16 * _K3_GATHER_LOCAL_WIDTH,
    )
    return max(
        rows * (3584 + 7168),
        min(gather, producer_direct_max_numel // 512 * 512),
    )


def _k3_two_shot_min_numel() -> int:
    """Smallest payload the K3 Lamport two-shot serves past its row minimum:
    ProducerLamportTwoShotTP8's threshold on gfx1250 (whose TP8 spans two trays),
    0 (no extra floor) elsewhere."""
    if not current_platform().is_cdna5:
        return 0
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerLamportTwoShotTP8,
    )

    return ProducerLamportTwoShotTP8.min_numel(8, torch.bfloat16)


def _k3_two_shot_numel(producer_direct_max_numel: int) -> int:
    """Elements of the MoE all-reduce's Lamport two-shot capacity, or 0."""
    if current_platform().is_cdna5 and not _k3_two_shot_min_numel():
        return 0
    numel = min(
        _K3_TWO_SHOT_MAX_ROWS * (3584 + 7168),
        producer_direct_max_numel // _K3_TWO_SHOT_ALIGN * _K3_TWO_SHOT_ALIGN,
    )
    return numel if numel >= _K3_TWO_SHOT_MIN_ROWS * (3584 + 7168) else 0


def _k3_two_shot_heap_bytes(producer_direct_max_numel: int) -> int:
    from tokenspeed_kernel.ops.communication._iris import allocation_bytes

    numel = _k3_two_shot_numel(producer_direct_max_numel)
    return allocation_bytes((3, 2, 8, numel // 8), torch.bfloat16) if numel else 0


def _k3_gather_run(row_tiles: int, column_tiles: int) -> int:
    """Row tiles per MFMA sender of the MoE gather: the fewest that minimize
    the sender waves times their length, at one sender per CU."""
    units = current_platform().sm_count

    def cost(run: int) -> float:
        waves = -(-(-(-row_tiles // run) * column_tiles) // units)
        return waves * (_K3_GATHER_COPY_TILES + run)

    return min(range(1, _K3_GATHER_MAX_RUN + 1), key=cost)


# The GEMV gather's row blocks: each power of two up to its row limit.
_K3_GATHER_GEMV_BLOCKS = tuple(
    1 << bit for bit in range((_K3_GATHER_GEMV_MAX_ROWS - 1).bit_length() + 1)
)


def _k3_gather_warmup_variants(args) -> tuple[dict, ...]:
    """Every run length a row count of this MFMA gather's form picks; a
    launch fusing the attention mix holds at most _K3_GATHER_MIX_MAX_ROWS."""
    max_rows = _K3_GATHER_MIX_MAX_ROWS if args["HAS_MIX"] else _K3_GATHER_MAX_ROWS
    column_tiles = args["LOCAL_WIDTH"] // 16
    runs = {
        _k3_gather_run(row_tiles, column_tiles)
        for row_tiles in range(1, -(-max_rows // 16) + 1)
    }
    return ({"RUN": tuple(sorted(runs))},)


def _k3_attnres_bank_rows(
    world_size: int, enable_lamport: bool, producer_direct_max_numel: int
) -> int:
    """Rows the AttnRes bank two-shot serves for this group: its decode window."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
        ATTNRES_BANK_MAX_ROWS,
        ATTNRES_WORLD_SIZE,
    )

    return (
        min(ATTNRES_BANK_MAX_ROWS, producer_direct_max_numel // (3584 + 7168))
        if enable_lamport and world_size == ATTNRES_WORLD_SIZE
        else 0
    )


def _k3_attnres_lamport_rows(world_size: int, enable_lamport: bool) -> int:
    """Rows the fused AttnRes Lamport two-shot serves for this group."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
        ATTNRES_LAMPORT_MAX_ROWS,
        ATTNRES_WORLD_SIZE,
    )

    return (
        ATTNRES_LAMPORT_MAX_ROWS
        if enable_lamport and world_size == ATTNRES_WORLD_SIZE
        else 0
    )


@dataclass(frozen=True)
class K3AttentionMix:
    """A layer's AttnRes attention-input mix as ``attnres_combine`` takes it.

    ``weight`` holds the mix's per-column score weights, ``norm_weight`` the
    following RMSNorm's, and ``scratch_*`` the ``(m, s, acc)`` block partial
    by row.
    """

    weight: torch.Tensor
    norm_weight: torch.Tensor
    eps: float
    scratch_m: torch.Tensor
    scratch_s: torch.Tensor
    scratch_acc: torch.Tensor

    def supports(self, rows: int, width: int, device: torch.device) -> bool:
        """Whether a fused mix reads these operands for ``rows`` rows of ``width``."""
        return (
            self.eps > 0.0
            and all(
                t.shape == (width,)
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.device == device
                for t in (self.weight, self.norm_weight)
            )
            and all(
                t.shape == shape
                and t.dtype == torch.float32
                and t.is_contiguous()
                and t.device == device
                for t, shape in (
                    (self.scratch_m, (rows,)),
                    (self.scratch_s, (rows,)),
                    (self.scratch_acc, (rows, width)),
                )
            )
        )

    @classmethod
    def unused(cls, like: torch.Tensor) -> "K3AttentionMix":
        """Placeholder operands of a launch without a mix."""
        return cls(like, like, 0.0, like, like, like)


@dataclass(frozen=True)
class K3AttentionBank:
    """A layer's AttnRes attention-input mix over its block snapshots, as
    ``attn_res_fwd`` with an output norm takes it.

    Attributes:
        block_residual: Block-major ``[blocks, rows, hidden]`` snapshots; the
            first ``num_valid_blocks`` are candidates besides the residual.
        res_weight: ``[hidden]`` per-column AttnRes score weight.
        rms_weight: ``[hidden]`` weight of the score's RMS normalization.
        out_norm_weight: ``[hidden]`` weight of the output RMS normalization.
        score_eps: Epsilon of the score RMS normalization.
        out_eps: Epsilon of the output RMS normalization.
        num_valid_blocks: Number of leading snapshots that are valid.
        snapshot: Snapshot that also receives the residual rows, or -1.
    """

    block_residual: torch.Tensor
    res_weight: torch.Tensor
    rms_weight: torch.Tensor
    out_norm_weight: torch.Tensor
    score_eps: float
    out_eps: float
    num_valid_blocks: int
    snapshot: int

    def supports(self, rows: int, width: int, device: torch.device) -> bool:
        """Whether a fused mix reads these operands for ``rows`` rows of ``width``."""
        blocks = self.block_residual
        return (
            self.score_eps > 0.0
            and self.out_eps > 0.0
            and all(
                t.shape == (width,)
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.device == device
                for t in (self.res_weight, self.rms_weight, self.out_norm_weight)
            )
            and blocks.ndim == 3
            and blocks.shape[1:] == (rows, width)
            and blocks.dtype == torch.bfloat16
            and blocks.stride(2) == 1
            and blocks.stride(1) % 8 == 0
            and blocks.device == device
            and 0 <= self.num_valid_blocks <= blocks.shape[0]
            and (
                self.snapshot == -1
                or self.num_valid_blocks <= self.snapshot < blocks.shape[0]
            )
        )


@dataclass(frozen=True)
class K3MoeRouting:
    """A layer's sorted MoE routing as ``kimi3_sigmoid_bias_topk_sorted`` takes it.

    ``correction_bias`` is the FP32 ``[896]`` selection bias and ``scratch``
    a ``kimi3_sorted_routing_scratch`` buffer, which launches of that kernel
    and ``latent_input_gather_routed`` may share in stream order.
    """

    correction_bias: torch.Tensor
    routed_scaling_factor: float
    normalize_topk_weights: bool
    block_size: int
    scratch: torch.Tensor


def allreduce_residual_attnres_max_tokens(world_size: int) -> int:
    """Return K3's measured fused AttnRes window for this group size."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        k3_kernels_supported,
    )

    return 16 if k3_kernels_supported() and world_size == 8 else 0


class K3IrisState:
    """Retain one group's all-reduce and its optional K3 fusion storage.

    Producers, attention mixing, and the MoE tail use these buffers in stream
    order. A sharded activation is a view of state storage overwritten by
    the next fusion; its local residual shard remains caller-owned.
    """

    def __init__(
        self,
        all_reduce: "IrisAllReduce",
        *,
        attnres_max_numel: int,
        attnres_max_rows: int,
        enable_lamport: bool,
        sharded_max_rows: int,
        pull_exchange_max_bytes: int = 0,
        word_max_rows: int = 0,
        topk_merge_max_rows: int = 0,
        topk_merge_rider_bytes: int = 0,
    ):
        from tokenspeed_kernel.ops.communication._iris.all_reduce import ProducerLamport
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
            IrisAllReduceShardedState,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
            IrisAttnResState,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
            IrisTopkGatherMerge,
        )
        from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
            IrisPullExchange,
        )
        from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax

        self.all_reduce = all_reduce
        # K3.1's KVP decode gathers and records exchange, pulled in place.
        self.pull_exchange = (
            IrisPullExchange(all_reduce.peers, pull_exchange_max_bytes)
            if pull_exchange_max_bytes
            else None
        )
        # The greedy argmax and DSpark walk's packed-key MAX.
        self.word_max = (
            LamportWordMax(all_reduce.peers, word_max_rows) if word_max_rows else None
        )
        # The KVP decode's owned top-k, merged from every rank's local scores.
        self.topk_merge = (
            IrisTopkGatherMerge(
                all_reduce.peers, topk_merge_max_rows, topk_merge_rider_bytes
            )
            if topk_merge_max_rows
            else None
        )
        self.enable_lamport = enable_lamport
        self.attnres = (
            IrisAttnResState(
                all_reduce.peers,
                attnres_max_numel,
                attnres_max_rows,
                all_reduce.dtype,
                lamport_max_rows=_k3_attnres_lamport_rows(
                    all_reduce.world_size, enable_lamport
                ),
                bank_max_rows=_k3_attnres_bank_rows(
                    all_reduce.world_size,
                    enable_lamport,
                    all_reduce.producer_direct_max_numel,
                ),
            )
            if attnres_max_numel
            else None
        )
        # Only the K3 TP8 routed/shared pair uses this measured Lamport window.
        self.lamport_max_rows = (
            min(
                all_reduce.producer_direct_max_numel // (3584 + 7168),
                _K3_LAMPORT_MAX_ROWS,
            )
            if enable_lamport
            and ProducerLamport.supported(all_reduce.world_size, all_reduce.dtype)
            else 0
        )
        self.lamport = (
            ProducerLamport(
                all_reduce.peers,
                max_numel=_k3_lamport_numel(all_reduce.producer_direct_max_numel),
            )
            if self.lamport_max_rows
            else None
        )
        self.sharded = (
            IrisAllReduceShardedState(
                all_reduce.producer_pull, max_rows=sharded_max_rows
            )
            if sharded_max_rows
            else None
        )
        # [stage][scatter, gather][source][shard] mailboxes, one counter per program.
        two_shot = (
            _k3_two_shot_numel(all_reduce.producer_direct_max_numel)
            if self.lamport is not None and all_reduce.world_size == 8
            else 0
        )
        self.two_shot_max_numel = two_shot
        self.two_shot_min_numel = _k3_two_shot_min_numel()
        self.two_shot_region = None
        self.two_shot_epochs = None
        self.two_shot_peer_addresses = None
        if two_shot:
            peers = all_reduce.peers
            self.two_shot_region = peers.ctx.empty(
                (3, 2, 8, two_shot // 8), dtype=torch.bfloat16
            )
            self.two_shot_region.view(torch.int32).fill_(-2147483648)
            self.two_shot_epochs = torch.zeros(
                two_shot // _K3_TWO_SHOT_ALIGN, dtype=torch.int32, device=peers.device
            )
            offset = self.two_shot_region.data_ptr() - peers.addresses[peers.rank]
            self.two_shot_peer_addresses = tuple(
                base + offset for base in peers.addresses[:8]
            )
        # FP8 scale rendezvous: -1 row maxima, zero counter; every launch restores this.
        self._latent_fp8_sync = (
            torch.cat(
                (
                    torch.full(
                        (_K3_LATENT_SYNC_ROWS,),
                        -1,
                        dtype=torch.int32,
                        device=all_reduce.device,
                    ),
                    torch.zeros(1, dtype=torch.int32, device=all_reduce.device),
                )
            )
            if self.lamport is not None
            else None
        )
        # Routed gather's SiTU arrival and down-projection departure counters.
        self._latent_down_sync = (
            torch.zeros(16, dtype=torch.int32, device=all_reduce.device)
            if self.lamport is not None
            else None
        )
        # CDNA5's decode MoE tail reduces through the generic all-reduce's mailbox.
        self.fused_tail = None
        if (
            current_platform().is_cdna5
            and all_reduce.world_size == 8
            and all_reduce.producer is not None
            and all_reduce.lamport is not None
        ):
            from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_fused import (
                K3FusedTail,
            )

            self.fused_tail = K3FusedTail(
                all_reduce.lamport, all_reduce.device, k=_K3_LATENT, n=_K3_HIDDEN
            )

    def _lamport_moe_shapes(self, shapes: tuple[tuple[int, ...], ...]) -> bool:
        return (
            self.lamport is not None
            and len(shapes) == 2
            and len(shapes[0]) == len(shapes[1]) == 2
            and 0 < shapes[0][0] == shapes[1][0] <= self.lamport_max_rows
            and (shapes[0][1], shapes[1][1]) in ((3584, 7168), (7168, 3584))
        )

    def _two_shot_moe_shapes(self, shapes: tuple[tuple[int, ...], ...]) -> bool:
        if (
            self.two_shot_region is None
            or len(shapes) != 2
            or len(shapes[0]) != 2
            or len(shapes[1]) != 2
            or shapes[0][0] != shapes[1][0]
            or (shapes[0][1], shapes[1][1]) not in ((3584, 7168), (7168, 3584))
        ):
            return False
        rows = shapes[0][0]
        numel = rows * (3584 + 7168)
        return (
            _K3_TWO_SHOT_MIN_ROWS <= rows
            and self.two_shot_min_numel <= numel <= self.two_shot_max_numel
            and numel % _K3_TWO_SHOT_ALIGN == 0
        )

    def _run_two_shot(
        self, numel: int, source: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Lamport two-shot all-reduce of the producer's first ``numel``
        elements, or of the local contiguous ``source``."""
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
            iris_lamport_twoshot_bf16_allreduce,
        )

        output = torch.empty(
            numel, dtype=self.all_reduce.dtype, device=self.all_reduce.device
        )
        iris_lamport_twoshot_bf16_allreduce[(numel // _K3_TWO_SHOT_ALIGN,)](
            self.all_reduce.producer.data if source is None else source,
            self.two_shot_region,
            output,
            self.two_shot_epochs,
            self.two_shot_peer_addresses,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=8,
            total_elements=numel,
            MAX_SHARD_ELEMENTS=self.two_shot_max_numel // 8,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )
        return output

    def reduce_attention(self, partial: torch.Tensor) -> torch.Tensor | None:
        """Lamport all-reduce of a contiguous ``[rows, 7168]`` attention
        partial into new storage, read where it lies (one-shot below 8 rows,
        two-shot from 8), or None to use the ordinary one."""
        if partial.ndim != 2 or not partial.is_contiguous():
            return None
        return self._reduce_attention_lamport(partial)

    def can_reduce_moe_topk_partials(self, shapes: tuple[tuple[int, ...], ...]) -> bool:
        """Whether ``reduce_moe`` takes routed top-k partials for these outputs."""
        return (
            self._lamport_moe_shapes(shapes) or self._two_shot_moe_shapes(shapes)
        ) and shapes[0][1] == 3584

    def can_weighted_two_shot(self, tensors):
        shapes = tuple(tuple(t.shape) for t in tensors)
        if len(shapes) != 2 or len(shapes[0]) != 2:
            return False
        m = shapes[0][0]
        return (
            current_platform().is_cdna5
            and self.all_reduce.world_size == 8
            and self.all_reduce.dtype == torch.bfloat16
            and 30 <= m <= 126
            and m % 6 == 0
            and shapes == ((m, 3584), (m, 7168))
            and self.all_reduce.owns_outputs(tensors)
            and self._two_shot_moe_shapes(shapes)
            and not self._lamport_moe_shapes(shapes)
        )

    def weighted_two_shot(self, tensors, slots, weights):
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
            iris_k3_weighted_twoshot_u4,
        )

        m = tensors[0].shape[0]
        if not (
            self.can_weighted_two_shot(tensors)
            and slots.shape == (m * 16, 3584)
            and slots.is_contiguous()
            and slots.dtype == torch.bfloat16
            and weights.shape == (m, 16)
            and weights.is_contiguous()
            and weights.dtype == torch.float32
            and weights.device == slots.device == tensors[0].device
        ):
            raise ValueError("Unexpected weighted two-shot inputs")
        total = m * (3584 + 7168)
        out = torch.empty(total, device=slots.device, dtype=slots.dtype)
        iris_k3_weighted_twoshot_u4[(total // _K3_TWO_SHOT_ALIGN,)](
            slots,
            weights,
            self.all_reduce.producer.data,
            self.two_shot_region,
            out,
            self.two_shot_epochs,
            self.two_shot_peer_addresses,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=8,
            total_elements=total,
            MAX_SHARD_ELEMENTS=self.two_shot_max_numel // 8,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )
        return self.all_reduce.producer.views(out, ((m, 3584), (m, 7168)))

    def reduce_moe(
        self,
        tensors: tuple[torch.Tensor, ...],
        *,
        routed_partials: torch.Tensor | None = None,
        shared_owned_columns: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Reduce owned producer outputs using K3's existing shape policy.

        With ``routed_partials``, contiguous BF16 ``[rows * top_k, routed]``
        rows of the MoE's top-k slots, the routed output (``tensors[0]``) is
        their slot-order sum, as the MoE's own top-k reduce would have
        written it; ``tensors[0]`` itself is not read.

        ``shared_owned_columns`` promises that the caller reads only this
        rank's column block of the shared output, as ``moe_gather_tail``
        does. The two-shot then reduce-scatters the shared rows instead of
        all-reducing them and leaves the other columns undefined; every
        element it writes has the full reduction's bits.
        """
        assert self.all_reduce.owns_outputs(tensors)
        shapes = tuple(tuple(tensor.shape) for tensor in tensors)
        if routed_partials is not None:
            rows, width = shapes[0]
            if not (
                self.can_reduce_moe_topk_partials(shapes)
                and routed_partials.dtype == self.all_reduce.dtype
                and routed_partials.is_contiguous()
                and routed_partials.ndim == 2
                and routed_partials.shape[1] == width
                and routed_partials.shape[0] % rows == 0
            ):
                raise ValueError("routed top-k partials need the Lamport MoE shapes")
        if self._lamport_moe_shapes(shapes):
            output = torch.empty(
                sum(t.numel() for t in tensors),
                dtype=self.all_reduce.dtype,
                device=self.all_reduce.device,
            )
            if routed_partials is None:
                self.lamport.run(self.all_reduce.producer.data, output)
            else:
                self._run_lamport_topk(output, routed_partials, rows, width)
            return self.all_reduce.producer.views(output, shapes)
        if self._two_shot_moe_shapes(shapes):
            numel = sum(t.numel() for t in tensors)
            if shared_owned_columns and shapes[0][1] == _K3_LATENT:
                output = self._run_two_shot_shared_rs(numel, shapes, routed_partials)
            elif routed_partials is None:
                output = self._run_two_shot(numel)
            else:
                output = self._run_two_shot_topk(numel, routed_partials, rows, width)
            return self.all_reduce.producer.views(output, shapes)
        return self.all_reduce.all_reduce_symmetric(tensors)

    def _run_two_shot_topk(
        self, numel: int, partials: torch.Tensor, rows: int, width: int
    ) -> torch.Tensor:
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
            iris_k3moe_lamport_twoshot_topk,
        )

        output = torch.empty(
            numel, dtype=self.all_reduce.dtype, device=self.all_reduce.device
        )
        iris_k3moe_lamport_twoshot_topk[(numel // _K3_TWO_SHOT_ALIGN,)](
            partials,
            self.all_reduce.producer.data,
            self.two_shot_region,
            output,
            self.two_shot_epochs,
            self.two_shot_peer_addresses,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=8,
            TOTAL_ELEMENTS=numel,
            ROUTED_ELEMENTS=rows * width,
            ROUTED_WIDTH=width,
            TOPK=partials.shape[0] // rows,
            MAX_SHARD_ELEMENTS=self.two_shot_max_numel // 8,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )
        return output

    def _run_two_shot_shared_rs(
        self,
        numel: int,
        shapes: tuple[tuple[int, ...], ...],
        partials: torch.Tensor | None,
    ) -> torch.Tensor:
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
            iris_k3moe_lamport_twoshot_shared_rs,
        )

        (rows, routed_width), (_, shared_width) = shapes
        output = torch.empty(
            numel, dtype=self.all_reduce.dtype, device=self.all_reduce.device
        )
        producer = self.all_reduce.producer.data
        # One program a 128-element tile of every rank's routed shard or shared block.
        iris_k3moe_lamport_twoshot_shared_rs[(numel // _K3_TWO_SHOT_ALIGN,)](
            producer if partials is None else partials,
            producer,
            self.two_shot_region,
            output,
            self.two_shot_epochs,
            self.two_shot_peer_addresses,
            rows * routed_width,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=8,
            ROUTED_WIDTH=routed_width,
            SHARED_WIDTH=shared_width,
            TOPK=0 if partials is None else partials.shape[0] // rows,
            MAX_SHARD_ELEMENTS=self.two_shot_max_numel // 8,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )
        return output

    def _run_lamport_topk(
        self, output: torch.Tensor, partials: torch.Tensor, rows: int, width: int
    ) -> None:
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
            iris_k3moe_lamport_allreduce_topk,
        )

        lamport = self.lamport
        if (
            rows < 1
            or width % lamport.BLOCK_ELEMENTS
            or output.numel() % lamport.BLOCK_ELEMENTS
            or not rows * width < output.numel() <= lamport.max_numel
        ):
            raise ValueError(
                "routed Lamport output must fit its mailbox in complete tiles"
            )
        iris_k3moe_lamport_allreduce_topk[(output.numel() // lamport.BLOCK_ELEMENTS,)](
            partials,
            self.all_reduce.producer.data,
            lamport.mailbox,
            output,
            lamport.epochs,
            lamport.peer_mailboxes,
            RANK=lamport.peers.rank,
            WORLD_SIZE=lamport.peers.world_size,
            TOTAL_ELEMENTS=output.numel(),
            ROUTED_ELEMENTS=rows * width,
            ROUTED_WIDTH=width,
            TOPK=partials.shape[0] // rows,
            MAX_ELEMENTS=lamport.max_numel,
            NUM_STAGES=lamport.NUM_STAGES,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=lamport.NUM_SUBGROUPS,
        )

    def can_moe_fused_tail(
        self,
        outputs: tuple[torch.Tensor, ...],
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        norm_weight: torch.Tensor | None,
    ) -> bool:
        """Whether ``moe_fused_tail`` serves these routed and shared partials."""
        if (
            self.fused_tail is None
            or len(outputs) != 2
            or norm_weight is None
            or not self.all_reduce.owns_outputs(outputs)
        ):
            return False
        routed, shared = outputs
        rows = routed.shape[0] if routed.ndim == 2 else 0
        return (
            self.fused_tail.can_run(rows)
            and routed.shape == (rows, _K3_LATENT)
            and shared.shape == prefix.shape == (rows, _K3_HIDDEN)
            and projection_weight.shape == (_K3_HIDDEN, _K3_LATENT)
            and projection_weight.is_contiguous()
            and norm_weight.shape == (_K3_LATENT,)
            and norm_weight.is_contiguous()
            and all(
                t.dtype == torch.bfloat16 and t.device == self.all_reduce.device
                for t in (prefix, projection_weight, norm_weight)
            )
            and prefix.stride(-1) == 1
        )

    def moe_fused_tail(
        self,
        outputs: tuple[torch.Tensor, ...],
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        *,
        norm_weight: torch.Tensor,
        eps: float,
        weighted_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return ``prefix + rmsnorm(routed) @ projection_weight.T + shared`` for decode rows.

        ``outputs`` are this rank's routed and shared partials in the producer
        buffer; ``routed`` and ``shared`` are their sums over ranks. Collective:
        every rank makes the same call, in place of ``reduce_moe``.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )

        assert self.can_moe_fused_tail(outputs, prefix, projection_weight, norm_weight)
        if eps <= 0.0:
            raise ValueError("The fused MoE tail needs a positive RMSNorm epsilon")
        return self.fused_tail.run(
            self.all_reduce.producer.data,
            outputs[0].shape[0],
            prefix,
            projection_weight,
            norm_weight,
            eps,
            weighted_slots=weighted_slots,
            peer_signal_store=iris_arch_policy().peer_signal_store,
        )

    def can_moe_gather_tail(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        norm_weight: torch.Tensor | None,
        attention_mix: K3AttentionMix | None = None,
        attention_bank: K3AttentionBank | None = None,
    ) -> bool:
        """Whether ``moe_gather_tail`` serves these reduced decode rows."""
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_gather import (
            K3_GATHER_ROW_STRIDE,
        )

        rows = routed.shape[0] if routed.ndim == 2 else 0
        width = self.all_reduce.world_size * _K3_GATHER_LOCAL_WIDTH
        # CDNA5 projects 16-row tiles at every row count and has no mix yet.
        wmma = current_platform().is_cdna5
        import os

        # gfx1250's WMMA gather tail is opt-in: it stays off unless
        # TOKENSPEED_K3_GATHER_TAIL=1.
        if wmma and os.environ.get("TOKENSPEED_K3_GATHER_TAIL", "0") != "1":
            return False
        return (
            self.lamport is not None
            and self.all_reduce.world_size == 8
            and 1 <= rows <= _K3_GATHER_MAX_ROWS
            and (
                (1 << (rows - 1).bit_length()) * K3_GATHER_ROW_STRIDE
                if rows <= _K3_GATHER_GEMV_MAX_ROWS and not wmma
                else -(-rows // 16) * 16 * _K3_GATHER_LOCAL_WIDTH
            )
            <= self.lamport.max_numel
            and routed.shape == (rows, _K3_GATHER_LATENT)
            and shared.shape == prefix.shape == (rows, width)
            and projection_weight.shape == (width, _K3_GATHER_LATENT)
            and projection_weight.is_contiguous()
            and all(
                t.dtype == torch.bfloat16
                and t.device == self.all_reduce.device
                and t.stride(-1) == 1
                # The kernel keeps 16-byte row vectors on this promise.
                and t.stride(0) % 8 == 0
                for t in (routed, shared, prefix, projection_weight)
            )
            and (
                norm_weight is None
                or (
                    norm_weight.shape == (_K3_GATHER_LATENT,)
                    and norm_weight.dtype == torch.bfloat16
                    and norm_weight.is_contiguous()
                )
            )
            and (
                attention_mix is None
                or (
                    not wmma
                    and _K3_GATHER_GEMV_MAX_ROWS < rows <= _K3_GATHER_MIX_MAX_ROWS
                    and rows * K3_GATHER_ROW_STRIDE <= self.lamport.max_numel
                    and attention_mix.supports(rows, width, self.all_reduce.device)
                )
            )
            and (
                attention_bank is None
                or (
                    attention_mix is None
                    and not wmma
                    and _K3_GATHER_GEMV_MAX_ROWS < rows
                    and rows * K3_GATHER_ROW_STRIDE <= self.lamport.max_numel
                    and attention_bank.supports(rows, width, self.all_reduce.device)
                )
            )
        )

    def moe_gather_tail(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        *,
        norm_weight: torch.Tensor | None,
        eps: float | None,
        attention_mix: K3AttentionMix | None = None,
        attention_bank: K3AttentionBank | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return ``prefix + norm(routed) @ projection_weight.T + shared`` for decode rows.

        ``routed`` and ``shared`` are the reduced latent and shared-expert rows,
        replicated on every rank. Each rank projects its column block of the
        replicated weight and the blocks are gathered through the Lamport
        mailbox, so the call is collective. Rows match RMSNorm followed by
        the fused MFMA add3 epilogue up to FP32 summation order (the norm's
        sum of squares and the projection).

        With ``attention_mix``, also return the rows' mix into the next
        layer's attention input, bit-identical to ``attnres_combine`` on the
        returned rows with its operands. With ``attention_bank`` instead,
        return the rows' mix over its block snapshots, as ``attn_res_fwd``
        with an output norm computes it up to FP32 summation order.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.moetail_gather import (
            K3_GATHER_ROW_STRIDE,
            iris_k3moe_gemv_lamport_gather,
            iris_k3moe_mfma_lamport_gather,
            iris_k3moe_wmma_lamport_gather,
        )

        assert self.can_moe_gather_tail(
            routed,
            shared,
            prefix,
            projection_weight,
            norm_weight,
            attention_mix,
            attention_bank,
        )
        if norm_weight is not None and (eps is None or eps <= 0.0):
            raise ValueError("the fused RMSNorm needs a positive epsilon")
        rows = routed.shape[0]
        world_size = self.all_reduce.world_size
        rank = self.all_reduce.rank_in_group
        local_width = _K3_GATHER_LOCAL_WIDTH
        out = torch.empty(
            (rows, world_size * local_width), dtype=routed.dtype, device=routed.device
        )
        lamport = self.lamport
        args = (
            routed,
            norm_weight if norm_weight is not None else routed,
            projection_weight[rank * local_width : (rank + 1) * local_width],
            prefix,
            shared,
            out,
            lamport.mailbox,
            lamport.epochs,
            lamport.peer_mailboxes,
            rows,
            routed.stride(0),
            prefix.stride(0),
            shared.stride(0),
            float(eps) if norm_weight is not None else 0.0,
        )
        constants = dict(
            RANK=rank,
            WORLD_SIZE=world_size,
            K=_K3_GATHER_LATENT,
            LOCAL_WIDTH=local_width,
            MAX_ELEMENTS=lamport.max_numel,
            HAS_NORM=norm_weight is not None,
            NUM_WARPS=_K3_GATHER_NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=_K3_GATHER_NUM_WARPS,
        )
        if current_platform().is_cdna5:
            # Per 16-row tile: a sender per 16 columns, a reducer per 1024 slot
            # items (can_moe_gather_tail admits no mix or bank on CDNA5).
            row_tiles = -(-rows // 16)
            kernel_launcher(
                iris_k3moe_wmma_lamport_gather,
                (row_tiles * (local_width // 16 + 16 * local_width // 1024),),
            )(*args, CHUNK=_K3_GATHER_MFMA_CHUNK, **constants)
        elif rows <= _K3_GATHER_GEMV_MAX_ROWS:
            outputs = _K3_GATHER_NUM_WARPS // _K3_GATHER_WAVES_PER_OUTPUT
            kernel_launcher(
                iris_k3moe_gemv_lamport_gather, (local_width // outputs + rows,)
            )(
                *args,
                ROW_STRIDE=K3_GATHER_ROW_STRIDE,
                BLOCK_M=1 << (rows - 1).bit_length(),
                BLOCK_K=_K3_GATHER_BLOCK_K,
                WAVES_PER_OUTPUT=_K3_GATHER_WAVES_PER_OUTPUT,
                **constants,
            )
        else:
            # Per run of 16-row tiles a sender per 16 columns, per tile a reducer
            # per 1024 slot items; a mix finishes each row in one program instead.
            row_tiles = -(-rows // 16)
            run = _k3_gather_run(row_tiles, local_width // 16)
            mixed = (
                None
                if attention_mix is None and attention_bank is None
                else torch.empty_like(out)
            )
            mix = K3AttentionMix.unused(out) if attention_mix is None else attention_mix
            bank = attention_bank
            if bank is None:
                bank_args = (out, 0, 0, out, out, out, out, 0.0, 0.0)
            else:
                blocks = bank.block_residual
                bank_args = (
                    blocks,
                    blocks.stride(0),
                    blocks.stride(1),
                    bank.res_weight,
                    bank.rms_weight,
                    bank.out_norm_weight,
                    blocks[max(bank.snapshot, 0)],
                    bank.score_eps,
                    bank.out_eps,
                )
            finishers = (
                row_tiles * (16 * local_width // 1024) if mixed is None else rows
            )
            kernel_launcher(
                iris_k3moe_mfma_lamport_gather,
                (-(-row_tiles // run) * (local_width // 16) + finishers,),
            )(
                *args,
                mix.weight,
                mix.norm_weight,
                mix.scratch_m,
                mix.scratch_s,
                mix.scratch_acc,
                out if mixed is None else mixed,
                mix.eps,
                *bank_args,
                CHUNK=_K3_GATHER_MFMA_CHUNK,
                HAS_MIX=attention_mix is not None,
                RUN=run,
                HAS_BANK=bank is not None,
                BANK_BLOCKS=0 if bank is None else bank.num_valid_blocks,
                BANK_CHUNK=_K3_GATHER_BANK_CHUNK,
                BANK_SNAPSHOT=bank is not None and bank.snapshot >= 0,
                **constants,
            )
            if mixed is not None:
                return out, mixed
        return out

    def can_latent_input_gather(
        self, hidden_states: torch.Tensor, packed_weight: torch.Tensor
    ) -> bool:
        """Whether ``latent_input_gather`` serves these decode rows."""
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.latent_gather import (
            K3_LATENT_GATHER_ROW_WORDS,
        )

        rows = hidden_states.shape[0] if hidden_states.ndim == 2 else 0
        return (
            self.lamport is not None
            and current_platform().is_cdna4
            and self.all_reduce.world_size == 8
            and 2
            <= rows
            <= min(
                _K3_LATENT_GATHER_MAX_ROWS,
                self.lamport.max_numel // (2 * K3_LATENT_GATHER_ROW_WORDS),
            )
            and hidden_states.shape[1] == _K3_HIDDEN
            and packed_weight.shape == (_K3_PACKED_INPUT_ROWS, _K3_HIDDEN)
            and hidden_states.is_contiguous()
            and packed_weight.is_contiguous()
            and hidden_states.dtype == packed_weight.dtype == torch.bfloat16
            and hidden_states.device == packed_weight.device == self.all_reduce.device
        )

    def latent_input_gather(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        *,
        beta: float,
        linear_beta: float | None,
        quantize: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """K3's router, routed-latent and shared inputs with sharded columns.

        Returns what ``launch_gluon_latent_input_small_batch_gfx950`` returns
        for the packed ``[router; routed; shared gate; shared up]`` weight, bit
        for bit except that a negative-zero router logit arrives as zero: each
        rank projects its eighth of the router and routed columns with the same
        split-K GEMM, and the blocks are gathered through the Lamport mailbox,
        so the call is collective. ``quantize`` appends the routed latent's
        ``(fp8, scale)`` as the gfx950 MoE's dynamic per-tensor quantizer
        computes them.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.latent_gather import (
            iris_k3moe_latent_input_gather,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import (
            latent_input_small_batch as small_batch,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
            _DYNAMIC_FP8_E4M3_MAX,
            _DYNAMIC_FP8_MIN_AMAX,
        )

        assert self.can_latent_input_gather(hidden_states, packed_weight)
        if beta <= 0.0 or (linear_beta is not None and linear_beta <= 0.0):
            raise ValueError("SiTU beta values must be positive")
        rows = hidden_states.shape[0]
        world_size = self.all_reduce.world_size
        rank = self.all_reduce.rank_in_group
        device = hidden_states.device
        block = small_batch._BLOCK_N
        latent_tiles = -(-(_K3_LATENT // world_size) // block)
        shared_tiles = 2 * _K3_SHARED // block
        partials, split_k, split_stride = self._latent_input_partials(
            hidden_states, packed_weight, all_router_columns=False
        )
        router_out = torch.empty((rows, _K3_ROUTER), dtype=torch.float32, device=device)
        routed_out = torch.empty(
            (rows, _K3_LATENT), dtype=hidden_states.dtype, device=device
        )
        shared_out = torch.empty(
            (rows, _K3_SHARED), dtype=hidden_states.dtype, device=device
        )
        if quantize:
            routed_fp8 = torch.empty(
                (rows, _K3_LATENT), dtype=torch.float8_e4m3fn, device=device
            )
            routed_scale = torch.empty(1, dtype=torch.float32, device=device)
        else:
            routed_fp8, routed_scale = routed_out, router_out
        lamport = self.lamport
        iris_k3moe_latent_input_gather[
            (rows * (1 + latent_tiles + shared_tiles // 2) + rows,)
        ](
            partials,
            shared_out,
            router_out,
            routed_out,
            routed_fp8,
            self._latent_fp8_sync,
            routed_scale,
            lamport.mailbox,
            lamport.epochs,
            lamport.peer_mailboxes,
            float(beta),
            1.0 if linear_beta is None else float(linear_beta),
            rows,
            split_stride,
            RANK=rank,
            WORLD_SIZE=world_size,
            SPLIT_K=split_k,
            TOTAL_N=_K3_PACKED_INPUT_ROWS,
            ROUTER_N=_K3_ROUTER,
            LATENT_N=_K3_LATENT,
            SHARED_N=_K3_SHARED,
            HAS_LINEAR_BETA=linear_beta is not None,
            MAX_ELEMENTS=lamport.max_numel,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            NUM_WARPS=4,
            QUANTIZE=quantize,
            MIN_AMAX=_DYNAMIC_FP8_MIN_AMAX,
            FP8_MAX=_DYNAMIC_FP8_E4M3_MAX,
            MAX_ROWS=_K3_LATENT_SYNC_ROWS,
            num_warps=4,
        )
        if quantize:
            return router_out, routed_out, shared_out, (routed_fp8, routed_scale)
        return router_out, routed_out, shared_out

    def _latent_input_partials(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        *,
        all_router_columns: bool,
    ) -> tuple[torch.Tensor, int, int]:
        """Project this rank's packed-input columns into FP32 split-K partials.

        The rank's eighth of the routed columns and every shared column, plus
        its eighth of the router columns or, with ``all_router_columns``, all
        of them. Returns ``(partials, split_k, split_stride)``.
        """
        from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import (
            latent_input_small_batch as small_batch,
        )

        rows = hidden_states.shape[0]
        world_size = self.all_reduce.world_size
        rank = self.all_reduce.rank_in_group
        router_local = _K3_ROUTER // world_size
        latent_local = _K3_LATENT // world_size
        # The replicated launch's split, so every column keeps its bits; the
        # row tile does not change them.
        replicated_block_m = (
            small_batch._BLOCK_M
            if rows <= small_batch._BLOCK_M
            else small_batch._LARGE_BLOCK_M
        )
        split_k = small_batch._split_k(
            rows,
            _K3_PACKED_INPUT_ROWS,
            _K3_HIDDEN,
            replicated_block_m,
        )
        ring = _K3_LATENT_GEMM_RING_MIN_ROWS <= rows <= _K3_LATENT_GATHER_MAX_ROWS
        # (block_m, warps_m, warps, buffers)
        if not ring:
            tile = (replicated_block_m, 1 if rows <= small_batch._BLOCK_M else 2)
            tile += (_K3_LATENT_GEMM_NUM_WARPS, 2)
        elif rows < _K3_LATENT_GEMM_TALL_MIN_ROWS:
            tile = (64, 2, 4, 4)
        else:
            tile = (128, 4, 8, 3)
        block_m, warps_m, gemm_warps, gemm_buffers = tile
        partials = torch.empty(
            (split_k, rows, _K3_PACKED_INPUT_ROWS),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        split_stride = rows * _K3_PACKED_INPUT_ROWS
        # Narrow tiles spread a rank's columns; split-K sums do not depend on the tile.
        gemm_block = 32 if rows <= small_batch._BLOCK_M else 64
        if all_router_columns:
            router_start, gemm_router_tiles = 0, _K3_ROUTER // gemm_block
        else:
            router_start = rank * router_local
            gemm_router_tiles = -(-router_local // gemm_block)
        gemm_latent_tiles = -(-latent_local // gemm_block)
        gemm_shared_tiles = 2 * _K3_SHARED // gemm_block
        gemm_tiles = gemm_router_tiles + gemm_latent_tiles + gemm_shared_tiles
        small_batch.gluon_latent_input_small_batch_gfx950[
            (-(-rows // block_m) * split_k * gemm_tiles,)
        ](
            hidden_states,
            packed_weight,
            partials,
            rows,
            split_stride,
            HIDDEN=_K3_HIDDEN,
            TOTAL_N=_K3_PACKED_INPUT_ROWS,
            BLOCK_M=block_m,
            BLOCK_N=gemm_block,
            BLOCK_K=small_batch._BLOCK_K,
            SPLIT_K=split_k,
            NUM_WARPS=gemm_warps,
            WARPS_M=warps_m,
            REGION0_START=router_start,
            REGION0_TILES=gemm_router_tiles,
            REGION1_START=_K3_ROUTER + rank * latent_local,
            REGION1_TILES=gemm_latent_tiles,
            REGION2_START=_K3_ROUTER + _K3_LATENT,
            REGION2_TILES=gemm_shared_tiles,
            NBUF=gemm_buffers,
            GROUP_M=ring,
            num_warps=gemm_warps,
        )
        return partials, split_k, split_stride

    def can_latent_input_gather_routed(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        routing: K3MoeRouting,
        down_weight: torch.Tensor,
        down_out: torch.Tensor | None,
    ) -> bool:
        """Whether ``latent_input_gather_routed`` serves these decode rows."""
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.latent_route import (
            K3_ROUTE_SCRATCH_WORDS,
        )

        if not self.can_latent_input_gather(hidden_states, packed_weight):
            return False
        rows = hidden_states.shape[0]
        device = hidden_states.device
        block_size = routing.block_size
        return (
            rows <= _K3_LATENT_ROUTED_MAX_ROWS
            and block_size > 0
            and not block_size & (block_size - 1)
            and all(
                t.shape == shape
                and t.dtype == dtype
                and t.is_contiguous()
                and t.device == device
                for t, shape, dtype in (
                    (routing.correction_bias, (_K3_ROUTER,), torch.float32),
                    (routing.scratch, (K3_ROUTE_SCRATCH_WORDS,), torch.int32),
                    (down_weight, (_K3_HIDDEN, _K3_SHARED), torch.bfloat16),
                )
            )
            and (
                down_out is None
                or (
                    down_out.shape == (rows, _K3_HIDDEN)
                    and down_out.dtype == torch.bfloat16
                    and down_out.device == device
                    and down_out.stride(1) == 1
                    and down_out.stride(0) >= _K3_HIDDEN
                )
            )
        )

    def latent_input_gather_routed(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        *,
        beta: float,
        linear_beta: float | None,
        routing: K3MoeRouting,
        down_weight: torch.Tensor,
        down_out: torch.Tensor | None = None,
        quantize: bool = False,
    ) -> tuple:
        """``latent_input_gather`` with routing and the shared projection.

        Every rank also projects all router columns, so each routes its
        replicated rows while their latent is gathered, as
        ``kimi3_sigmoid_bias_topk_sorted`` does with ``routing``, and the
        same launch writes the shared SiTU input's down projection by
        ``down_weight`` (``[7168, 768]``) into ``down_out`` or a new tensor.

        Returns ``(router_logits, routed_input, routes, shared_partial,
        routed_fp8)``: the logits and latent as ``latent_input_gather``,
        ``routes`` as ``kimi3_sigmoid_bias_topk_sorted`` returns them, the
        BF16 ``[rows, 7168]`` down projection, and with ``quantize`` the
        latent's ``(fp8, scale)``, else None.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
        )
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.latent_gather import (
            iris_k3moe_latent_input_gather_routed,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import (
            latent_input_small_batch as small_batch,
        )
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
            _DYNAMIC_FP8_E4M3_MAX,
            _DYNAMIC_FP8_MIN_AMAX,
        )

        assert self.can_latent_input_gather_routed(
            hidden_states, packed_weight, routing, down_weight, down_out
        )
        if beta <= 0.0 or (linear_beta is not None and linear_beta <= 0.0):
            raise ValueError("SiTU beta values must be positive")
        rows = hidden_states.shape[0]
        world_size = self.all_reduce.world_size
        device = hidden_states.device
        block = small_batch._BLOCK_N
        latent_tiles = -(-(_K3_LATENT // world_size) // block)
        situ_tiles = _K3_SHARED // block
        down_tiles = _K3_HIDDEN // 64
        partials, split_k, split_stride = self._latent_input_partials(
            hidden_states, packed_weight, all_router_columns=True
        )
        router_out = torch.empty((rows, _K3_ROUTER), dtype=torch.float32, device=device)
        routed_out = torch.empty(
            (rows, _K3_LATENT), dtype=hidden_states.dtype, device=device
        )
        situ = torch.empty((rows, _K3_SHARED), dtype=hidden_states.dtype, device=device)
        if down_out is None:
            down_out = hidden_states.new_empty((rows, _K3_HIDDEN))
        if quantize:
            routed_fp8 = torch.empty(
                (rows, _K3_LATENT), dtype=torch.float8_e4m3fn, device=device
            )
            routed_scale = torch.empty(1, dtype=torch.float32, device=device)
        else:
            routed_fp8, routed_scale = routed_out, router_out
        block_size = routing.block_size
        routes = rows * 16
        # gluon_moe_sorting's capacity: every nonempty expert may add a partial block.
        capacity = (
            (routes + min(routes, _K3_ROUTER) * (block_size - 1))
            // block_size
            * block_size
        )
        topk_weights = torch.empty((rows, 16), dtype=torch.float32, device=device)
        topk_ids = torch.empty((rows, 16), dtype=torch.int32, device=device)
        sorted_ids = torch.empty((capacity,), dtype=torch.int32, device=device)
        sorted_weights = torch.empty((capacity,), dtype=torch.float32, device=device)
        sorted_expert_ids = torch.empty(
            (-(-capacity // block_size),), dtype=torch.int32, device=device
        )
        num_valid_ids = torch.empty((2,), dtype=torch.int32, device=device)
        lamport = self.lamport
        iris_k3moe_latent_input_gather_routed[
            (rows * (1 + latent_tiles + situ_tiles) + down_tiles + rows,)
        ](
            partials,
            situ,
            router_out,
            routed_out,
            routed_fp8,
            self._latent_fp8_sync,
            routed_scale,
            lamport.mailbox,
            lamport.epochs,
            lamport.peer_mailboxes,
            float(beta),
            1.0 if linear_beta is None else float(linear_beta),
            rows,
            split_stride,
            routing.correction_bias,
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            routing.scratch,
            down_weight,
            down_out,
            down_out.stride(0),
            self._latent_down_sync,
            RANK=self.all_reduce.rank_in_group,
            WORLD_SIZE=world_size,
            SPLIT_K=split_k,
            TOTAL_N=_K3_PACKED_INPUT_ROWS,
            ROUTER_N=_K3_ROUTER,
            LATENT_N=_K3_LATENT,
            SHARED_N=_K3_SHARED,
            HAS_LINEAR_BETA=linear_beta is not None,
            MAX_ELEMENTS=lamport.max_numel,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            NUM_WARPS=4,
            MAX_ROWS=_K3_LATENT_SYNC_ROWS,
            ROUTED_SCALING_FACTOR=float(routing.routed_scaling_factor),
            NORMALIZE_TOPK_WEIGHTS=routing.normalize_topk_weights,
            BLOCK_SHIFT=block_size.bit_length() - 1,
            DOWN_N=_K3_HIDDEN,
            DOWN_BLOCK_M=_K3_LATENT_ROUTED_MAX_ROWS,
            QUANTIZE=quantize,
            MIN_AMAX=_DYNAMIC_FP8_MIN_AMAX,
            FP8_MAX=_DYNAMIC_FP8_E4M3_MAX,
            num_warps=4,
        )
        sorted_routes = (
            topk_weights,
            topk_ids,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
        )
        return (
            router_out,
            routed_out,
            sorted_routes,
            down_out,
            (routed_fp8, routed_scale) if quantize else None,
        )

    def moe_row_sharded_inputs(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        *,
        beta: float,
        linear_beta: float | None,
        route,
        attention_gather,
    ):
        """Project, route and quantize replicated MoE rows once per row, then gather.

        See ``IrisAllReduceShardedState.moe_row_sharded_inputs``; ``None`` when
        the sharded state is absent or declines the shape. ``attention_gather``
        is ``attention_mix``'s pending gather of ``hidden_states``, or None.
        """
        if self.sharded is None:
            return None
        return self.sharded.moe_row_sharded_inputs(
            hidden_states,
            packed_weight,
            beta=beta,
            linear_beta=linear_beta,
            route=route,
            attention_gather=attention_gather,
        )

    def moe_row_sharded_inputs_and_shared(
        self,
        hidden_states: torch.Tensor,
        packed_weight: torch.Tensor,
        down_weight: torch.Tensor,
        outputs: tuple[torch.Tensor, torch.Tensor],
        *,
        beta: float,
        linear_beta: float | None,
        route,
        attention_gather,
    ):
        """Route owned rows; defer the shared expert, which waits for ``attention_gather``.

        See ``IrisAllReduceShardedState.moe_row_sharded_inputs_and_shared``;
        ``outputs`` are the borrowed ``(routed, shared)`` producer inputs.
        ``None``, launching nothing, when the sharded state is absent or
        declines.
        """
        if self.sharded is None or not self.all_reduce.owns_outputs(outputs):
            return None
        return self.sharded.moe_row_sharded_inputs_and_shared(
            hidden_states,
            packed_weight,
            down_weight,
            *outputs,
            beta=beta,
            linear_beta=linear_beta,
            route=route,
            attention_gather=attention_gather,
        )

    def join_gather(self, pending) -> torch.Tensor:
        """Order the calling stream after ``attention_mix``'s deferred gather."""
        return self.sharded.join_gather(pending)

    def gather_prefill_topk(
        self, selection: torch.Tensor, lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """See ``IrisAllReduceShardedState.gather_prefill_topk``; ``None`` without it."""
        if self.sharded is None:
            return None
        return self.sharded.gather_prefill_topk(selection, lens)

    def moe_tail(
        self,
        routed_partial: torch.Tensor,
        shared_partial: torch.Tensor,
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        *,
        prefix_is_sharded: bool,
        norm_weight: torch.Tensor | None,
        eps: float | None,
        shared_reduced,
    ) -> torch.Tensor | None:
        """Reduce, normalize, and project owned row shards, then gather the output.

        ``shared_reduced`` is ``project_moe_shared``'s record, or None.
        """
        if self.sharded is None or not self.all_reduce.owns_outputs(
            (routed_partial, shared_partial)
        ):
            self.join_moe_shared(shared_reduced, shared_partial)
            return None
        return self.sharded.moe_tail(
            routed_partial,
            shared_partial,
            prefix,
            projection_weight,
            prefix_is_sharded=prefix_is_sharded,
            norm_weight=norm_weight,
            eps=eps,
            shared_reduced=shared_reduced,
        )

    def moe_tail_mix(
        self,
        routed_partial: torch.Tensor,
        shared_partial: torch.Tensor,
        prefix: torch.Tensor,
        projection_weight: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Finish owned MoE residual rows; gather the next AttnRes mix instead."""
        if self.sharded is None or not self.all_reduce.owns_outputs(
            (routed_partial, shared_partial)
        ):
            self.join_moe_shared(kwargs["shared_reduced"], shared_partial)
            return None
        return self.sharded.moe_tail_mix(
            routed_partial, shared_partial, prefix, projection_weight, **kwargs
        )

    def attention_mix(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor | None,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        *,
        eps: float,
        out_norm_weight: torch.Tensor,
        out_norm_eps: float,
        num_valid_blocks: int,
        residual_is_sharded: bool,
        published,
        defer_gather: bool,
    ) -> tuple | None:
        """Mix owned attention row shards and gather the normalized activation.

        ``published`` is ``take_published``'s record of this partial, or None.
        With ``defer_gather`` a third value is the pending gather to join.
        """
        if self.sharded is None or not self.all_reduce.owns_outputs((partial,)):
            return None
        return self.sharded.attn_mix(
            partial,
            residual,
            block_residual,
            res_weight,
            rms_weight,
            eps=eps,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            num_valid_blocks=num_valid_blocks,
            residual_is_sharded=residual_is_sharded,
            published=published,
            defer_gather=defer_gather,
        )

    def project_attention(
        self, activation: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
    ) -> bool:
        """Write ``activation @ weight.T`` into ``out``, publishing row tiles.

        Returns False, launching nothing, unless ``out`` is the borrowed producer
        input and ``attention_mix`` can overlap its scatter with this GEMM.
        """
        if self.sharded is None or not self.all_reduce.owns_outputs((out,)):
            return False
        return self.sharded.project_attention(activation, weight, out)

    def project_moe_shared(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        outputs: tuple[torch.Tensor, torch.Tensor],
    ):
        """Write the MoE shared partial into ``outputs[1]`` and reduce it on the side.

        ``outputs`` are the borrowed ``(routed, shared)`` producer inputs. Returns
        a record for ``moe_tail``, ``moe_tail_mix`` or ``join_moe_shared``, or
        None, launching nothing, when the overlap does not apply.
        """
        if self.sharded is None or not self.all_reduce.owns_outputs(outputs):
            return None
        return self.sharded.project_moe_shared(activation, weight, *outputs)

    def join_moe_shared(self, shared_reduced, shared_partial: torch.Tensor) -> None:
        """Order the calling stream after ``project_moe_shared``'s reduction."""
        if shared_reduced is not None:
            self.sharded.join_moe_shared(shared_reduced, shared_partial)

    def take_published(self, partial: torch.Tensor):
        """The last ``project_attention`` record if it wrote ``partial``, else None."""
        if self.sharded is None:
            return None
        return self.sharded.take_published(partial)

    def attnres_supported(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        score_weight: torch.Tensor,
        output_weight: torch.Tensor,
        scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> bool:
        """Check the prepared fused AttnRes contract without allocating."""
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
            ATTNRES_EPILOGUE_MAX_ROWS,
            attnres_supported,
        )

        if self.attnres is None or partial.ndim != 2:
            return False
        rows = partial.shape[0]
        lamported = rows <= self.attnres.lamport_max_rows
        # Rows past the push one-shot's inbox reduce through the two-shot.
        pushed = (
            partial.numel() <= self.attnres.max_numel and rows <= self.attnres.max_rows
        )
        reduced = (
            _K3_TWO_SHOT_MIN_ROWS <= rows <= ATTNRES_EPILOGUE_MAX_ROWS
            and self.two_shot_region is not None
            and self.two_shot_min_numel <= partial.numel() <= self.two_shot_max_numel
            and partial.is_contiguous()
        )
        return (lamported or pushed or reduced) and attnres_supported(
            partial,
            residual,
            score_weight,
            output_weight,
            scratch,
            world_size=self.all_reduce.world_size,
            device=self.all_reduce.device,
            max_rows=ATTNRES_EPILOGUE_MAX_ROWS,
        )

    def attnres_combine(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        score_weight: torch.Tensor,
        output_weight: torch.Tensor,
        scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized AttnRes output and the accumulated residual.

        Within the Lamport window a fused two-shot normally reduces
        and finishes the partial. Otherwise it reduces through the Lamport
        one-shot or two-shot mailboxes, in the fused kernel's
        ascending rank order, and a row epilogue finishes it; the fused push
        one-shot serves the rest.
        """
        assert self.attnres is not None
        # At eight rows on gfx1250, a separate row epilogue lets the
        # one-shot reduction use 112 programs. Keep the fused
        # path when the one-shot mailbox or payload window is unavailable.
        split = (
            partial.shape[0] == 8
            and current_platform().is_cdna5
            and self.lamport is not None
            and partial.is_contiguous()
            and partial.numel() <= self.lamport.max_numel
            and partial.numel() < self.two_shot_min_numel
        )
        if partial.shape[0] <= self.attnres.lamport_max_rows and not split:
            return self.attnres.lamport(
                partial, residual, score_weight, output_weight, scratch, eps
            )
        reduced = (
            self._reduce_attention_lamport(partial) if partial.is_contiguous() else None
        )
        if reduced is not None:
            return self.attnres.epilogue(
                reduced, residual, score_weight, output_weight, scratch, eps
            )
        return self.attnres.run(
            partial, residual, score_weight, output_weight, scratch, eps
        )

    def attnres_projection_supported(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        score_weight: torch.Tensor,
        output_weight: torch.Tensor,
        scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> bool:
        """Whether ``attnres_projection_combine`` serves these rows."""
        return self.attnres is not None and self.attnres.gated_projection_supported(
            x, gate, norm_weight, weight, residual, score_weight, output_weight, scratch
        )

    def attnres_projection_combine(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        score_weight: torch.Tensor,
        output_weight: torch.Tensor,
        scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        norm_eps: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``attnres_combine`` of ``mv_rmsnorm_gated_sigmoid(x, gate,
        norm_weight, weight)``'s rows, projected and reduced in one launch.

        The residual matches the Lamport window of ``attnres_combine`` bit for
        bit; the hidden rows sum in another order, see
        ``IrisAttnResState.gated_projection_lamport``.
        """
        assert self.attnres is not None
        return self.attnres.gated_projection_lamport(
            x,
            gate,
            norm_weight,
            weight,
            norm_eps,
            residual,
            score_weight,
            output_weight,
            scratch,
            eps,
        )

    def _reduce_attention_lamport(self, partial: torch.Tensor) -> torch.Tensor | None:
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
            iris_lamport_allreduce,
        )

        rows = partial.shape[0]
        numel = partial.numel()
        if (
            partial.ndim != 2
            or partial.shape[1] != _K3_HIDDEN
            or partial.dtype != self.all_reduce.dtype
        ):
            return None
        if (
            rows >= _K3_TWO_SHOT_MIN_ROWS
            and self.two_shot_region is not None
            and self.two_shot_min_numel <= numel <= self.two_shot_max_numel
        ):
            return self._run_two_shot(numel, partial).view(rows, _K3_HIDDEN)
        lamport = self.lamport
        if lamport is None or numel > lamport.max_numel:
            return None
        # With just 112 tiles, a second wave halves the peer reads per lane.
        two_waves = (
            rows == 8 and lamport.peers.world_size == 8 and current_platform().is_cdna5
        )
        output = torch.empty_like(partial)
        iris_lamport_allreduce[(numel // lamport.BLOCK_ELEMENTS,)](
            partial,
            lamport.mailbox,
            output,
            lamport.epochs,
            *lamport.peer_mailboxes,
            RANK=lamport.peers.rank,
            WORLD_SIZE=lamport.peers.world_size,
            TOTAL_ELEMENTS=numel,
            MAX_ELEMENTS=lamport.max_numel,
            NUM_STAGES=lamport.NUM_STAGES,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=2 if two_waves else lamport.NUM_SUBGROUPS,
        )
        return output


def prepare_k3_communication(
    *,
    group: dist.ProcessGroup,
    rank_in_group: int,
    staged_max_numel: int,
    producer_direct_max_numel: int,
    attnres_max_numel: int,
    attnres_max_rows: int,
    enable_lamport: bool,
    sharded_max_rows: int,
    dtype: torch.dtype,
    device: torch.device,
    all_reduce: "IrisAllReduce | None",
    pull_exchange_max_bytes: int = 0,
    word_max_rows: int = 0,
    topk_merge_max_rows: int = 0,
    topk_merge_rider_bytes: int = 0,
) -> K3IrisState:
    """Prepare a group's combined K3 buffers before graph capture.

    Capacities are elements except the explicitly named row and byte
    capacities. Zero omits that path. ``all_reduce`` shares an already
    prepared generic operation, or None creates it. The returned state owns
    all model-specific storage.
    """
    from tokenspeed_kernel.ops.communication._iris import (
        HEAP_HEADROOM_BYTES,
        MIN_HEAP_BYTES,
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication._iris.all_reduce import ProducerLamport
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        IrisAllReduceShardedState,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
        IrisAttnResState,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
        IrisTopkGatherMerge,
    )
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
        IrisPullExchange,
    )
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce

    world_size = group.size()
    if (
        min(
            staged_max_numel,
            producer_direct_max_numel,
            attnres_max_numel,
            attnres_max_rows,
            sharded_max_rows,
            pull_exchange_max_bytes,
            word_max_rows,
            topk_merge_max_rows,
            topk_merge_rider_bytes,
        )
        < 0
    ):
        raise ValueError("Iris communication capacities must be non-negative")
    if bool(attnres_max_numel) != bool(attnres_max_rows):
        raise ValueError(
            "AttnRes element and row capacities must both be zero or non-zero"
        )
    if all_reduce is not None:
        if (
            all_reduce.group is not group
            or all_reduce.dtype != dtype
            or all_reduce.rank_in_group != rank_in_group
            or all_reduce.device != device
            or all_reduce.staged_max_numel < staged_max_numel
            or all_reduce.producer_direct_max_numel < producer_direct_max_numel
        ):
            raise RuntimeError(
                "Prepare K3 communication before the group's first all-reduce"
            )
        producer_direct_max_numel = all_reduce.producer_direct_max_numel
    if sharded_max_rows:
        IrisAllReduceShardedState.validate_capacity(
            sharded_max_rows, world_size, dtype, producer_direct_max_numel
        )
    capacities = (staged_max_numel, producer_direct_max_numel, world_size, dtype)
    total_bytes = IrisAllReduce.heap_bytes(*capacities) if all_reduce is None else 0
    lamport_bytes = (
        IrisAllReduce.lamport_heap_bytes(*capacities) if all_reduce is None else 0
    )
    attnres_lamport_rows = _k3_attnres_lamport_rows(world_size, enable_lamport)
    attnres_lamport_bytes = 0
    if attnres_max_numel:
        total_bytes += IrisAttnResState.heap_bytes(
            attnres_max_numel, attnres_max_rows, world_size, dtype
        )
        if attnres_lamport_rows:
            attnres_lamport_bytes = IrisAttnResState.lamport_heap_bytes(
                attnres_lamport_rows, world_size, dtype
            )
        bank_rows = _k3_attnres_bank_rows(
            world_size, enable_lamport, producer_direct_max_numel
        )
        if bank_rows:
            attnres_lamport_bytes += IrisAttnResState.lamport_heap_bytes(
                bank_rows, world_size, dtype
            )
    if enable_lamport and ProducerLamport.supported(world_size, dtype):
        lamport_numel = _k3_lamport_numel(producer_direct_max_numel)
        if lamport_numel:
            total_bytes += ProducerLamport.heap_bytes(lamport_numel, world_size)
            if world_size == 8:
                total_bytes += _k3_two_shot_heap_bytes(producer_direct_max_numel)
    sharded_bytes = (
        IrisAllReduceShardedState.heap_bytes(sharded_max_rows, world_size, dtype)
        if sharded_max_rows
        else 0
    )
    pull_exchange_bytes = (
        IrisPullExchange.heap_bytes(pull_exchange_max_bytes, world_size)
        if pull_exchange_max_bytes
        else 0
    )
    word_max_bytes = (
        LamportWordMax.heap_bytes(word_max_rows, world_size) if word_max_rows else 0
    )
    topk_merge_bytes = (
        IrisTopkGatherMerge.heap_bytes(
            topk_merge_max_rows, world_size, topk_merge_rider_bytes
        )
        if topk_merge_max_rows
        else 0
    )
    # Preserve the base heap's headroom for other collective operations.
    ctx = get_or_create_context(
        heap_size=max(MIN_HEAP_BYTES, total_bytes + HEAP_HEADROOM_BYTES)
        + lamport_bytes
        + sharded_bytes
        + pull_exchange_bytes
        + attnres_lamport_bytes
        + word_max_bytes
        + topk_merge_bytes,
    )
    if all_reduce is None:
        all_reduce = IrisAllReduce(
            IrisGroup(ctx, group, rank_in_group, device),
            staged_max_numel,
            producer_direct_max_numel,
            dtype,
        )
    state = K3IrisState(
        all_reduce,
        attnres_max_numel=attnres_max_numel,
        attnres_max_rows=attnres_max_rows,
        enable_lamport=enable_lamport,
        sharded_max_rows=sharded_max_rows,
        pull_exchange_max_bytes=pull_exchange_max_bytes,
        word_max_rows=word_max_rows,
        topk_merge_max_rows=topk_merge_max_rows,
        topk_merge_rider_bytes=topk_merge_rider_bytes,
    )
    all_reduce.peers.finish_prepare()
    return state
