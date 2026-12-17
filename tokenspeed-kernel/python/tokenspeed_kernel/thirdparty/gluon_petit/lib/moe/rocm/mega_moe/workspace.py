"""Native MegaMoE symmetric-workspace layout and offsets."""

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import lib.tal.host_device as _host_device_module
from lib.moe.rocm.memory_ops import MakeBufferResource
from lib.moe.rocm.ops.mxfp4_activation import MxFp4ActivationLayout
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.host_device import host_device
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g


class MegaMoEWorkspaceTooLarge(ValueError):
    """An area the kernels address through one buffer resource reaches 2^32 bytes."""


class WorkspaceState(NamedTuple):
    # 64-bit address of the heap in this process's mapping; each rank slot's
    # base is computed from it, never through a 32-bit offset.
    base_: object
    # Every rank's control record (signals, counters, plan bases).
    control_: object
    # This rank's private area.
    local_: object
    rank_id_: object


@g.constexpr_function
def AlignUp(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


class MegaMoEWorkspace(DeviceTemplate):
    __triton_builtin__ = True

    def __init__(self, Layout):
        self.Layout = Layout
        self.kXGpuBarrierCounterOffset = 0
        self.kCacheLineBytes = 128
        self.kPageBytes = 4096
        self.kLargePageBytes = 2 * 1024 * 1024
        self.kXGpuEpochCounterOffset = self.kCacheLineBytes
        self.kXGpuEpochSignalBaseOffset = 2 * self.kCacheLineBytes
        self.kXGpuBarrierRecordBytes = (
            4 * 4096
            if Layout.kNumExperts > 512
            else (2 * 4096 if Layout.kNumExperts > 128 else 4096)
        )
        self.kMaxGridSyncSlots = getattr(Layout, "kGridSyncSlots", 2)
        self.kNumRanks = Layout.kNumRanks
        self.kNumExperts = Layout.kNumExperts
        self.kNumExpertsPerRank = self.kNumExperts // self.kNumRanks
        self.kMaxTokensPerRank = Layout.kMaxTokensPerRank
        self.kTopK = Layout.kTopK
        self.kDirectWorkShards = 8
        self.kDirectWorkHeadSets = 2
        self.kDirectWorkShardStride = 64
        self.kDirectWorkHeadBytes = (
            self.kDirectWorkHeadSets
            * self.kDirectWorkShards
            * self.kDirectWorkShardStride
        )
        self.kRankSymBufferBase = self.kNumRanks * self.kXGpuBarrierRecordBytes
        self.kSortedTokenBlock = 32
        self.kMaxExpertsPerToken = min(self.kTopK, self.kNumExpertsPerRank)
        self.kMaxPoolTokens = AlignUp(
            self.kNumRanks * self.kMaxTokensPerRank * self.kMaxExpertsPerToken
            + self.kNumExpertsPerRank * (self.kSortedTokenBlock - 1),
            self.kSortedTokenBlock,
        )
        self.kMaxPoolBlocks = self.kMaxPoolTokens // self.kSortedTokenBlock
        self.kL2ScaleRows = MxFp4ActivationLayout.PaddedScaleRows(self.kMaxPoolTokens)
        self.kL2ScaleCols = MxFp4ActivationLayout.ScaleCols(Layout.kInterDim)
        self.kL2ArrivalMaskBytes = self.kMaxPoolBlocks * 4
        self.kL2TokenBufferBytes = self.kMaxPoolTokens * Layout.kInterDim // 2
        self.kL2ScaleBufferBytes = self.kL2ScaleRows * self.kL2ScaleCols
        self.kDirectControlOffset = 3 * self.kCacheLineBytes
        self.kDirectEntryCountBytes = Layout.kNumSMs * 4
        self.kDirectPlanBaseBytes = self.kNumExperts * 8
        self.kDirectCountDoneBytes = 2 * self.kNumRanks * 4
        self.kDirectPlanReadyBytes = 2 * self.kNumRanks * 4
        self.kDirectPayloadReadyBytes = 2 * self.kNumExpertsPerRank * 4
        self.kDirectEpochGateBytes = 4
        self.kDirectLaunchReadyBytes = self.kNumRanks * 4
        self.kDirectControlBytes = (
            self.kDirectEntryCountBytes
            + self.kDirectPlanBaseBytes
            + self.kDirectCountDoneBytes
            + self.kDirectPlanReadyBytes
            + self.kDirectPayloadReadyBytes
            + self.kDirectEpochGateBytes
            + self.kDirectLaunchReadyBytes
        )
        # A rank slot holds the areas below in this order; k<Area>SlotOffset is
        # where each starts within the slot.
        self.kRecvCounterBytes = self.kNumRanks * self.kNumExpertsPerRank * 8
        self.kRouteOutputBytes = self.kMaxTokensPerRank * Layout.kRouteOutputBufferBytes
        self.kRouteOutputReadyBytes = 2 * self.kMaxTokensPerRank * 4
        self.kL1PayloadArrivalMaskBytes = self.kMaxPoolBlocks * 4
        self.kTokenMetadataBytes = self.kMaxPoolTokens * 8
        self.kL1TokenBufferBytes = self.kMaxPoolTokens * Layout.kInputTokenBytes
        self.kL1TokenWeightBytes = self.kMaxPoolTokens * 4
        self.kRecvCounterSlotOffset = 0
        self.kRouteOutputSlotOffset = self.kRecvCounterBytes
        self.kRouteOutputReadySlotOffset = (
            self.kRouteOutputSlotOffset + self.kRouteOutputBytes
        )
        self.kL1PayloadArrivalMaskSlotOffset = (
            self.kRouteOutputReadySlotOffset + self.kRouteOutputReadyBytes
        )
        self.kTokenMetadataSlotOffset = (
            self.kL1PayloadArrivalMaskSlotOffset + self.kL1PayloadArrivalMaskBytes
        )
        self.kL1TokenBufferSlotOffset = (
            self.kTokenMetadataSlotOffset + self.kTokenMetadataBytes
        )
        self.kL1TokenWeightSlotOffset = (
            self.kL1TokenBufferSlotOffset + self.kL1TokenBufferBytes
        )
        self.kRankSlotRawBytes = (
            self.kL1TokenWeightSlotOffset + self.kL1TokenWeightBytes
        )
        self.kSlotStride = AlignUp(self.kRankSlotRawBytes, self.kRankSymBufferBase)
        self.kLocalOffsetBase = AlignUp(
            self.kRankSymBufferBase + self.kNumRanks * self.kSlotStride,
            self.kLargePageBytes,
        )
        self.kLocalBytes = (
            self.kCacheLineBytes
            + self.kDirectWorkHeadBytes
            + self.kMaxTokensPerRank * self.kTopK * 4
            + self.kNumExperts * 8
            + self.kNumExpertsPerRank * 8
            + self.kNumExperts * self.kMaxTokensPerRank * 4
            + self.kMaxTokensPerRank * self.kTopK * 4
            + self.kMaxTokensPerRank * Layout.kInputTokenBytes
            + self.kL2ArrivalMaskBytes
            + self.kL2TokenBufferBytes
            + self.kL2ScaleBufferBytes
        )
        self.kWorkspaceBytes = self.kLocalOffsetBase + self.kLocalBytes
        assert self.kMaxGridSyncSlots * 4 + 4 < self.kCacheLineBytes
        assert (
            self.kDirectControlOffset + self.kDirectControlBytes
            <= self.kXGpuBarrierRecordBytes
        )
        assert self.kNumExperts % self.kNumRanks == 0 and self.kNumRanks < 256
        # No buffer resource spans the heap: a rank slot's base is a 64-bit
        # address (RankSlotResource), and the L1 token rows and route-output
        # rows, whose areas pass 2^32 bytes first, each take a resource based
        # at the row. Every other area is addressed through one resource with
        # unsigned 32-bit offsets, so it must stay below 2^32 bytes.
        for area, size in (
            ("control records", self.kRankSymBufferBase),
            ("receive counters", self.kRecvCounterBytes),
            ("L1 payload arrival masks", self.kL1PayloadArrivalMaskBytes),
            ("token metadata", self.kTokenMetadataBytes),
            ("L1 token weights", self.kL1TokenWeightBytes),
            ("local area", self.kLocalBytes),
        ):
            if size >= 1 << 32:
                raise MegaMoEWorkspaceTooLarge(
                    f"MegaMoE workspace for {self.kMaxTokensPerRank} tokens per rank "
                    f"at {self.kNumRanks} ranks and {self.kNumExperts} experts: its "
                    f"{area} take {size} bytes, past the 2^32-byte range of the one "
                    "buffer resource that addresses them"
                )

    @property
    def cache_key(self):
        return (
            sha256(
                Path(__file__).read_bytes()
                + Path(_host_device_module.__file__).read_bytes()
            ).hexdigest()
            + "MegaMoEWorkspace("
            + repr(sorted((k, v) for k, v in vars(self).items() if k != "Layout"))
            + ")"
        )

    @device_method
    def Initialize(self, buf_base, rank_id):
        return WorkspaceState(
            buf_base,
            MakeBufferResource(buf_base, self.kRankSymBufferBase),
            MakeBufferResource(buf_base + self.kLocalOffsetBase, self.kLocalBytes),
            (l.full((), 0, l.uint32) + rank_id).to(l.uint32),
        )

    @device_method
    def Rank(self, state):
        return state.rank_id_

    @device_method
    def RankSlotResource(self, state, rank, slot_offset, byte_range):
        """A buffer resource at ``slot_offset`` bytes into ``rank``'s slot.

        Its base is a 64-bit address computed in scalar registers. Each process
        maps rank r's slot at kRankSymBufferBase + r * kSlotStride from its heap
        base, so the base per destination rank is arithmetic, not a table in
        memory. ``rank`` and ``slot_offset`` must be wave-uniform; lanes then
        address the ``byte_range`` bytes with 32-bit offsets.
        """
        offset = (
            self.kRankSymBufferBase
            + (l.full((), 0, l.int64) + rank).to(l.int64) * self.kSlotStride
            + slot_offset
        )
        return MakeBufferResource(state.base_ + offset, byte_range)

    @device_method
    def RecvCounters(self, state, rank):
        """``rank``'s receive counters; offsets from RecvCounterOffset."""
        return self.RankSlotResource(
            state, rank, self.kRecvCounterSlotOffset, self.kRecvCounterBytes
        )

    @device_method
    def RouteOutputRows(self, state, rank, first_route, routes):
        """``routes`` route-output rows of ``rank``'s slot from ``first_route``.

        A route is one token's top-k slot: ``token * kTopK + k``.
        """
        route_bytes: l.constexpr = self.Layout.kRouteOutputBufferBytes // self.kTopK
        return self.RankSlotResource(
            state,
            rank,
            self.kRouteOutputSlotOffset
            + (l.full((), 0, l.int64) + first_route).to(l.int64) * route_bytes,
            routes * route_bytes,
        )

    @device_method
    def L1PayloadArrivalMasks(self, state, rank):
        """``rank``'s L1 payload arrival masks; offsets ``pool_block * 4``."""
        return self.RankSlotResource(
            state,
            rank,
            self.kL1PayloadArrivalMaskSlotOffset,
            self.kL1PayloadArrivalMaskBytes,
        )

    @device_method
    def TokenMetadata(self, state, rank):
        """``rank``'s pool-row metadata; offsets ``pool_token_index * 8``."""
        return self.RankSlotResource(
            state, rank, self.kTokenMetadataSlotOffset, self.kTokenMetadataBytes
        )

    @device_method
    def L1TokenRows(self, state, rank, first_pool_row, rows):
        """``rows`` L1 token rows of ``rank``'s pool from ``first_pool_row``."""
        return self.RankSlotResource(
            state,
            rank,
            self.kL1TokenBufferSlotOffset
            + (l.full((), 0, l.int64) + first_pool_row).to(l.int64)
            * self.Layout.kInputTokenBytes,
            rows * self.Layout.kInputTokenBytes,
        )

    @device_method
    def L1TokenWeights(self, state, rank):
        """``rank``'s pool-row route weights; offsets ``pool_token_index * 4``."""
        return self.RankSlotResource(
            state, rank, self.kL1TokenWeightSlotOffset, self.kL1TokenWeightBytes
        )

    @host_device
    def XGpuBarrierRecordBytes(self):
        return self.kXGpuBarrierRecordBytes

    @host_device
    def RankSymBufferBase(self):
        return self.kRankSymBufferBase

    @host_device
    def XGpuBarrierCounterOffset(self, rank):
        return self.kXGpuBarrierCounterOffset + rank * self.kXGpuBarrierRecordBytes

    @host_device
    def XGpuBarrierSignalOffset(self, rank, phase):
        return self.XGpuBarrierCounterOffset(rank) + 4 + phase * 4

    @host_device
    def XGpuEpochCounterOffset(self, rank):
        return rank * self.kXGpuBarrierRecordBytes + self.kXGpuEpochCounterOffset

    @host_device
    def XGpuEpochSignalOffset(self, rank, source_rank):
        return (
            rank * self.kXGpuBarrierRecordBytes
            + self.kXGpuEpochSignalBaseOffset
            + source_rank * 4
        )

    @host_device
    def RecvCounterOffset(self, src_rank, local_expert_idx):
        return (src_rank * self.kNumExpertsPerRank + local_expert_idx) * 8

    @host_device
    def DirectPushEntryCountOffset(self, rank, block):
        return (
            self.XGpuBarrierCounterOffset(rank) + self.kDirectControlOffset + block * 4
        )

    @host_device
    def DirectPushPlanBaseOffset(self, rank, source_rank, local_expert_idx, parity=0):
        return (
            self.DirectPushEntryCountOffset(rank, self.Layout.kNumSMs - 1)
            + 4
            + (source_rank * self.kNumExpertsPerRank + local_expert_idx) * 8
            + parity * 4
        )

    @host_device
    def DirectPushCountDoneOffset(self, rank, parity, source_rank):
        return (
            self.DirectPushPlanBaseOffset(
                rank, self.kNumRanks - 1, self.kNumExpertsPerRank - 1
            )
            + 8
            + (parity * self.kNumRanks + source_rank) * 4
        )

    @host_device
    def DirectPushPlanReadyOffset(self, rank, parity, destination_rank):
        return (
            self.DirectPushCountDoneOffset(rank, 1, self.kNumRanks - 1)
            + 4
            + (parity * self.kNumRanks + destination_rank) * 4
        )

    @host_device
    def DirectPushPayloadReadyOffset(self, rank, parity, local_expert_idx):
        return (
            self.DirectPushPlanReadyOffset(rank, 1, self.kNumRanks - 1)
            + 4
            + (parity * self.kNumExpertsPerRank + local_expert_idx) * 4
        )

    @host_device
    def DirectPushEpochGateOffset(self, rank):
        return (
            self.DirectPushPayloadReadyOffset(rank, 1, self.kNumExpertsPerRank - 1) + 4
        )

    @host_device
    def DirectPushLaunchReadyOffset(self, rank, source_rank):
        return self.DirectPushEpochGateOffset(rank) + 4 + source_rank * 4

    @host_device
    def GridSyncBarrierOffset(self):
        # Local-area offsets start at this rank's private area (WorkspaceState.local_).
        return 0

    @host_device
    def DirectPushWorkHeadOffset(self, shard, head_set=0):
        return (
            self.GridSyncBarrierOffset()
            + self.kCacheLineBytes
            + (head_set * self.kDirectWorkShards + shard) * self.kDirectWorkShardStride
        )

    @host_device
    def InputTokenTopKExpertIDOffset(self):
        return (
            self.GridSyncBarrierOffset()
            + self.kCacheLineBytes
            + self.kDirectWorkHeadBytes
        )

    @host_device
    def SendCounterOffset(self, expert_idx):
        return (
            self.InputTokenTopKExpertIDOffset()
            + self.kMaxTokensPerRank * self.kTopK * 4
            + expert_idx * 8
        )

    @host_device
    def RecvSumCounterOffset(self, local_expert_idx):
        return self.SendCounterOffset(self.kNumExperts - 1) + 8 + local_expert_idx * 8

    @host_device
    def RouteIndexOffset(self, destination, local_expert_idx, slot):
        return (
            self.RecvSumCounterOffset(self.kNumExpertsPerRank - 1)
            + 8
            + (
                (destination * self.kNumExpertsPerRank + local_expert_idx)
                * self.kMaxTokensPerRank
                + slot
            )
            * 4
        )

    @host_device
    def InputTokenTopKExpertWeightOffset(self):
        return (
            self.RouteIndexOffset(
                self.kNumRanks - 1,
                self.kNumExpertsPerRank - 1,
                self.kMaxTokensPerRank - 1,
            )
            + 4
        )

    @host_device
    def InputTokensOffset(self):
        return (
            self.InputTokenTopKExpertWeightOffset()
            + self.kMaxTokensPerRank * self.kTopK * 4
        )

    @host_device
    def L2ArrivalMaskOffset(self, pool_block_index):
        return (
            self.InputTokensOffset()
            + self.kMaxTokensPerRank * self.Layout.kInputTokenBytes
            + pool_block_index * 4
        )

    @host_device
    def L2TokenBufferOffset(self, pool_token_index):
        return (
            self.L2ArrivalMaskOffset(self.kMaxPoolBlocks - 1)
            + 4
            + pool_token_index * self.Layout.kInterDim // 2
        )

    @host_device
    def L2ScaleBufferOffset(self):
        return (
            self.L2TokenBufferOffset(self.kMaxPoolTokens - 1)
            + self.Layout.kInterDim // 2
        )
