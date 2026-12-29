"""Assign rank-local expert work after dispatch publishes per-expert counts.

Each wave polls its expert counts, prefix-sums the required token blocks, then
maps a logical ticket to an expert, token block, and projection tile. Stage one
produces quantized intermediates. Stage two interleaves row blocks across
column tiles within each expert.
The M64 helpers pair adjacent blocks without crossing an expert boundary.
"""

from enum import IntEnum
from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    amdgcn_ballot,
    amdgcn_ctz64,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import first, group_gather, load_words, wave_inclusive_sum
from tokenspeed_kernel._triton import gl as l


class MegaMoEBlockPhase(IntEnum):
    kLinear1 = 0
    kLinear2 = 1


class Work(NamedTuple):
    phase: object
    expert_idx: object
    pool_block: object
    pool_row: object
    work_m: object
    tile: object


class SchedulerState(NamedTuple):
    workspace_: object
    expert_metadata_: object


class MegaMoETwoStageScheduler(DeviceTemplate):
    def __init__(self, Config):
        self._key = Config.cache_key
        self.Workspace = MegaMoEWorkspace(Config)
        self.kSortedTokenBlock = Config.kSortedTokenBlock
        self.kNumSMs, self.kNumRanks = Config.kNumSMs, Config.kNumRanks
        self.kNumExpertsPerRank = Config.kNumExperts // Config.kNumRanks
        self.kNumExpertsPerLane = (self.kNumExpertsPerRank + 63) // 64
        assert self.kNumExpertsPerLane <= 2
        self.kLinear1Tiles = Config.kInterDim // Config.kStage1GroupN
        self.kLinear2Tiles = Config.kComputeHiddenSize // Config.kGroupN
        self.kStage1M = Config.kGroupM
        # Each expert's receive count and first pool block are two words, so
        # the count is bounded by the pool the capacity sizes, not a bit field:
        # every token of every rank may route to one expert.
        self.kExpertLaneMask = (1 << min(64, self.kNumExpertsPerRank)) - 1

    @device_method
    def Construct(self, workspace):
        return SchedulerState(workspace, ())

    @device_method
    def FetchRecvSumPerExpert(self, state, wtid):
        """Wait for all dispatch producers and cache expert counts/block offsets.

        Each lane of ``expert_metadata_[i]`` holds expert ``i * 64 + lane``'s
        ``(receive count, first pool block)``.
        """
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        preceding_blocks = l.full((), 0, l.uint32)
        expert_metadata = ()
        for i in l.static_range(self.kNumExpertsPerLane):
            expert = i * 64 + wtid
            active = expert < self.kNumExpertsPerRank
            pending = active
            value = (
                l.full([64], 0, l.uint32, wtid.type.layout),
                l.full([64], 0, l.uint32, wtid.type.layout),
            )
            while first(amdgcn_ballot(pending)) != 0:
                current = load_words(
                    state.workspace_.local_,
                    expert * 8,
                    self.Workspace.RecvSumCounterOffset(0),
                    2,
                    BufferResource.kSC1Bit,
                    pending,
                )
                value = (
                    l.where(pending, current[0], value[0]),
                    l.where(pending, current[1], value[1]),
                )
                pending = active & (value[1] != self.kNumSMs * self.kNumRanks)
            blocks = (value[0] + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
            inclusive = wave_inclusive_sum(blocks)
            block_base = preceding_blocks + inclusive - blocks
            preceding_blocks += group_gather(inclusive, 63, 64)
            expert_metadata += ((value[0], block_base),)
        return SchedulerState(state.workspace_, expert_metadata)

    @device_method
    def ExpertMetadata(self, state, expert: l.constexpr):
        """Expert ``expert``'s ``(receive count, first pool block)``, wave-uniform."""
        tokens, block_base = state.expert_metadata_[expert // 64]
        return (
            first(group_gather(tokens, expert % 64, 64)),
            first(group_gather(block_base, expert % 64, 64)),
        )

    @device_method
    def EmptyWork(self):
        zero = l.full((), 0, l.uint32)
        return Work(zero, zero, zero, zero, zero, zero)

    @device_method
    def GetWork(self, state, wtid, logical_id):
        """Map a projection ticket to Work, returning false after the last tile."""
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        last_tokens, last_base = self.ExpertMetadata(state, self.kNumExpertsPerRank - 1)
        total_blocks = (
            last_base
            + (last_tokens + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        )
        linear1_work = total_blocks * self.kLinear1Tiles
        if logical_id < linear1_work:
            phase = l.full((), 0, l.uint32)
            phase_id = logical_id
            tiles_per_block = l.full((), self.kLinear1Tiles, l.uint32)
            target_block = phase_id // tiles_per_block
        else:
            phase = l.full((), 1, l.uint32)
            phase_id = logical_id - linear1_work
            tiles_per_block = l.full((), self.kLinear2Tiles, l.uint32)
            target_block = phase_id // tiles_per_block
            if phase_id >= total_blocks * tiles_per_block:
                return False, self.EmptyWork()
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens, lane_base = state.expert_metadata_[i]
            lane_blocks = (
                lane_tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            matches = (
                amdgcn_ballot(
                    (i * 64 + wtid < self.kNumExpertsPerRank)
                    & (lane_base <= target_block)
                    & (target_block < lane_base + lane_blocks)
                )
                & self.kExpertLaneMask
            )
            matches = first(matches)
            if matches != 0:
                expert = amdgcn_ctz64(matches)
                tokens = first(group_gather(lane_tokens, expert, 64))
                block_base = first(group_gather(lane_base, expert, 64))
                block_in_expert = target_block - block_base
                tile = phase_id - target_block * tiles_per_block
                # Interleave return writes across source ranks. XOR pairs blocks
                # within the expert and leaves unmatched tail blocks in place.
                partner = block_in_expert ^ tile
                swap = (phase == 1) & (partner * self.kSortedTokenBlock < tokens)
                block_in_expert = l.where(swap, partner, block_in_expert)
                target_block = block_base + block_in_expert
                work = Work(
                    phase,
                    i * 64 + expert,
                    target_block,
                    target_block * self.kSortedTokenBlock,
                    l.minimum(
                        self.kSortedTokenBlock,
                        tokens - block_in_expert * self.kSortedTokenBlock,
                    ),
                    tile,
                )
                return True, work
        return False, self.EmptyWork()

    @device_method
    def GetStage1Work(self, state, wtid, logical_id):
        l.static_assert(self.kStage1M == 32 or self.kStage1M == 64)
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        target_stage1_block = logical_id // self.kLinear1Tiles
        tile = logical_id % self.kLinear1Tiles
        if self.kStage1M == self.kSortedTokenBlock:
            for i in l.static_range(self.kNumExpertsPerLane):
                lane_tokens, lane_base = state.expert_metadata_[i]
                lane_blocks = (
                    lane_tokens + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
                matches = (
                    amdgcn_ballot(
                        (i * 64 + wtid < self.kNumExpertsPerRank)
                        & (lane_base <= target_stage1_block)
                        & (target_stage1_block < lane_base + lane_blocks)
                    )
                    & self.kExpertLaneMask
                )
                matches = first(matches)
                if matches != 0:
                    expert = amdgcn_ctz64(matches)
                    tokens = first(group_gather(lane_tokens, expert, 64))
                    block_base = first(group_gather(lane_base, expert, 64))
                    block_in_expert = target_stage1_block - block_base
                    return True, Work(
                        l.full((), 0, l.uint32),
                        i * 64 + expert,
                        target_stage1_block,
                        target_stage1_block * self.kSortedTokenBlock,
                        l.minimum(
                            self.kStage1M, tokens - block_in_expert * self.kStage1M
                        ),
                        tile,
                    )
            return False, self.EmptyWork()
        stage1_block_base = l.full((), 0, l.uint32)
        physical_block_base = l.full((), 0, l.uint32)
        expert = l.full((), 0, l.uint32)
        found = l.full((), False, l.int1)
        work = self.EmptyWork()
        while expert < self.kNumExpertsPerRank and not found:
            lane_tokens = state.expert_metadata_[0][0]
            if self.kNumExpertsPerLane == 2:
                lane_tokens = l.where(
                    expert < 64,
                    state.expert_metadata_[0][0],
                    state.expert_metadata_[1][0],
                )
            tokens = first(group_gather(lane_tokens, expert % 64, 64))
            stage1_blocks = (tokens + self.kStage1M - 1) // self.kStage1M
            physical_blocks = (
                tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            if (
                stage1_block_base <= target_stage1_block
                and target_stage1_block < stage1_block_base + stage1_blocks
            ):
                block_in_expert = target_stage1_block - stage1_block_base
                pool_block = physical_block_base + block_in_expert * (
                    self.kStage1M // self.kSortedTokenBlock
                )
                found = l.full((), True, l.int1)
                work = Work(
                    l.full((), 0, l.uint32),
                    expert.to(l.uint32),
                    pool_block,
                    pool_block * self.kSortedTokenBlock,
                    l.minimum(self.kStage1M, tokens - block_in_expert * self.kStage1M),
                    tile,
                )
            stage1_block_base += stage1_blocks
            physical_block_base += physical_blocks
            expert += 1
        return found, work

    @device_method
    def GetStage2Work(self, state, wtid, stage2_id):
        last_tokens, last_base = self.ExpertMetadata(state, self.kNumExpertsPerRank - 1)
        total_blocks = (
            last_base
            + (last_tokens + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        )
        return self.GetWork(state, wtid, total_blocks * self.kLinear1Tiles + stage2_id)
