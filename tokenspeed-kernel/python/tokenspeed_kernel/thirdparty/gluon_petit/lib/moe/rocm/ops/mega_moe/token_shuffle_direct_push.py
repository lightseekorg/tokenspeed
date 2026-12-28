"""Compact planner and source-push dispatch in CTA arrival order."""

from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    lds_load,
    lds_load_masked,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    compiler_memory_barrier,
    complete_scoped_vmem,
    system_fence_acquire,
    wait_tensor_signal,
    wait_xgpu_signal_relaxed,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.memory_ops import MakeBufferResource
from lib.moe.rocm.ops.mega_moe.token_shuffle_common import TokenShuffleCommon
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import (
    atomic_add,
    atomic_or,
    group_gather,
    load_words,
    low_bits,
    prevent_loop_unroll,
    store_words,
)
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import tl


class Shm(NamedTuple):
    expert_count: object
    source_count: object
    entry: object
    payload_plan: object


class DirectPushState(NamedTuple):
    num_tokens_: object
    workspace_: object
    shm_: object
    current_epoch_: object
    input_tokens_: object
    input_topk_ids_: object
    input_topk_weights_: object


class DirectPushTokenShuffle(DeviceTemplate):
    def __init__(self, Config, kExternalInputs):
        self._key = (Config.cache_key, kExternalInputs)
        self.Workspace, self.Common = MegaMoEWorkspace(Config), TokenShuffleCommon(
            Config
        )
        self.kExternalInputs = kExternalInputs
        self.kNumSMs, self.kThreads, self.kTopK = (
            Config.kNumSMs,
            Config.kThreads,
            Config.kTopK,
        )
        self.kNumExperts, self.kNumRanks = Config.kNumExperts, Config.kNumRanks
        self.kExpertsPerRank = self.kNumExperts // self.kNumRanks
        self.kExpertTiles = (self.kExpertsPerRank + self.kThreads - 1) // self.kThreads
        self.kMaxTokens, self.kSortedTokenBlock = Config.kMaxTokensPerRank, 32
        self.kInputTokenBytes = Config.kInputTokenBytes
        self.kRowVecs, self.kWorkShards, self.kProducerBlocks = (
            self.kInputTokenBytes // 16,
            8,
            Config.kProducerBlocks,
        )
        self.kPeerCoherent = self.kDeviceStore = BufferResource.kSC1Bit
        self.kSystemStore = BufferResource.kSC0Bit | BufferResource.kSC1Bit
        self.kShmWords = self.kNumExperts * 2 + 4
        assert 0 < self.kTopK <= 64 and self.kNumRanks in (2, 4, 8)
        assert self.kNumExperts % self.kNumRanks == 0 and self.kThreads % 64 == 0
        assert (
            self.kProducerBlocks % self.kNumRanks == 0
            and self.kInputTokenBytes % 16 == 0
        )
        assert self.kNumSMs > self.kProducerBlocks

    @device_method
    def Construct(
        self,
        num_tokens,
        workspace,
        shm,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
    ):
        null = l.full((), 0, l.uint64).to(l.pointer_type(l.uint8))
        tokens = MakeBufferResource(null, 0)
        ids = MakeBufferResource(null, 0)
        weights = MakeBufferResource(null, 0)
        if self.kExternalInputs:
            tokens = MakeBufferResource(
                input_tokens, num_tokens * self.kInputTokenBytes
            )
            ids = MakeBufferResource(input_topk_ids, num_tokens * self.kTopK * 4)
            weights = MakeBufferResource(
                input_topk_weights, num_tokens * self.kTopK * 4
            )
        return DirectPushState(
            num_tokens,
            workspace,
            Shm(
                shm,
                shm + self.kNumExperts,
                (shm + 2 * self.kNumExperts).to(l.pointer_type(l.uint64)),
                shm + 2 * self.kNumExperts + 2,
            ),
            l.full((), 0, l.uint32),
            tokens,
            ids,
            weights,
        )

    @device_method
    def Run(self, state, block, tid, wid, wtid):
        # The first resident CTA must be able to plan even if block 0 has
        # not started. Pack the arrival count (low) and prior epoch (high)
        # into the first two aligned entry words. Relaxed GPU atomics only
        # assign tickets here. The epoch gate publishes the plan separately.
        offset = self.Workspace.DirectPushEntryCountOffset(state.workspace_.rank_id_, 0)
        counter = (state.workspace_.base_ + offset).to(l.pointer_type(l.uint64))
        # Broadcast through the reserved LDS slot. A scalar Gluon atomic
        # would allocate compiler scratch alongside the raw LDS workspace.
        zeros = l.full(tid.shape, 0, l.uint32, tid.type.layout)
        entry = l.atomic_add(
            counter + zeros,
            l.full((), 1, l.uint64),
            mask=tid == 0,
            sem="relaxed",
            scope="gpu",
        )
        lds_store_masked(state.shm_.entry + zeros, entry, tid == 0)
        l.barrier()
        ticket = lds_load(state.shm_.entry)
        arrival = ticket.to(l.uint32)
        epoch = ((ticket >> 32) + 1).to(l.uint32)
        # All CTAs have their tickets by the last arrival. Launches sharing a
        # workspace are ordered, so only this CTA advances the epoch for reuse.
        if arrival == l.num_programs(0) - 1:
            l.atomic_xchg(
                counter + zeros,
                epoch.to(l.uint64) << 32,
                mask=tid == 0,
                sem="relaxed",
                scope="gpu",
            )
        state = DirectPushState(
            state.num_tokens_,
            state.workspace_,
            state.shm_,
            epoch,
            state.input_tokens_,
            state.input_topk_ids_,
            state.input_topk_weights_,
        )
        parity, expected = epoch & 1, self.Expected(epoch)
        if arrival == 0:
            self.AdmitLaunch(state, tid, epoch)
            self.PopulateSendCounters(state, tid, parity, expected)
            self.BuildDestinationPlan(state, tid, parity, expected)
        else:
            self.WaitForOwnerAdmission(state, epoch, tid)
        # A compute CTA can wait for a payload from any producer. Drain the
        # producer queue before taking compute work, so progress never needs
        # a particular producer CTA to become resident.
        slot = self.NextProducer(state, tid)
        while slot < self.kProducerBlocks:
            self.PushPayload(
                state,
                slot,
                tid,
                wid,
                wtid,
                parity,
                expected,
                self.kProducerBlocks,
            )
            slot = self.NextProducer(state, tid)
        return state, epoch

    @device_method
    def NextProducer(self, state, tid):
        # BuildDestinationPlan resets both sets of work heads before opening
        # the gate. Set zero holds the compute tickets.
        slot = atomic_add(
            state.workspace_.local_,
            self.Workspace.DirectPushWorkHeadOffset(0, 1),
            0,
            1,
            BufferResource.kAtomicScopeAgent,
            tid == 0,
        )
        lds_store_masked(
            state.shm_.payload_plan + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            slot,
            tid == 0,
        )
        l.barrier()
        return lds_load(state.shm_.payload_plan)

    @device_method
    def LoadLocalNumTokens(self, state, lane):
        routes = l.full((), 0, l.uint32)
        parity = state.current_epoch_ & 1
        for expert in range(lane, self.kNumExperts, 64):
            routes += BufferResource.LoadU32(
                state.workspace_.local_,
                self.Workspace.SendCounterOffset(expert) + parity * 4,
                0,
                BufferResource.kNone,
            )
        # HIP __reduce_add_sync on a full wave uses the same shuffle reduction.
        for step in l.static_range(6):
            routes += group_gather(routes, lane ^ (1 << step), 64)
        return routes // self.kTopK

    @device_method
    def ResetRoutingCounters(self, state, sm_id, tid):
        self.Common.ResetRoutingCounters(state.workspace_, sm_id, tid)

    @device_method
    def WaitForExpertPayload(self, state, local_expert, epoch, tid):
        if tid == 0:
            pool_block = l.full((), 0, l.uint32)
            for expert in range(local_expert + 1):
                rows = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RecvSumCounterOffset(expert),
                    0,
                    BufferResource.kSC1Bit,
                )
                if expert == local_expert:
                    self.WaitForPayloadBlocks(state, pool_block, rows)
                pool_block += (
                    rows + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
        l.barrier()
        system_fence_acquire()
        l.barrier()

    @device_method
    def WaitForLocalPlan(self, state, epoch, tid):
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                state.workspace_.rank_id_, epoch & 1, state.workspace_.rank_id_
            ),
            self.Expected(epoch).to(l.int32),
        )
        l.barrier()

    @device_method
    def WaitForAllPayloads(self, state, epoch, tid):
        if tid == 0:
            pool_block = l.full((), 0, l.uint32)
            for expert in range(self.kExpertsPerRank):
                rows = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RecvSumCounterOffset(expert),
                    0,
                    BufferResource.kSC1Bit,
                )
                self.WaitForPayloadBlocks(state, pool_block, rows)
                pool_block += (
                    rows + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
        l.barrier()
        system_fence_acquire()

    @device_method
    def WaitForPayloadBlocks(self, state, pool_block, rows):
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, state.workspace_.rank_id_
        )
        blocks = (rows + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        for block in range(blocks):
            block_rows = l.minimum(
                self.kSortedTokenBlock, rows - block * self.kSortedTokenBlock
            )
            ready_mask = low_bits(block_rows)
            observed = l.full((), 0, l.uint32)
            pending = l.full((), True, l.int1)
            while pending:
                observed = BufferResource.LoadU32(
                    arrival_masks,
                    (pool_block + block) * 4,
                    0,
                    BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                )
                pending = (observed & ready_mask) != ready_mask
                if pending:
                    _native_call("s.sleep.1", "void", (), (), False)

    @device_method
    def Expected(self, epoch):
        # The parity signals wrap modulo 2^32, just like the launch epoch.
        return (((epoch.to(l.uint64) + 1) // 2) * self.kNumRanks).to(l.uint32)

    @device_method
    def StoreParityValue(
        self, resource, offset, parity, value, kStoreScope: l.constexpr
    ):
        BufferResource.StoreU32(resource, offset, parity * 4, value, kStoreScope)

    @device_method
    def LoadParityValue(self, resource, offset, parity):
        return BufferResource.LoadU32(resource, offset, parity * 4, self.kPeerCoherent)

    @device_method
    def AdmitLaunch(self, state, tid, epoch):
        peer = (state.workspace_.rank_id_ + tid) % self.kNumRanks
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushLaunchReadyOffset(peer, state.workspace_.rank_id_),
            0,
            epoch,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )
        wait_tensor_signal(
            state.workspace_.control_,
            self.Workspace.DirectPushLaunchReadyOffset(state.workspace_.rank_id_, peer),
            epoch,
            tid < self.kNumRanks,
            True,
        )
        l.barrier()

    @device_method
    def WaitForOwnerAdmission(self, state, epoch, tid):
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushEpochGateOffset(state.workspace_.rank_id_),
            epoch.to(l.int32),
        )
        l.barrier()

    @device_method
    def CopyPayloadRow(
        self, state, destination, first_row, row, route, vec_lane, vec_stride, active
    ):
        """Copy a tile of rows using one CTA-uniform buffer descriptor."""
        pool_index = first_row + row
        header_owner = active & (vec_lane == 0)
        source_token = route // self.kTopK
        source_row = (
            self.Workspace.InputTokensOffset() + source_token * self.kInputTokenBytes
        )
        destination_row = self.Workspace.L1TokenRows(
            state.workspace_, destination, first_row, self.kThreads // vec_stride
        )
        for vec_base in range(0, self.kRowVecs, vec_stride):
            vec = vec_base + vec_lane
            valid = active & (vec < self.kRowVecs)
            if self.kExternalInputs:
                value = load_words(
                    state.input_tokens_,
                    source_token * self.kInputTokenBytes + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    valid,
                )
            else:
                value = load_words(
                    state.workspace_.local_,
                    source_row + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    valid,
                )
            store_words(
                destination_row,
                row * self.kInputTokenBytes + vec * 16,
                0,
                value,
                4,
                self.kSystemStore,
                valid,
            )
        if self.kExternalInputs:
            weight = load_words(
                state.input_topk_weights_,
                route * 4,
                0,
                1,
                BufferResource.kNone,
                header_owner,
            )
        else:
            weight = load_words(
                state.workspace_.local_,
                self.Workspace.InputTokenTopKExpertWeightOffset() + route * 4,
                0,
                1,
                BufferResource.kNone,
                header_owner,
            )
        store_words(
            self.Workspace.L1TokenWeights(state.workspace_, destination),
            pool_index * 4,
            0,
            weight,
            1,
            self.kSystemStore,
            header_owner,
        )
        store_words(
            self.Workspace.TokenMetadata(state.workspace_, destination),
            pool_index * 8,
            0,
            (route, state.workspace_.rank_id_),
            2,
            self.kSystemStore,
            header_owner,
        )

    @device_method
    def PopulateSendCounters(self, state, tid, parity, expected):
        self.Common.ClearExpertCounts(state.shm_.expert_count, tid)
        # The previous count is already a unique per-expert ordinal.
        # Record the route now, before the planner opens the epoch gate.
        route_count = state.num_tokens_ * self.kTopK
        for route_base in range(0, route_count, self.kThreads):
            route = route_base + tid
            expert = self.LoadInputExpert(state, route)
            valid = (route < route_count) & (expert < self.kNumExperts)
            ordinal = _native_call(
                "when:memory.atomic.add.i32",
                "i32",
                ("p3", "i32", "i1"),
                (state.shm_.expert_count + expert, 1, valid),
                False,
            )
            store_words(
                state.workspace_.local_,
                self.Workspace.RouteIndexOffset(
                    expert // self.kExpertsPerRank,
                    expert % self.kExpertsPerRank,
                    ordinal,
                ),
                0,
                route,
                1,
                self.kDeviceStore,
                valid,
            )
        l.barrier()
        for i in l.static_range(
            (self.kNumExperts + self.kThreads - 1) // self.kThreads
        ):
            expert = tid + i * self.kThreads
            valid = expert < self.kNumExperts
            count = lds_load_masked(state.shm_.expert_count + expert, valid)
            store_words(
                state.workspace_.local_,
                self.Workspace.SendCounterOffset(expert),
                parity * 4,
                count,
                1,
                self.kDeviceStore,
                valid,
            )
            # Each buffer descriptor has a single destination for the entire
            # CTA. Mask out experts belonging to the other destinations.
            first_expert = i * self.kThreads
            last_expert = min(first_expert + self.kThreads, self.kNumExperts) - 1
            for destination in range(
                first_expert // self.kExpertsPerRank,
                last_expert // self.kExpertsPerRank + 1,
            ):
                store_words(
                    self.Workspace.RecvCounters(state.workspace_, destination),
                    self.Workspace.RecvCounterOffset(
                        state.workspace_.rank_id_, expert % self.kExpertsPerRank
                    ),
                    parity * 4,
                    count,
                    1,
                    self.kSystemStore,
                    valid & (expert // self.kExpertsPerRank == destination),
                )
        complete_scoped_vmem()
        l.barrier()
        destination = (state.workspace_.rank_id_ + tid) % self.kNumRanks
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushCountDoneOffset(
                destination, parity, state.workspace_.rank_id_
            ),
            0,
            expected,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )

    @device_method
    def BuildDestinationPlan(self, state, tid, parity, expected):
        work_head_base = self.Workspace.DirectPushWorkHeadOffset(0, 0)
        work_head_stride = (
            self.Workspace.DirectPushWorkHeadOffset(1, 0) - work_head_base
        )
        work_heads = BufferResource.WithOffset(state.workspace_.local_, work_head_base)
        work_heads = BufferResource.WithRange(
            work_heads, 2 * self.kWorkShards * work_head_stride
        )
        BufferResource.StoreU32(
            work_heads, tid * work_head_stride, 0, 0, self.kDeviceStore
        )
        # All waves execute both phases. Scalar branches and loop bounds
        # must be uniform even when debug checks introduce CTA barriers.
        wait_tensor_signal(
            state.workspace_.control_,
            self.Workspace.DirectPushCountDoneOffset(
                state.workspace_.rank_id_, parity, tid
            ),
            expected.to(l.int32),
            tid < self.kNumRanks,
            False,
        )
        compiler_memory_barrier()
        recv_counters = self.Workspace.RecvCounters(
            state.workspace_, state.workspace_.rank_id_
        )
        pool_rows = l.full((), 0, l.uint32)
        for i in l.static_range(self.kExpertTiles):
            plan_expert = i * self.kThreads + tid
            plan_valid = plan_expert < self.kExpertsPerRank
            total = l.full(tid.shape, 0, l.uint32, tid.type.layout)
            # At most eight ranks. Keep each exclusive source prefix in
            # registers until the padded pool base is known.
            source_prefixes = ()
            for source in l.static_range(self.kNumRanks):
                count = load_words(
                    recv_counters,
                    self.Workspace.RecvCounterOffset(source, plan_expert),
                    parity * 4,
                    1,
                    self.kPeerCoherent,
                    plan_valid,
                )
                source_prefixes += (total,)
                total += count
            padded = l.where(plan_valid, (total + 31) // 32 * 32, 0)
            inclusive = l.cumsum(padded, 0)
            pool_base = pool_rows + inclusive - padded
            store_words(
                state.workspace_.local_,
                self.Workspace.RecvSumCounterOffset(plan_expert),
                0,
                (total, self.kNumSMs * self.kNumRanks),
                2,
                self.kDeviceStore,
                plan_valid,
            )
            for source in l.static_range(self.kNumRanks):
                store_words(
                    state.workspace_.control_,
                    self.Workspace.DirectPushPlanBaseOffset(
                        source, state.workspace_.rank_id_, plan_expert
                    ),
                    parity * 4,
                    pool_base + source_prefixes[source],
                    1,
                    self.kSystemStore,
                    plan_valid,
                )
            pool_rows += l.max(inclusive, 0)
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, state.workspace_.rank_id_
        )
        for block_base in range(0, pool_rows // self.kSortedTokenBlock, self.kThreads):
            block = block_base + tid
            plan_valid = block < pool_rows // self.kSortedTokenBlock
            store_words(
                arrival_masks,
                block * 4,
                0,
                0,
                1,
                self.kDeviceStore,
                plan_valid,
            )
            store_words(
                state.workspace_.local_,
                self.Workspace.L2ArrivalMaskOffset(block),
                0,
                0,
                1,
                self.kDeviceStore,
                plan_valid,
            )
        complete_scoped_vmem()
        l.barrier()
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                tid, parity, state.workspace_.rank_id_
            ),
            0,
            expected,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushEpochGateOffset(state.workspace_.rank_id_),
            0,
            state.current_epoch_,
            1,
            self.kSystemStore,
            tid == 0,
        )
        l.barrier()

    @device_method
    def PushPayload(
        self,
        state,
        producer_slot,
        tid,
        wid,
        wtid,
        parity,
        expected,
        kDispatchBlocks: l.constexpr,
    ):
        destination = producer_slot % self.kNumRanks
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                state.workspace_.rank_id_, parity, destination
            ),
            expected.to(l.int32),
        )
        l.barrier()
        if kDispatchBlocks == 56 and kDispatchBlocks >= self.kNumRanks:
            kProducersPerDestination: l.constexpr = kDispatchBlocks // self.kNumRanks
            destination_producer = producer_slot // self.kNumRanks
            for i in l.static_range(self.kExpertTiles):
                local_expert = i * self.kThreads + tid
                valid = local_expert < self.kExpertsPerRank
                expert = destination * self.kExpertsPerRank + local_expert
                count = load_words(
                    state.workspace_.local_,
                    self.Workspace.SendCounterOffset(expert),
                    parity * 4,
                    1,
                    self.kPeerCoherent,
                    valid,
                )
                base = load_words(
                    state.workspace_.control_,
                    self.Workspace.DirectPushPlanBaseOffset(
                        state.workspace_.rank_id_, destination, local_expert
                    ),
                    parity * 4,
                    1,
                    self.kPeerCoherent,
                    valid,
                )
                lds_store_masked(state.shm_.expert_count + local_expert, count, valid)
                lds_store_masked(state.shm_.source_count + local_expert, base, valid)
            l.barrier()
            for local_expert in range(self.kExpertsPerRank):
                plan = (
                    lds_load(state.shm_.expert_count + local_expert),
                    lds_load(state.shm_.source_count + local_expert),
                )
                workers = l.where(plan[0] >= 64, kProducersPerDestination, 1).to(
                    l.uint32
                )
                primary = local_expert % kProducersPerDestination
                active = l.where(
                    workers == 1,
                    destination_producer == primary,
                    destination_producer < workers,
                )
                if active:
                    worker = l.where(workers == 1, 0, destination_producer)
                    begin, end = (
                        plan[0] * worker // workers,
                        plan[0] * (worker + 1) // workers,
                    )
                    self.CopyPayloadRows(
                        state,
                        destination,
                        local_expert,
                        plan[1],
                        begin,
                        end,
                        tid,
                        wid,
                        wtid,
                    )
            return

        for task_index in range(producer_slot, self.kNumExperts, kDispatchBlocks):
            fallback_local_expert = task_index // self.kNumRanks
            plan = self.LoadPayloadPlan(
                state, destination, fallback_local_expert, parity, tid
            )
            self.CopyPayloadRows(
                state,
                destination,
                fallback_local_expert,
                plan[1],
                0,
                plan[0],
                tid,
                wid,
                wtid,
            )

    @device_method
    def LoadPayloadPlan(self, state, destination, local_expert, parity, tid):
        expert = destination * self.kExpertsPerRank + local_expert
        plan0 = self.LoadParityValue(
            state.workspace_.local_, self.Workspace.SendCounterOffset(expert), parity
        )
        plan1 = self.LoadParityValue(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanBaseOffset(
                state.workspace_.rank_id_, destination, local_expert
            ),
            parity,
        )
        return plan0, plan1

    @device_method
    def CopyPayloadRows(
        self,
        state,
        destination,
        local_expert,
        pool_base,
        ordinal_begin,
        ordinal_end,
        tid,
        wid,
        wtid,
    ):
        rows = ordinal_end - ordinal_begin
        if rows >= self.kThreads // 64 * 2:
            # Traverse a CTA tile at a time. Only data indices and masks vary
            # between waves, including the last partially populated tile.
            for start in range(ordinal_begin, ordinal_end, self.kThreads // 64):
                ordinal = start + wid
                active = ordinal < ordinal_end
                route = load_words(
                    state.workspace_.local_,
                    self.Workspace.RouteIndexOffset(destination, local_expert, ordinal),
                    0,
                    1,
                    self.kPeerCoherent,
                    active,
                )
                self.CopyPayloadRow(
                    state, destination, pool_base + start, wid, route, wtid, 64, active
                )
        else:
            for ordinal in range(ordinal_begin, ordinal_end):
                route = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RouteIndexOffset(destination, local_expert, ordinal),
                    0,
                    self.kPeerCoherent,
                )
                self.CopyPayloadRow(
                    state,
                    destination,
                    pool_base + ordinal,
                    0,
                    route,
                    tid,
                    self.kThreads,
                    True,
                )
        complete_scoped_vmem()
        l.barrier()
        first, end = pool_base + ordinal_begin, pool_base + ordinal_end
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, destination
        )
        for pool_block in tl.range(
            first // self.kSortedTokenBlock,
            (end + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock,
            loop_unroll_factor=1,
        ):
            prevent_loop_unroll()
            block_first = pool_block * self.kSortedTokenBlock
            lo = l.maximum(first, block_first) - block_first
            block_end = block_first + self.kSortedTokenBlock
            hi = l.where(end < block_end, end - block_first, self.kSortedTokenBlock)
            high_mask = low_bits(hi)
            low_mask = low_bits(lo)
            atomic_or(
                arrival_masks,
                pool_block * 4,
                0,
                high_mask & ~low_mask,
                BufferResource.kAtomicScopeSystem,
                tid == 0,
            )
        l.barrier()

    @device_method
    def LoadInputExpert(self, state, route):
        if self.kExternalInputs:
            return BufferResource.LoadU32(
                state.input_topk_ids_, route * 4, 0, BufferResource.kNone
            )
        else:
            return BufferResource.LoadU32(
                state.workspace_.local_,
                self.Workspace.InputTokenTopKExpertIDOffset() + route * 4,
                0,
                BufferResource.kNone,
            )
