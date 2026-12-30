// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "fsm/base_event.h"
#include "fsm/forward_states.h"
// The D and P role grammars schedule INTO the PD parking states
// (RemotePrefilling, PrefillAwaitingResult), so the forward events name them
// in their transition signatures.
#include "fsm/pd_states.h"
#include "fsm/storage_states.h"
#include "utils.h"

namespace tokenspeed::fsm {

// Release a request's block tables if present; a request that never reached
// admission or already released its tables on a failure path carries none.
void FreeBlockTables(CacheCoordinator& coordinator, std::vector<BlockTable>& tables);

struct SchedulePrefillFirstChunkEvent : InvalidTransitionHandler<SchedulePrefillFirstChunkEvent> {
    using InvalidTransitionHandler<SchedulePrefillFirstChunkEvent>::operator();

    // `awaits_result`: a completed prefill parks in PrefillAwaitingResult
    // until its final chunk's result lands (the P role, whose remote decode
    // needs the bootstrap token that arrives with it).
    SchedulePrefillFirstChunkEvent(std::int32_t tokens_this_round,
                                   std::int32_t reserve_num_tokens_in_next_schedule_event,
                                   ReqPoolAllocator* req_pool_allocator, PrefillSource source,
                                   CacheCoordinator* coordinator, std::vector<BlockTable> block_tables,
                                   std::int32_t hit_tokens, CacheProgress cache_progress,
                                   std::vector<std::vector<CacheBlockRef>> copy_in_blocks,
                                   std::vector<BlockTransfer> load_pairs, bool awaits_result)
        : tokens_this_round_{tokens_this_round},
          reserve_num_tokens_in_next_schedule_event_{reserve_num_tokens_in_next_schedule_event},
          req_pool_allocator_{req_pool_allocator},
          source_{source},
          coordinator_{coordinator},
          block_tables_{std::move(block_tables)},
          hit_tokens_{hit_tokens},
          cache_progress_{std::move(cache_progress)},
          copy_in_blocks_{std::move(copy_in_blocks)},
          load_pairs_{std::move(load_pairs)},
          awaits_result_{awaits_result} {}

    std::variant<PrefillDone, PrefillAwaitingResult, Prefilling, RemotePrefilling> operator()(Submitted&& state);
    std::vector<BlockTransfer> TakeLoadPairs() { return std::exchange(load_pairs_, {}); }

private:
    std::int32_t tokens_this_round_{};
    std::int32_t reserve_num_tokens_in_next_schedule_event_{};
    ReqPoolAllocator* req_pool_allocator_{};
    PrefillSource source_{PrefillSource::kLocal};
    CacheCoordinator* coordinator_{};
    std::vector<BlockTable> block_tables_;
    std::int32_t hit_tokens_{0};
    CacheProgress cache_progress_;
    std::vector<std::vector<CacheBlockRef>> copy_in_blocks_;
    std::vector<BlockTransfer> load_pairs_;
    bool awaits_result_{false};
};

struct SchedulePrefillEvent : InvalidTransitionHandler<SchedulePrefillEvent> {
    using InvalidTransitionHandler<SchedulePrefillEvent>::operator();

    SchedulePrefillEvent(std::int32_t tokens_this_round, std::int32_t reserve_num_tokens_in_next_schedule_event,
                         bool awaits_result)
        : tokens_this_round_{tokens_this_round},
          reserve_num_tokens_in_next_schedule_event_{reserve_num_tokens_in_next_schedule_event},
          awaits_result_{awaits_result} {}

    std::variant<PrefillDone, PrefillAwaitingResult, Prefilling> operator()(Prefilling&& state);

private:
    std::int32_t tokens_this_round_{};
    std::int32_t reserve_num_tokens_in_next_schedule_event_{};
    bool awaits_result_{false};
};

struct ScheduleDecodeEvent : InvalidTransitionHandler<ScheduleDecodeEvent> {
    using InvalidTransitionHandler<ScheduleDecodeEvent>::operator();

    ScheduleDecodeEvent(std::int32_t decode_input_tokens, DecodeSlotIndex decode_slot)
        : decode_input_tokens_{decode_input_tokens}, decode_slot_{std::move(decode_slot)} {}

    Decoding operator()(PrefillDone&& state);
    Decoding operator()(PrefillAwaitingResult&& state);
    Decoding operator()(Decoding&& state);

private:
    template <typename State>
    Decoding decode(State&& state);

    std::int32_t decode_input_tokens_{};
    DecodeSlotIndex decode_slot_;
};

// The request is done. A page-holding request parks in Finishing with its
// pages: the scheduler publishes its frontier and releases them
// (ReleaseEvent) once every forward out against them has landed.
struct FinishEvent : InvalidTransitionHandler<FinishEvent> {
    using InvalidTransitionHandler<FinishEvent>::operator();

    explicit FinishEvent(CacheCoordinator* coordinator) : coordinator_{coordinator} {}

    Finishing operator()(PrefillDone&& state);
    Finishing operator()(PrefillAwaitingResult&& state);
    Finishing operator()(Decoding&& state);
    // A suspended request's image dies with the state: its Host L2 pins drop
    // (the entries stay published, now evictable), its snapshot-pool blocks
    // and blob slot return.
    Finished operator()(Retracted&& state);
    // The restore's copies are still filling the pages: nothing of the
    // frontier is on Device to publish, so the pages go straight back.
    Finished operator()(Restoring&& state);
    Finishing operator()(Finishing&& state) { return std::move(state); }
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    CacheCoordinator* coordinator_{};
};

// A Finishing request with no forward in flight: its frontier was published;
// its pages return to the pool.
struct ReleaseEvent : InvalidTransitionHandler<ReleaseEvent> {
    using InvalidTransitionHandler<ReleaseEvent>::operator();

    explicit ReleaseEvent(CacheCoordinator* coordinator) : coordinator_{coordinator} {}

    Finished operator()(Finishing&& state);

private:
    CacheCoordinator* coordinator_{};
};

// Cancellation cannot recycle a row or execution permit while a queued
// forward can still write it. Finishing carries the resources until results
// land, with publication disabled for the cancelled request.
struct AbortInFlightEvent : InvalidTransitionHandler<AbortInFlightEvent> {
    using InvalidTransitionHandler<AbortInFlightEvent>::operator();

    template <typename State>
        requires HoldsForwardResources<std::remove_cvref_t<State>>
    Finishing operator()(State&& state) {
        return Finishing{std::move(state.resources), /*publish_completed_pages=*/false};
    }
};

struct AbortEvent : InvalidTransitionHandler<AbortEvent> {
    using InvalidTransitionHandler<AbortEvent>::operator();

    explicit AbortEvent(CacheCoordinator* coordinator) : coordinator_{coordinator} {}

    // A pre-admission state's L3 lease -- on the operation it waits for, or
    // on its Ready data -- goes with it.
    Finished operator()(Bootstrapping&&);
    Finished operator()(Submitted&&);
    Finished operator()(Prefetching&&);
    // A lookup alone holds no source pages at the holder.
    Finished operator()(PeerLooking&&) { return Finished{}; }
    // The op in flight keeps the Host blocks until its ACK; only the
    // request's own pins drop here.
    Finished operator()(Prefilling&& state);
    Finished operator()(RemotePrefilling&& state);
    Finished operator()(PrefillDone&& state);
    Finished operator()(PrefillAwaitingResult&& state);
    Finished operator()(PrefillAwaitingDestination&& state);
    Finished operator()(Decoding&& state);
    Finished operator()(Retracted&& state);
    Finished operator()(Restoring&& state);
    // Nothing of an aborted request is published, finished or not.
    Finished operator()(Finishing&& state);
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    template <typename State>
    Finished abortForward(State&& state);

    CacheCoordinator* coordinator_{};
};

// Capacity retraction: the victim's Device pages are released -- and granted
// away in this very round -- while its KV lives on in the image the caller
// took first (Host L2 pins for the published pages, snapshot-pool blocks for
// the rest). The state records exactly where the request stopped, so the
// restore continues it there: nothing is recomputed and the prefill window is
// not rebased. "Was retracted" and "never ran" stay different situations, and
// only the first escalates the readmission headroom (Request::NoteRetracted,
// called by the scheduler beside this event).
//
// `resumes_generation` is Request::HasGeneratedOutput() at retraction time: a
// victim with generated tokens a client is reading resumes ahead of one that
// had produced nothing. `image_stores` are the store ops whose ACKs make the
// image landed. PrefillAwaitingResult exists only on the P role, which never
// retracts, and RemotePrefilling is PD-pinned: neither overload exists.
struct SnapshotRetractEvent : InvalidTransitionHandler<SnapshotRetractEvent> {
    using InvalidTransitionHandler<SnapshotRetractEvent>::operator();

    SnapshotRetractEvent(CacheCoordinator* coordinator, std::int64_t epoch, bool resumes_generation,
                         RetractionImage image, std::vector<std::int32_t> kv_event_tails,
                         std::shared_ptr<SnapshotSlotIndex> blob_slot, std::vector<StoreWait> image_stores)
        : coordinator_{coordinator},
          epoch_{epoch},
          resumes_generation_{resumes_generation},
          image_{std::move(image)},
          kv_event_tails_{std::move(kv_event_tails)},
          blob_slot_{std::move(blob_slot)},
          image_stores_{std::move(image_stores)} {}

    // Source-pinned async retraction: the caller already moved the victim's
    // ReqPoolIndex into TierTransferManager and passes the captured slot
    // identity explicitly.
    SnapshotRetractEvent(CacheCoordinator* coordinator, std::int64_t epoch, bool resumes_generation,
                         RetractionImage image, std::vector<std::int32_t> kv_event_tails,
                         std::shared_ptr<SnapshotSlotIndex> blob_slot, std::vector<StoreWait> image_stores,
                         std::int32_t previous_slot, std::uint64_t previous_slot_generation)
        : coordinator_{coordinator},
          epoch_{epoch},
          resumes_generation_{resumes_generation},
          image_{std::move(image)},
          kv_event_tails_{std::move(kv_event_tails)},
          blob_slot_{std::move(blob_slot)},
          image_stores_{std::move(image_stores)},
          captured_slot_{std::pair{previous_slot, previous_slot_generation}} {}

    Retracted operator()(Prefilling&& state);
    Retracted operator()(PrefillDone&& state);
    Retracted operator()(Decoding&& state);

private:
    template <typename State>
    Retracted retract(State&& state, ResumeShape shape);

    CacheCoordinator* coordinator_{};
    std::int64_t epoch_{0};
    bool resumes_generation_{false};
    RetractionImage image_;
    std::vector<std::int32_t> kv_event_tails_;
    std::shared_ptr<SnapshotSlotIndex> blob_slot_;
    std::vector<StoreWait> image_stores_;
    std::optional<std::pair<std::int32_t, std::uint64_t>> captured_slot_;
};

// The restore was admitted: fresh Device pages for the whole image (the
// scheduler ran CacheCoordinator::Restore). Mirrors
// SchedulePrefillFirstChunkEvent but returns no forward operation: the plan
// carries a SnapshotRestore cache op, and nothing is schedulable until its
// ACK. The request-pool row stays with that op until then (see Restoring).
// Nothing is out against the pages yet.
// copy_in_blocks are the copy-in blocks the restore reserved for the resumed
// request's prompt end (ForwardResources::copy_in_blocks), empty when it
// resumes decoding.
struct ScheduleRestoreEvent : InvalidTransitionHandler<ScheduleRestoreEvent> {
    using InvalidTransitionHandler<ScheduleRestoreEvent>::operator();

    ScheduleRestoreEvent(CacheCoordinator* coordinator, std::vector<BlockTable> block_tables,
                         std::vector<std::vector<CacheBlockRef>> copy_in_blocks, std::uint32_t restore_op)
        : coordinator_{coordinator},
          block_tables_{std::move(block_tables)},
          copy_in_blocks_{std::move(copy_in_blocks)},
          restore_op_{restore_op} {}

    Restoring operator()(Retracted&& state);

private:
    CacheCoordinator* coordinator_{};
    std::vector<BlockTable> block_tables_;
    std::vector<std::vector<CacheBlockRef>> copy_in_blocks_;
    std::uint32_t restore_op_{0};
};

// The restore's copies landed: the request continues in the state it left,
// with the same token count, window and reserve, in the request-pool row the
// op imported its slot-state blob into (handed over from the op's ticket).
// The image dies here -- Host L2 pins drop, snapshot-pool blocks and the blob
// slot return.
struct RestoreDoneEvent : InvalidTransitionHandler<RestoreDoneEvent> {
    using InvalidTransitionHandler<RestoreDoneEvent>::operator();

    RestoreDoneEvent(ReqPoolIndex req_pool_index, DecodeSlotIndex decode_slot)
        : req_pool_index_{std::move(req_pool_index)}, decode_slot_{std::move(decode_slot)} {}

    std::variant<Prefilling, PrefillDone, Decoding> operator()(Restoring&& state);

private:
    ReqPoolIndex req_pool_index_;
    DecodeSlotIndex decode_slot_;
};

struct UpdateReserveNumTokensEvent : InvalidTransitionHandler<UpdateReserveNumTokensEvent> {
    using InvalidTransitionHandler<UpdateReserveNumTokensEvent>::operator();

    explicit UpdateReserveNumTokensEvent(std::int32_t value) : value_{value} {}

    Decoding operator()(Decoding&& state) {
        state.SetReserveNumTokensInNextScheduleEvent(value_);
        return std::move(state);
    }
    PdTransferring operator()(PdTransferring&& state) { return std::move(state); }
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    std::int32_t value_{};
};

struct ExtendResultEvent : InvalidTransitionHandler<ExtendResultEvent> {
    using InvalidTransitionHandler<ExtendResultEvent>::operator();

    // `await_destination`: a P prompt whose Decode destination is not
    // allocated yet parks in PrefillAwaitingDestination once its last token
    // is real, instead of becoming PrefillDone.
    ExtendResultEvent(std::vector<std::int32_t> result_tokens, bool await_destination)
        : result_tokens_{std::move(result_tokens)}, await_destination_{await_destination} {}

    template <typename State>
        requires CanExtendTokenContainer<State>
    std::remove_cvref_t<State> operator()(State&& state) {
        state.ExtendResultTokens(result_tokens_);
        return std::forward<State>(state);
    }

    // Only the FINAL chunk's result carries a token (an intermediate chunk
    // reports back empty -- see the Prefilling overload below), and under
    // the PP chunk pipeline older intermediate results may still be landing
    // after the final chunk was scheduled. So an empty arrival keeps
    // waiting, and the token-bearing one is the result this state was
    // waiting FOR: the prompt's last token is now real, so the request
    // becomes schedulable (P: its remote decode can carry the bootstrap
    // token).
    std::variant<PrefillDone, PrefillAwaitingResult, PrefillAwaitingDestination> operator()(
        PrefillAwaitingResult&& state) {
        if (result_tokens_.empty()) {
            return std::move(state);
        }
        state.ExtendResultTokens(result_tokens_);
        if (await_destination_) {
            return PrefillAwaitingDestination{std::move(state.resources), state.window,
                                              state.ReserveNumTokensInNextScheduleEvent()};
        }
        // Older intermediate chunk results may still be landing on these
        // pages (see above): the bundle, in-flight count included, moves on.
        return PrefillDone{std::move(state.resources), state.window, state.ReserveNumTokensInNextScheduleEvent()};
    }

    // An intermediate chunk produces no token -- its result is KV written
    // into pages this request owns. The event still arrives (empty), because
    // the arrival is the point: it is what clears the in-flight count that
    // keeps the chunk's pages safe from retraction.
    Prefilling operator()(Prefilling&& state) {
        _assert(result_tokens_.empty(), "ExtendResultEvent: an intermediate prefill chunk produces no tokens");
        return std::move(state);
    }
    RemotePrefilling operator()(RemotePrefilling&& state) { return std::move(state); }
    // A forward that was out when the request ended lands: nothing reads it.
    PdTransferring operator()(PdTransferring&& state) { return std::move(state); }

    Finished operator()(Finished&& state) { return std::move(state); }

private:
    std::vector<std::int32_t> result_tokens_;
    bool await_destination_;
};

}  // namespace tokenspeed::fsm
