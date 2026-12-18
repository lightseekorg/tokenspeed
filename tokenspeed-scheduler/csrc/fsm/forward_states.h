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
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/tier/storage_lease.h"
#include "core/live_registry.h"
#include "core/token_container.h"
#include "resource/allocator/req_pool_allocator.h"
#include "cache/tier/peer.h"
#include "core/request_spec.h"
#include "utils.h"

namespace tokenspeed::fsm {

// Who fills a first chunk's pages: this engine's forward, the PD peer's
// prefill (the D role), or another replica's cache (a peer prefix landing).
enum class PrefillSource { kLocal, kRemote };

// A scheduling attempt advances this in place and StagedCacheProgress
// (scheduler/operations/progress.h) undoes the advance when the attempt
// fails: a field an attempt changes must be restored there.
struct MaterializedCheckpoint {
    std::int32_t tokens;
    std::int32_t computed_tokens;
    std::vector<CacheBlockRef> blocks;
    std::shared_ptr<CheckpointLifecycle> lifecycle;
};

// Owns a request's optional retained input-checkpoint blocks together with its
// scheduler registration when any retained block resides on Device. Move-only:
// clearing, replacing, or destroying the hold releases the blocks and drops the
// registration together.
class RetainedInputHold {
public:
    RetainedInputHold() noexcept = default;
    RetainedInputHold(std::vector<CacheBlockRef> blocks, LiveHandle device_registration) noexcept
        : blocks_{std::move(blocks)}, device_registration_{std::move(device_registration)} {
        _assert(!blocks_.empty() || !device_registration_, "an empty retained input hold must not stay registered");
    }
    RetainedInputHold(const RetainedInputHold&) = delete;
    RetainedInputHold& operator=(const RetainedInputHold&) = delete;
    RetainedInputHold(RetainedInputHold&&) noexcept = default;
    RetainedInputHold& operator=(RetainedInputHold&&) noexcept = default;
    ~RetainedInputHold() = default;

    bool empty() const noexcept { return blocks_.empty(); }
    bool HasDeviceRegistration() const noexcept { return static_cast<bool>(device_registration_); }
    std::span<CacheBlockRef> Blocks() noexcept { return blocks_; }
    std::span<const CacheBlockRef> Blocks() const noexcept { return blocks_; }
    std::vector<CacheBlockRef> TakeBlocks() noexcept {
        device_registration_.reset();
        return std::exchange(blocks_, {});
    }
    void Clear() noexcept {
        blocks_.clear();
        device_registration_.reset();
    }

private:
    std::vector<CacheBlockRef> blocks_;
    LiveHandle device_registration_;
};

struct CacheProgress {
    // One source of truth for both the next hash-chain seed and the cumulative
    // history needed to publish a resumable boundary across chunk edges.
    std::vector<std::string> prefix_hashes;
    std::uint64_t access_epoch{0};
    // The junction a chunk is cut at: the KV coverage the admission probe
    // found beyond the state checkpoint it resumed from. The chunk ending
    // there publishes its natural checkpoint where the KV is already cached,
    // so the next prompt resumes at the junction. Zero once passed or absent.
    std::int32_t junction_tokens{0};
    // The tail checkpoint the request resumed from on the Device
    // (AdmissionResult::resumed_tail_hash). The finish that
    // publishes the end state marks it superseded.
    std::optional<std::string> resumed_tail_hash;
    // The in-forward State checkpoint a scheduled forward writes
    // (SchedulerConfig::state_checkpoint_in_forward): the page boundary it
    // sits at and, per cache group, the block it is written to (null for
    // non-State groups). The request's next publication point publishes it
    // (AdvanceRequestProgress); zero tokens means none is pending.
    std::int32_t state_checkpoint_tokens{0};
    std::vector<CacheBlockRef> state_checkpoint_blocks;
    std::shared_ptr<CheckpointLifecycle> checkpoint_lifecycle;
    std::optional<MaterializedCheckpoint> TakeMaterializedCheckpoint(std::int32_t computed_tokens) {
        if (state_checkpoint_tokens == 0 || computed_tokens < state_checkpoint_tokens) return std::nullopt;
        if (checkpoint_lifecycle) checkpoint_lifecycle->Materialize();
        return MaterializedCheckpoint{std::exchange(state_checkpoint_tokens, 0), computed_tokens,
                                      std::exchange(state_checkpoint_blocks, {}),
                                      std::exchange(checkpoint_lifecycle, {})};
    }
    // The blocks of the checkpoint the latest publication point published,
    // held until the next one so the publication's spans stay valid; the
    // index keeps them cached, unless another request published the
    // checkpoint first and these are the request's private copies. A
    // retraction drops them once its publication is applied (a Retracted
    // request holds no Device block).
    std::vector<CacheBlockRef> published_state_checkpoint_blocks;
    std::shared_ptr<CheckpointLifecycle> published_checkpoint_lifecycle;
    // The boundary of the in-forward State checkpoint the request published
    // -- from its block, or from the live slot of a chunk that ended there --
    // zero without one. Kept after the blocks are let go: the finish reads it
    // (SchedulerConfig::demote_superseded_state_checkpoints).
    std::int32_t published_state_checkpoint_tokens{0};
    // One aligned input checkpoint and its non-replayable sliding windows.
    // Kept while the request runs: restricted State cannot publish a decode
    // frontier to replace it. Admission may release this optional hold for
    // capacity, and retraction drops it before imaging the request.
    RetainedInputHold retained_input_checkpoint;
    // The boundary the first admission resumed from (its prefix hit; zero for
    // none). Never changes after the first admission. The pre-tail State
    // checkpoint makes the prompt end dead
    // (SchedulerConfig::state_checkpoint_in_forward) only for a request that
    // resumed at or below it, which every admission of the prompt and its
    // first decode read alike (Scheduler::promptEndCheckpoint). Superseded
    // checkpoint demotion counts it at the first admission and reads it at
    // the finish (Scheduler::demoteSupersededCheckpoint). Neither reads it on
    // the D role, the only one whose first admission is a remote landing.
    std::int32_t resume_tokens{0};
    // Whether the first decode published the prompt end and rotated the
    // State slots (PublicationPoint::kOwnerContinues). Until a forward past
    // the prompt end lands, the state there sits in slot 0, and slot 1 is a
    // block no forward wrote: a finish at the prompt end, whose first decode
    // ran as a padding row, publishes slot 0 (CompletedPages::state_slot).
    bool prompt_end_rotated{false};
    // Leading contiguous full pages of prefix_hashes confirmed to be in the
    // shared L2 pool at first admission or freshly queued for it by an earlier
    // streaming publication. Maintained only with a shared L2 pool; finish
    // skips them so they are not re-queued and pinned as duplicate stores.
    std::int32_t shared_l2_covered_prefix_pages{0};

    // Copies the progress fields needed to project a publication without
    // retaining or registering the optional input-checkpoint hold.
    CacheProgress CloneForProjection() const {
        return CacheProgress{
            .prefix_hashes = prefix_hashes,
            .access_epoch = access_epoch,
            .junction_tokens = junction_tokens,
            .resumed_tail_hash = resumed_tail_hash,
            .state_checkpoint_tokens = state_checkpoint_tokens,
            .state_checkpoint_blocks = state_checkpoint_blocks,
            .checkpoint_lifecycle = checkpoint_lifecycle,
            .published_state_checkpoint_blocks = published_state_checkpoint_blocks,
            .published_checkpoint_lifecycle = published_checkpoint_lifecycle,
            .published_state_checkpoint_tokens = published_state_checkpoint_tokens,
            .retained_input_checkpoint = {},
            .resume_tokens = resume_tokens,
            .prompt_end_rotated = prompt_end_rotated,
            .shared_l2_covered_prefix_pages = shared_l2_covered_prefix_pages,
        };
    }
};

inline std::span<const std::int32_t> ComputeShiftedInputIds(const TokenContainer* token_container,
                                                            TokenContainer::Window window) {
    const std::int32_t shifted_start = window.begin + 1;
    const std::int32_t shifted_end = std::min(token_container->PrefillSize(), shifted_start + window.size);
    const std::int32_t shifted_size = std::max<std::int32_t>(0, shifted_end - shifted_start);
    if (shifted_size == 0) return {};
    return token_container->TokenSlice(TokenContainer::Window{shifted_start, shifted_size});
}

// Ready data stays charged to its storage ticket until normal admission has
// acquired the Host sources -- admission consumes the state holding the
// lease -- or this hold expires. It is not an I/O deadline.
struct StorageReadyHold {
    StorageLease lease;
    std::int64_t deadline_us;
};

// Resources shared by pre-admission states. Moving a state carries the hold
// with it, including when a PD bootstrap completes after the L3 read.
// A holder's answer to a waiting prompt's lookup: the boundary it soft-pinned
// under the lease (docs/rfcs/0004-peer-prefix-sharing.md).
struct PeerHit {
    PeerLeaseId lease;
    std::int32_t num_tokens{0};
    std::vector<std::uint8_t> checkpoint;  // Original holder answer, for an exact re-PIN.
};

// Tracks a completed peer Host landing until first admission so any loss of the
// landed prefix (full or partial reuse failure) can be attributed accurately.
struct PeerLandingOutcome {
    std::int32_t begin_tokens{0};
    std::int32_t end_tokens{0};
    bool has_tail{false};
    bool ready_hold_expired{false};
    bool cache_cleared{false};
};

// Shared L2 lookup lifecycle for a waiting prompt:
// A provisional lookup during a forward moves kNotAsked -> kAskedProvisional
// -> kProvisional if its reply arrives in time. Full Device coverage goes
// straight to kProvisional since the probe does not pin Device pages.
// Admission takes over from any of those three states, going to kAsked ->
// kSettled or directly to kSettled if the pool cannot add anything.
enum class SharedL2LookupState { kNotAsked, kAsked, kAskedProvisional, kProvisional, kSettled };

struct AdmissionResources {
    TokenContainer* token_container;
    std::int32_t prefix_granularity;
    // Last usable hit observed by a lookup or probe, for load reporting only;
    // admission always probes again.
    std::int32_t cached_prefix_tokens{0};
    bool storage_prepared{false};
    std::optional<StorageReadyHold> storage_hold;
    // The Ready hold a peer Host landing extended: the landing's hold took
    // `storage_hold`, and the prefix below it stays held for as long.
    std::optional<StorageReadyHold> storage_base_hold;
    // The request has asked its peer holder once (or has none to ask), and
    // what the holder answered.
    bool peer_prepared{false};
    // Deadline on `peer_now_us_` until which `preparePeer` defers querying the
    // peer holder while local Disk read credits are transiently busy.
    std::optional<std::int64_t> peer_disk_wait_deadline_us{std::nullopt};
    // Backoff gate when a partial Host-credit reservation retries in prepareDisk:
    // skip re-probing until held Host blocks drop below this watermark, with
    // `disk_read_retries` capping total retry attempts.
    std::optional<std::size_t> disk_retry_below_held_blocks;
    std::uint8_t disk_read_retries{0};
    std::optional<PeerHit> peer_hit;
    // Set when a peer Host landing publishes for this request; consumed at
    // first admission to classify reuse loss when hit_tokens < end_tokens.
    std::optional<PeerLandingOutcome> peer_landing;
    // Oldest prompt's bypass count, or eligible prefill rounds spent waiting,
    // according to the scheduler's short-prefill aging policy.
    std::int64_t short_prefill_age{0};
    // Fixed prompt identities for admission retries, never residency. Leaving
    // the pre-admission states releases them together with the storage hold.
    PreparedPrefixKeys prefix_keys;
    // Lookups during a forward estimate work; the next planning round
    // refreshes them before building a batch.
    // shared_l2_hit_blocks pins the proxy
    // Host entries the answer mirrored until this state goes: admission
    // consumes it (the load-back it starts holds its sources itself), or the
    // request leaves. shared_l2_kv_tokens is how far the answer said the
    // pool's KV reaches: past the hit, a junction the first chunk is cut at.
    SharedL2LookupState shared_l2_lookup_state{SharedL2LookupState::kNotAsked};
    std::vector<CacheBlockRef> shared_l2_hit_blocks;
    std::int32_t shared_l2_kv_tokens{0};
    std::int32_t shared_l2_hit_prefix_pages{0};
};

// Eligible for ordinary admission. A pending L3 dependency is Prefetching.
struct Submitted {
    Submitted(TokenContainer* token_container, std::int32_t prefix_granularity)
        : admission{token_container, prefix_granularity} {}
    explicit Submitted(AdmissionResources resources) : admission{std::move(resources)} {}
    TokenContainer* TokenContainerPtr() const { return admission.token_container; }
    std::int32_t PrefixGranularity() const { return admission.prefix_granularity; }

    AdmissionResources admission;
};

// Everything a page-holding state owns on the request's behalf: the KV
// pages, the request-pool slot, any decode permit, the prefix-cache progress
// and the count of forwards still out against those pages. Move-only, and moved as ONE
// bundle: a transition hands it whole to exactly one successor state, or
// returns the pages to the coordinator and lets the empty bundle die. There
// is no third path, and no field that a transition could forget to carry.
struct ForwardResources {
    TokenContainer* token_container{};
    std::int32_t prefix_granularity{};
    ReqPoolIndex req_pool_index;
    DecodeSlotIndex decode_slot;
    LiveCountGuard page_holder;
    std::vector<BlockTable> block_tables;
    // Per cache group, the copy-in blocks the request holds for its prompt
    // end, which its first decode publishes and keeps writing past: aligned
    // to CacheStore::CopyInSlots, each reserved by the admission that
    // allocated the block of its slot, null until then. The first decode
    // spends them (CacheCoordinator::Admit); they go with the tables, so a
    // retraction releases them and a restore reserves them again. Empty
    // when the request reserves none.
    std::vector<std::vector<CacheBlockRef>> copy_in_blocks;
    CacheProgress cache_progress;
    // Forwards scheduled for this request whose results have not come back.
    // More than one is normal under the overlap schedule, which plans the
    // next step before committing the previous one.
    //
    // It lives here, not on the states that happen to consume a result: a
    // forward is out against the PAGES, and every page-holding state has
    // this bundle. A prefill chunk produces no ExtendResult, but its result
    // still writes KV into this request's tables -- retract it mid-flight
    // and the write lands on pages someone else now owns.
    std::int32_t results_in_flight{0};
    // A model forward has already run on the request's execution slot
    // (Request::ExecutionSlot). An admission and a restore build a new
    // bundle, and the slot is acquired with it (or, for a D-role permit, at
    // the first decode, the first forward that has one), so the first
    // forward of each ownership finds this false.
    bool execution_slot_forwarded{false};

    std::int32_t RequestPoolIndex() const { return req_pool_index.valid() ? req_pool_index.slot_ : -1; }
    void TrackScheduledForward() { ++results_in_flight; }
    void ResultLanded() {
        FatalCheck(results_in_flight > 0, "a forward result landed for a request with no forward in flight");
        --results_in_flight;
    }
    void ExtendTokens(const std::vector<std::int32_t>& tokens) { token_container->Extend(tokens); }
};

template <typename State>
concept HoldsForwardResources = requires(State& state) {
    { state.resources } -> std::same_as<ForwardResources&>;
};

// A prefill window's model inputs; shared by every state that still
// describes its prompt chunk. The model input starts `window.replay` tokens
// before the window (bounded replay); progress still ends at begin + size.
inline PrefillInfo MakePrefillInfo(const ForwardResources& resources, TokenContainer::Window window) {
    _assert(window.replay >= 0 && window.replay <= window.begin, "replay must re-feed computed prompt tokens");
    const TokenContainer::Window input{.begin = window.begin - window.replay, .size = window.size + window.replay};
    return PrefillInfo{
        .input_ids = resources.token_container->TokenSlice(input),
        .shifted_input_ids = ComputeShiftedInputIds(resources.token_container, input),
        .already_scheduled_len = input.begin,
        .extend_len = input.size,
        .replay_len = window.replay,
    };
}

struct Prefilling {
    Prefilling(ForwardResources resources, TokenContainer::Window window,
               std::int32_t reserve_num_tokens_in_next_schedule_event)
        : resources{std::move(resources)},
          window{window},
          reserve_num_tokens_in_next_schedule_event_{reserve_num_tokens_in_next_schedule_event} {}

    PrefillInfo CurrentPrefillInfo() const { return MakePrefillInfo(resources, window); }
    std::int32_t ReserveNumTokensInNextScheduleEvent() const { return reserve_num_tokens_in_next_schedule_event_; }

    ForwardResources resources;
    TokenContainer::Window window{};

private:
    std::int32_t reserve_num_tokens_in_next_schedule_event_{};
};

// Set by RestoreDoneEvent on the state a restore resumes into: the device
// holds no in-flight capture for this request's next input (its forward
// history belongs to the slot it left), so the first decode after a restore
// carries the token explicitly, as a D-role bootstrap decode does. The
// ScheduleDecodeEvent that consumes it builds a fresh state without it.
struct RestoreMarker {
    bool ResumedByRestore() const { return resumed_by_restore_; }
    void MarkResumedByRestore() { resumed_by_restore_ = true; }

private:
    bool resumed_by_restore_{false};
};

struct PrefillDone : RestoreMarker {
    PrefillDone(ForwardResources resources, TokenContainer::Window window,
                std::int32_t reserve_num_tokens_in_next_schedule_event)
        : resources{std::move(resources)},
          window{window},
          reserve_num_tokens_in_next_schedule_event_{reserve_num_tokens_in_next_schedule_event} {}

    PrefillInfo CurrentPrefillInfo() const { return MakePrefillInfo(resources, window); }
    std::int32_t ReserveNumTokensInNextScheduleEvent() const { return reserve_num_tokens_in_next_schedule_event_; }
    void ExtendResultTokens(const std::vector<std::int32_t>& result_tokens) { resources.ExtendTokens(result_tokens); }

    ForwardResources resources;
    TokenContainer::Window window{};
    // Deferred decode allocation: the error about this prompt's remote
    // decode not being admitted was logged.
    bool remote_decode_failure_logged{false};

private:
    std::int32_t reserve_num_tokens_in_next_schedule_event_{};
};

struct Decoding : RestoreMarker {
    Decoding(ForwardResources resources, std::int32_t reserve_num_tokens_in_next_schedule_event)
        : resources{std::move(resources)},
          reserve_num_tokens_in_next_schedule_event_{reserve_num_tokens_in_next_schedule_event} {}

    std::int32_t ReserveNumTokensInNextScheduleEvent() const {
        _assert(reserve_num_tokens_in_next_schedule_event_ >= 0);
        return reserve_num_tokens_in_next_schedule_event_;
    }
    void SetReserveNumTokensInNextScheduleEvent(std::int32_t value) {
        reserve_num_tokens_in_next_schedule_event_ = value;
    }
    void ExtendResultTokens(const std::vector<std::int32_t>& result_tokens) { resources.ExtendTokens(result_tokens); }

    ForwardResources resources;

private:
    std::int32_t reserve_num_tokens_in_next_schedule_event_{-1};
};

// Where a retracted request resumes once its image is back on Device: the
// state it left, with what that state carried beyond its ForwardResources.
struct ResumePrefilling {
    TokenContainer::Window window{};
    std::int32_t reserve_num_tokens_in_next_schedule_event{};
};
struct ResumePrefillDone {
    TokenContainer::Window window{};
    std::int32_t reserve_num_tokens_in_next_schedule_event{};
};
struct ResumeDecoding {
    std::int32_t reserve_num_tokens_in_next_schedule_event{};
};
using ResumeShape = std::variant<ResumePrefilling, ResumePrefillDone, ResumeDecoding>;

// Suspended with its image: the request holds no Device pages and no request
// pool slot, but its KV lives on -- the published pages as pinned Host L2
// entries, everything else in the snapshot pool -- together with its cache
// progress and the exact point it stopped at, so the restore continues it
// where it was (a decoding victim decodes, a mid-prefill victim runs its next
// chunk). Nothing is recomputed and nothing is rebased.
struct Retracted {
    // Frozen before the old RAII slot is released, not reconstructed at restore.
    std::int32_t previous_slot{-1};
    std::uint64_t previous_slot_generation{0};
    std::int32_t committed_tokens{0};
    std::int32_t computed_tokens{0};
    TokenContainer* token_container{};
    std::int32_t prefix_granularity{};
    CacheProgress cache_progress;
    RetractionImage image;
    // The tails (boundaries in tokens) the image's published slots sit at,
    // from their KV-event descriptors (Scheduler::kvEventTailsOf): the
    // restore registers them again before its ACK republishes the slots.
    std::vector<std::int32_t> kv_event_tails;
    // The slot-state blob's slot in the runtime's arena. Shared with the
    // store that exports into it and, later, the restore that imports from
    // it: whichever of the state and the in-flight op lives longer keeps the
    // slot, so an abort while either copy runs cannot hand the slot to a
    // new victim before the ACK.
    std::shared_ptr<SnapshotSlotIndex> blob_slot;
    ResumeShape shape;
    // Monotonic stamp from the retraction that produced this state. The plan
    // builder derives the readmission order off the states themselves -- no
    // separate queue to keep in step with the FSM.
    std::int64_t retraction_epoch{0};
    // A victim with generated output a client is reading resumes ahead of
    // one that had produced nothing, whatever their retraction epochs say.
    bool resumes_generation{false};
    // The store ops the image waits for: the L2 leg's write-back(s) -- its
    // own and any earlier in-flight store carrying one of its keys -- and
    // the tail leg's snapshot store. A restore is issued only once every one
    // has landed: each wait expires when its op's ACK drops the op's record.
    std::vector<StoreWait> image_stores;

    TokenContainer* TokenContainerPtr() const { return token_container; }
    std::int32_t PrefixGranularity() const { return prefix_granularity; }
    std::int64_t RetractionEpoch() const { return retraction_epoch; }
    bool ResumesGeneration() const { return resumes_generation; }
    bool ImageLanded() const { return std::ranges::all_of(image_stores, &StoreWait::Landed); }
    // Whether the op's publications concern the image: its L2 slots follow
    // them (RetractionImage::FollowPublished), since an L3 prefetch of the
    // same key may have published first, leaving the ticket's block unindexed.
    bool WaitsForStore(std::uint32_t op_id) const {
        return std::ranges::find(image_stores, op_id, &StoreWait::op_id) != image_stores.end();
    }
};

// The image is being copied back into freshly allocated Device pages: the
// request holds pages again (so they count as active and are never granted
// away), but nothing is schedulable until the restore's ACK. The image stays
// alive here because the copy reads it. The request-pool row the copy imports
// the slot-state blob into is NOT in `resources` yet: the restore op owns it
// until its ACK (an abort meanwhile must not re-grant a row still being
// written), and RestoreDoneEvent installs it; `resources.req_pool_index` is
// empty here. A resumed decode's permit stays with that op too, so cancelling
// the request cannot admit another decode before the restore retires.
struct Restoring {
    ForwardResources resources;
    RetractionImage image;
    std::vector<std::int32_t> kv_event_tails;  // Retracted::kv_event_tails
    std::shared_ptr<SnapshotSlotIndex> blob_slot;
    ResumeShape shape;
    std::uint32_t restore_op{0};
};

// The request is done but its pages are not: every finish passes through
// here, whether or not a forward is still out against the pages. The
// scheduler settles it at the next plan once no result is in flight --
// publishes the frontier (the state the last landed forward wrote and the KV
// below the one unconsumed token) and releases the pages. Under the overlap
// schedule the finish lands while the next decode is dispatched; that decode's
// result still arrives and extends the tokens by what it reports (nothing
// when the device stopped the request, which keeps the frontier before the
// token the finish was decided on). Nothing is scheduled for it, and it is no
// retraction victim. Cancellation with queued forwards uses the same state
// to retain their resources, but releases them without publishing a frontier.
struct Finishing {
    Finishing(ForwardResources resources, bool publish_completed_pages)
        : resources{std::move(resources)}, publish_completed_pages{publish_completed_pages} {}

    void ExtendResultTokens(const std::vector<std::int32_t>& result_tokens) { resources.ExtendTokens(result_tokens); }

    ForwardResources resources;
    // A cancelled request waits for its forwards too, but publishes nothing.
    bool publish_completed_pages;
};

struct Finished {};

}  // namespace tokenspeed::fsm
