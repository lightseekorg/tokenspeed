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

// Retraction, restore, and readmission rare-recovery paths
// (docs/design/scheduler.md §2, §4). Kept separate from operations/forward.cpp
// so the ordinary forward-planning path reads linearly and hands over through
// narrow entries (maybeRetractForCapacity, maybeForceRetraction,
// scheduleReadmission, rankedReadmissions).

#include "scheduler/scheduler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <spdlog/spdlog.h>

#include "cache/core/cache_types.h"
#include "cache/tier/transfer.h"
#include "core/profile_span.h"
#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "scheduler/operations/admission.h"
#include "scheduler/operations/group_demands.h"
#include "scheduler/operations/progress.h"
#include "scheduler/request.h"
#include "utils.h"

namespace tokenspeed {

namespace {

// Landed images the restore phase tries per round before giving up: a large
// image that does not fit must not seal the queue while a smaller one behind
// it would, but every failed attempt is an admission-planner pass, so the
// scan is bounded.
constexpr std::int32_t kMaxRestoreAttemptsPerRound = 4;

}  // namespace

// Who gives way. Neither tier loses work any more -- a victim resumes exactly
// where it stopped -- so the cost of a retraction is only the image bytes
// (proportional to the pages held) and the client-visible interruption. An
// incomplete prefill first: no client is streaming it yet, and the mid-prompt
// prefill is usually the request that blocked on its own next page, so
// retracting it and granting its pages to a prompt that can finish is the
// shortest path out of head-of-line -- largest first, freeing the most at
// once. Then decode work, by most newly releasable blocks and fewest
// generated tokens: the needed pages with the fewest victims disturb the
// fewest clients, and among equal frees the client that has streamed least
// is interrupted. On D, this includes PrefillDone requests waiting for
// their first permit and Decoding requests; RemotePrefilling is excluded.
//
// Only candidates whose image fits the host budgets (imageShortfall) are
// ranked. When none does, the host side is out of room and the last resort
// is to abort a resident instead of imaging one: the newest retractable
// resident (the least work lost) is returned with its shortfall. Without a
// snapshot pool nothing ever fits, so a capacity block there always ends in
// that abort rather than in a wait that could deadlock once every resident
// needs a page.
//
// Exempt in both tiers, unless `ignore_exemption` is set (the empty-round
// retraction of maybeRetractForCapacity): a request whose reserve already
// covers its whole generation -- retracting it frees exactly what its
// readmission must take back, pure thrash -- and it is not aborted either: it
// completes on its own reserve and frees its pages then. Excluded by state:
// Retracted, Restoring, RemotePrefilling. Transient obstacles (a forward still
// out, a PD transfer pin) do NOT redirect the choice; the caller waits for the
// chosen victim to quiesce rather than sacrificing a worse-ranked request. The
// caller decides which residents to offer (maybeRetractForCapacity offers
// none its own round has dispatched work for).
Scheduler::VictimChoice Scheduler::chooseVictim(std::span<Request* const> candidates, bool ignore_exemption,
                                                AdmissionShortfall shortfall) const {
    ProfileSpan profile_span{"Scheduler::chooseVictim"};
    const auto retractable = [ignore_exemption](const Request& request) {
        return request.IsAnyOf<fsm::Prefilling, fsm::PrefillDone, fsm::Decoding>() &&
               (ignore_exemption || !request.ReserveCoversGeneration(kRetractionSafeSteps));
    };
    // Rank first, then probe the host fit in rank order, so the probe (which
    // hashes the candidate's completed pages) runs for as few candidates as
    // possible -- normally one.
    std::vector<Request*> ranked;
    struct DecodeCandidate {
        Request* request;
        CacheCoordinator::ReleasableCapacity capacity;
    };
    std::vector<DecodeCandidate> decodes;
    Request* newest = nullptr;
    for (Request* request : candidates) {
        if (!retractable(*request)) {
            continue;
        }
        newest = request;  // candidates arrive in submission order
        if (request->Is<fsm::Prefilling>()) {
            ranked.push_back(request);
        } else {
            decodes.push_back(
                DecodeCandidate{request, coordinator_.EstimateReleasableCapacity(request->BlockTablesRef())});
        }
    }
    std::ranges::stable_sort(ranked,
                             [](const Request* a, const Request* b) { return a->TokenSize() > b->TokenSize(); });
    const bool l1_mapped_host_only = shortfall.L1MappedHostOnly();
    const auto decode_rank = [l1_mapped_host_only](const DecodeCandidate& candidate) {
        if (l1_mapped_host_only) {
            return std::tuple<std::int32_t, std::int32_t, std::int32_t, std::string_view>{
                -candidate.capacity.l1_mapped_host_blocks,
                -candidate.capacity.shared_lcm_blocks,
                candidate.request->GeneratedTokens(),
                candidate.request->Id(),
            };
        }
        return std::tuple<std::int32_t, std::int32_t, std::int32_t, std::string_view>{
            -candidate.capacity.shared_lcm_blocks,
            -candidate.capacity.l1_mapped_host_blocks,
            candidate.request->GeneratedTokens(),
            candidate.request->Id(),
        };
    };
    std::ranges::stable_sort(decodes, [&decode_rank](const DecodeCandidate& a, const DecodeCandidate& b) {
        return decode_rank(a) < decode_rank(b);
    });
    for (const DecodeCandidate& candidate : decodes) {
        ranked.push_back(candidate.request);
    }
    VictimChoice newest_choice{.victim = newest};
    for (Request* request : ranked) {
        const std::optional<ImageShortfall> image_shortfall = imageShortfall(*request);
        if (!image_shortfall) {
            return VictimChoice{.victim = request};
        }
        if (request == newest) {
            newest_choice.shortfall = image_shortfall;
        }
    }
    return newest_choice;
}

// The first half of a retraction: hashes the prefix pages the victim
// completed since its last admission and publishes them into the Device index
// -- exactly what its next admission would have published -- then writes the
// progress back. Only what has actually been computed is published (an
// incomplete prefill has only the chunks it has been through; TokenSize()
// would publish pages that were never computed). Device-only: the pages reach
// Host through the image's L2 leg.
void Scheduler::publishCompletedPrefix(Request& victim, const StateCommitPages& live_state) {
    fsm::CacheProgress cache_progress = victim.CacheProgress();
    const std::int32_t num_computed_tokens = victim.NumComputedTokens();
    // Even without SchedulerConfig::PublishesCompletedPages: with a Host cache
    // the image's L2 leg is built from this publication. A request that
    // published nothing so far is hashed here in full.
    RequestProgress progress =
        AdvanceRequestProgress(victim, cache_progress, num_computed_tokens, coordinator_.PrefixGranularity(),
                               /*stream_completed_to_host=*/false, PublicationPoint::kFinal,
                               /*allow_state_checkpoint=*/coordinator_.CheckpointGranularity() == 1 ||
                                   (config_.role != Role::kD && num_computed_tokens <= victim.PrefillSize()),
                               /*preserve_source_blocks=*/false, /*publish_to_cache=*/true);
    if (progress.completed_pages) {
        // A publication is a KV-event mutation: its pages from
        // CacheCoordinator::FirstPublishedPage (the newly hashed decode pages
        // no admission has registered yet, and any page below them it
        // publishes under) and the tail need their token descriptors first,
        // exactly as publishCompletedPages registers before it caches.
        kv_events_.RegisterPublication(victim, cache_progress.prefix_hashes, *progress.completed_pages);
        coordinator_.CacheCompletedBlocks(victim.BlockTablesRef(), progress, cache_progress.access_epoch);
        if (config_.peer_config) {
            // The live blocks hold their state only once the runtime folds it
            // at the start of this plan (ExecutionPlan::state_folds); a peer
            // reads outside device order.
            withholdUncommittedState(victim, progress.completed_pages->state_slot, live_state);
        }
    }
    // A suspended request holds no Device block: the index keeps the
    // in-forward State checkpoint this publication may have just published.
    cache_progress.published_state_checkpoint_blocks.clear();
    cache_progress.retained_input_checkpoint.clear();
    victim.CacheProgressRef() = std::move(cache_progress);
}

Scheduler::StateCommitPages Scheduler::liveDeferredStatePages(const Request& request) const {
    StateCommitPages pages;
    if (request.NumComputedTokens() <= request.PrefillSize()) {
        return pages;  // no decode step has run, so no record has
    }
    // Skip folding if no forward ran on this execution slot yet (e.g. restored
    // and retracted before resuming; its live block is already folded).
    if (!request.ExecutionSlotForwarded()) {
        return pages;
    }
    const std::vector<BlockTable>& tables = request.BlockTablesRef();
    for (std::uint32_t group = 0; group < tables.size(); ++group) {
        const std::span<const std::int32_t> page_ids = tables[group].PageIds();
        if (config_.cache_groups[group].deferred_decode_state && kLiveStateSlot < page_ids.size() &&
            page_ids[kLiveStateSlot] != 0) {
            pages.emplace(group, page_ids[kLiveStateSlot]);
        }
    }
    return pages;
}

void Scheduler::planStateFolds(const Request& victim, const StateCommitPages& live_state, ExecutionPlan& plan) const {
    const std::vector<BlockTable>& tables = victim.BlockTablesRef();
    for (const auto& [group, page] : live_state) {
        if (tables[group].PageIds()[kLiveStateSlot] == page) {
            plan.state_folds[cache_group_ids_[group]].push_back(StateFold{
                .page = page,
                .execution_slot = victim.ExecutionSlot(config_.role),
            });
        }
    }
}

void Scheduler::withholdUncommittedState(const Request& request, std::int32_t state_slot,
                                         const StateCommitPages& candidates) {
    const std::vector<BlockTable>& tables = request.BlockTablesRef();
    for (const auto& [group, page] : candidates) {
        const BlockTable& table = tables[group];
        const auto slot = static_cast<std::size_t>(state_slot);
        if (table.PageIds()[slot] == page &&
            coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(group)).Contains(table.Blocks()[slot])) {
            uncommitted_state_pages_.emplace(group, page);
        }
    }
}

std::optional<ImageShortfall> Scheduler::imageShortfall(const Request& request) const {
    if (!config_.HasSnapshotPool()) {
        return ImageShortfall::kNoPool;
    }
    if (snapshot_slots_.AvailableSlots() == 0) {
        return ImageShortfall::kBlobSlot;
    }
    // The retraction publishes the candidate's completed pages before it
    // images it, and those pages ride the L2 leg. The probe projects that
    // publication on a copy of the progress (hashing the same pages
    // publishCompletedPrefix will) and splits the image off
    // PublishedDataSlotsAfter -- the publication's own slot rule -- so it
    // plans the L2 leg and counts against the pool what StartRetractionStores
    // will, unless the publication itself changes what that plan reads: a
    // tail it drops under the per-prior cap takes its Host entries along;
    // under the write-back policy the segment step ranks Host victims by
    // what the Device holds, which the publication adds to
    // (NumHostBoundariesThatFit). The split retractVictim makes after the
    // publication can then refuse the image.
    // Nothing is mutated: a candidate that does not fit is left as it was,
    // and so is the Host.
    fsm::CacheProgress cache_progress = request.CacheProgress();
    const std::int32_t num_computed_tokens = request.NumComputedTokens();
    const RequestProgress progress =
        AdvanceRequestProgress(request, cache_progress, num_computed_tokens, coordinator_.PrefixGranularity(),
                               /*stream_completed_to_host=*/false, PublicationPoint::kFinal,
                               /*allow_state_checkpoint=*/coordinator_.CheckpointGranularity() == 1 ||
                                   (config_.role != Role::kD && num_computed_tokens <= request.PrefillSize()),
                               /*preserve_source_blocks=*/false,
                               /*publish_to_cache=*/true);  // as publishCompletedPrefix does
    return tier_transfers_
        .SplitRetractionImage(
            request.BlockTablesRef(), num_computed_tokens,
            coordinator_.PublishedDataSlotsAfter(request.BlockTablesRef(), num_computed_tokens, progress))
        .shortfall;
}

// Suspends a quiescent victim with its image. First the completed prefix
// pages are published into the Device index (publishCompletedPrefix: a
// finish-like publication other requests may hit; it costs only the hashes
// of pages not yet hashed, and the image's L2 leg is built from exactly
// those entries). Then the transfer manager splits the image again on what
// the publication left -- the published slots the Host serves or places by
// plan, everything else in the snapshot pool, each in its Device block's
// bucket -- takes it and issues both store legs; the victim's Device pages
// are released by the retract event and may be granted away in this very
// round, because the runtime orders both copies on the forward thread's
// stream ahead of the plan's page reuse. A victim whose image cannot be held,
// or with no blob slot free, is not retracted: the shortfall is returned
// before anything is acquired or evicted for the image, and the publication
// it did stands as its progress. Both callers then abort it rather than let
// it run on: the publication registered blocks the victim would write again (a
// partial page as a tail, and a State group's end state, which a decode step
// writes in place). Either way the plan lists the victim's live blocks of
// deferred-decode-state groups for the runtime to fold its decode records
// into (ExecutionPlan::state_folds) before the image or any reader of the
// publication reads them.
std::optional<ImageShortfall> Scheduler::retractVictim(Request& victim, PlanBuild& build,
                                                       std::vector<WriteBackOperation>& write_back_operations) {
    ProfileSpan profile_span{"Scheduler::retractVictim"};
    if (snapshot_slots_.AvailableSlots() == 0) {
        return ImageShortfall::kBlobSlot;
    }
    // Taken before the publication, which may swap a block for another
    // request's equal entry.
    const StateCommitPages live_state = liveDeferredStatePages(victim);
    publishCompletedPrefix(victim, live_state);
    // Also when the split below refuses the image: the publication stands.
    planStateFolds(victim, live_state, build.plan);
    const std::int32_t num_computed_tokens = victim.NumComputedTokens();
    TierTransferManager::RetractionImageSplit split = tier_transfers_.SplitRetractionImage(
        victim.BlockTablesRef(), num_computed_tokens,
        coordinator_.PublishedDataSlots(victim.BlockTablesRef(), num_computed_tokens));
    if (split.shortfall) {
        return split.shortfall;  // the publication stands; the caller aborts the victim
    }

    // The blob slot is shared with the store that exports into it (and later
    // the restore that imports from it): an abort before either ACK leaves
    // the slot with the op until the copy is done.
    auto blob_slot = std::make_shared<SnapshotSlotIndex>(snapshot_slots_.Allocate());
    std::optional<TierTransferManager::RetractionStores> stores =
        tier_transfers_.StartRetractionStores(victim.Id(), victim.RequestPoolIndex(), blob_slot,
                                              victim.BlockTablesRef(), num_computed_tokens, std::move(split));
    if (!stores) {
        return ImageShortfall::kSnapshotPool;  // unreachable: the split held the image
    }
    victim.NoteRetracted();
    if (stores->host_store) {
        write_back_operations.push_back(std::move(*stores->host_store));
    }
    build.snapshot_stores.push_back(std::move(stores->snapshot_store));
    std::vector<std::int32_t> kv_event_tails = kv_events_.TailsOf(stores->image);
    victim.Apply(fsm::SnapshotRetractEvent{&coordinator_, next_retraction_epoch_++, victim.HasGeneratedOutput(),
                                           std::move(stores->image), std::move(kv_event_tails), std::move(blob_slot),
                                           std::move(stores->image_stores)});
    spdlog::info("[Scheduler] retract: suspended request {} ({} tokens) with its image", victim.Id(),
                 victim.TokenSize());
    return std::nullopt;
}

void Scheduler::onImageDoesNotFit(Request& victim, ImageShortfall shortfall, PlanBuild& build) {
    std::string detail;
    switch (shortfall) {
        case ImageShortfall::kNoPool:
            detail =
                "the engine has no snapshot pool, so a capacity block aborts a request instead of imaging one "
                "(--retraction-snapshot-ratio 0 / --retraction-snapshot-host-gb 0 selects this; set either above 0 "
                "to retract and restore)";
            break;
        case ImageShortfall::kBlobSlot:
            detail = "no slot-state blob slot is free (max_retracted_requests=" +
                     std::to_string(config_.max_retracted_requests) + "; raise --retraction-snapshot-max-requests)";
            break;
        case ImageShortfall::kSnapshotPool:
            detail = "the snapshot pool cannot hold the image (num_snapshot_pages=" +
                     std::to_string(config_.snapshot_allocator.total_pages) +
                     "; raise --retraction-snapshot-ratio / --retraction-snapshot-host-gb)";
            break;
        case ImageShortfall::kHostL2:
            detail =
                "the Host L2 cache cannot take the image's published pages the snapshot pool cannot hold "
                "(num_host_pages=" +
                std::to_string(config_.host_allocator.total_pages) + ", " +
                std::to_string(coordinator_.Host().NumPinnedHostCachedBlocks()) +
                " Host entries pinned by images and copies, " +
                (tier_transfers_.HasAnyInFlight() ? "copies in flight" : "no copy in flight") +
                "; raise --kvstore-size (or --kvstore-ratio when no size is given))";
            break;
    }
    spdlog::warn(
        "[Scheduler] capacity abort: request {} ({} tokens) cannot be imaged -- {}; aborting it to free its "
        "pages",
        victim.Id(), victim.TokenSize(), detail);
    build.plan.aborts.push_back(SchedulerAbort{
        .request_id = victim.Id(),
        .reason = AbortReason::kImageDoesNotFit,
        .detail = detail,
    });
    // Pages and request-pool slot return now; the grant proceeds on them.
    victim.Apply(fsm::AbortEvent{&coordinator_});
}

// Fires only when no prefill progressed this round and an admission failed
// for capacity (decode steps do not count as progress -- they release no
// capacity, so a round of pure decode leaves a stalled prefill exactly as
// stuck as an empty one). Retracts victims and RETRIES the blocked admission
// in the same plan build: the freed capacity reaches the request it was
// freed for within this very round, so there is never a free page waiting
// for whoever asks first next round -- which is what used to require a
// cross-round capacity barrier. The one exception is the empty-round
// retraction, when the round runs nothing: its freed pages go first to the
// round's decodes, none of which got a page, and to the blocker only when
// none fits.
//
// The victim's own device blocks return to the pool immediately; both legs
// of the image copy are ordered on the forward thread's stream BEFORE
// anything this round writes to those pages -- the same stream carries the
// plan's zeroing and fences its forwards (see DeviceHandle.execute) -- so
// releasing them under the still-uncopied image is safe.
//
// A readmission's failed restore never reaches here (its phase records no
// blocker): when the readmission needs a victim, the two simply do not fit
// together, and swapping them is pure thrash -- it waits for a completion
// instead. Likewise while an ordinary (pinned) store is in flight: its
// Device pages come back at the ACK without anyone giving way, so retracting
// for capacity they hold would be the same thrash.
//
// The host side is finite too. When no candidate's image fits (no blob slot,
// a snapshot pool too small for the tail, or a Host L2 that cannot take the
// published pages the pool cannot -- always, without a pool) the last resort
// is to ABORT the newest retractable resident offered (below) instead of
// imaging anyone (onImageDoesNotFit): its pages free in this round exactly as
// a retraction's would and the grant proceeds. The alternative, waiting, can
// deadlock once every resident needs a page.
//
// A grant that cannot join its round (a fused prefill beside an already-built
// decode batch outside mixed mode) still retracts one victim, and the blocker
// waits for the next round, whose restore phase runs first: the victim's own
// readmission, once its image has landed, can take the freed pages back
// before the blocker tries. So while decodes keep running, the victim can be
// retracted and restored as often as every other round (the redirect below
// does not prevent it), until the decodes finish and the grant joins its
// round.
void Scheduler::maybeRetractForCapacity(AdmissionFeedback& feedback, PlanBuild& build,
                                        std::span<Request* const> candidates,
                                        std::vector<WriteBackOperation>& write_back_operations) {
    Request* blocker = std::exchange(feedback.capacity_blocker, nullptr);
    AdmissionShortfall blocker_shortfall = std::exchange(feedback.blocker_shortfall, {});
    if (!build.NoPrefillProgress() || blocker == nullptr) {
        return;
    }
    // A load-back mid-flight is writing pages its admission owns; the victim
    // policy cannot see that write, so no retraction until it lands. A
    // pinned store mid-flight holds pages the ACK is about to release; the
    // blocked admission retries against them next round before anyone is
    // sacrificed. (Stream-ordered stores -- both legs of an image, and
    // eviction write-backs -- hold nothing and gate nothing; an in-flight
    // restore gates nothing because its request is Restoring, invisible to
    // chooseVictim.) Held stores (above) have their tickets in flight
    // already, so the round defers retraction for them like for any other
    // pinned store.
    if (tier_transfers_.HasLoadBacksInFlight() || tier_transfers_.HasPinnedStoresInFlight()) {
        return;
    }
    ProfileSpan profile_span{"Scheduler::maybeRetractForCapacity"};

    // Only a resident this round has dispatched no work for is offered as a
    // victim, in both tiers. One with this round's forward out cannot quiesce
    // before the retraction runs, and the next round schedules it again
    // before retraction runs, so waiting for it would last as long as its
    // reserve -- while every request blocked beside it keeps its pages idle
    // -- and its pages cannot free in this round, which an abort exists to
    // do. A forced victim sitting the round out (maybeForceRetraction) is
    // marked scheduled with nothing dispatched: it stays offered, and is
    // waited for while its earlier forward lands.
    Request* const forced_victim = forced_victim_id_.empty() ? nullptr : findRequest(forced_victim_id_);
    std::vector<Request*> offered;
    offered.reserve(candidates.size());
    // Nor one whose blocks this plan's copies or zeroing still fill: its
    // image's stores would read them, or an abort's grant hand them out,
    // before the plan has written them (docs/design/scheduler.md §1.4). Only
    // a lone-request compaction leaves a request the plan did not schedule
    // with such a block -- what it just moved or re-placed -- so only the
    // compaction's plan is searched.
    const auto filled_by_plan = [&](const Request& request) {
        if (!lone_requests_.ActedInPlan() || !request.HoldsPages()) {
            return false;
        }
        for (std::size_t i = 0; i < cache_group_ids_.size(); ++i) {
            const auto& copies = build.plan.pages_to_copy.at(cache_group_ids_[i]);
            const auto& zeroes = build.plan.pages_to_zero.at(cache_group_ids_[i]);
            // A free slot's page id, 0, is no page of the plan.
            for (const std::int32_t page :
                 coordinator_.Allocator(static_cast<std::int32_t>(i)).BlockTablePageIds(request.BlockTablesRef()[i])) {
                if (std::ranges::find(copies, page, &std::pair<std::int32_t, std::int32_t>::second) != copies.end() ||
                    std::ranges::find(zeroes, page) != zeroes.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    while (true) {
        if (blocker->IsAnyOf<fsm::Submitted, fsm::Prefilling>() && !prefillAllowed(*blocker, build)) {
            return;
        }
        // No room left for the grant -- the batch full or the token budget
        // spent: a victim retracted now would serve nobody, and its pages
        // would wait for whoever asks first next round. (An empty round is
        // never full.) A D-role remote admission takes no batch slot, so it
        // could still join a round full by batch count, but it is not served
        // either: that batch already runs as many requests as it can hold,
        // so retracting a resident for the admission would add no throughput
        // and cost an image and a restore.
        if (build.Full(config_.max_batch_size)) {
            return;
        }
        // Rebuilt each pass, so it never offers a request a pass scheduled.
        offered.clear();
        std::ranges::copy_if(candidates, std::back_inserter(offered), [&](Request* request) {
            return (!build.Scheduled(*request) || request == forced_victim) && !filled_by_plan(*request);
        });
        // No ranked choice can run while every offered resident is still
        // being written -- a result of an earlier round still landing. Avoid
        // hashing and planning images that would all wait. With any quiescent
        // one, retain the full ranking and fit probe: a better-ranked busy
        // victim must not be bypassed.
        if (std::ranges::none_of(offered, [this](const Request* request) {
                return request->IsAnyOf<fsm::Prefilling, fsm::PrefillDone, fsm::Decoding>() &&
                       request->ResultsInFlight() == 0 && !pdTransferInFlight(*request);
            })) {
            return;
        }
        VictimChoice choice = chooseVictim(offered, /*ignore_exemption=*/false, blocker_shortfall);
        // A finished request whose last forward is still out frees its pages
        // when that forward lands (settleFinishedRequests), so a round that
        // waits for it is not empty either.
        const bool empty_round =
            choice.victim == nullptr && build.operations.empty() && build.snapshot_restores.empty() &&
            build.remote_prefill.empty() && build.remote_decode.empty() &&
            std::ranges::none_of(requests_,
                                 [](const std::unique_ptr<Request>& request) { return request->Is<fsm::Finishing>(); });
        if (empty_round) {
            // Nothing is retractable under the exemption and the round runs
            // nothing: the empty-round retraction (docs/design/scheduler.md §2).
            choice = chooseVictim(offered, /*ignore_exemption=*/true, blocker_shortfall);
        }
        Request* victim = choice.victim;
        if (victim == nullptr) {
            return;  // nothing to retract, or this round's work will free capacity when it completes
        }
        if (victim->ResultsInFlight() > 0 || pdTransferInFlight(*victim)) {
            // The victim is chosen but not quiescent: a forward's KV write or
            // a PD transfer is still landing on its pages. Wait for it
            // rather than sacrificing a worse-ranked request.
            return;
        }
        if (blocker == victim) {
            // The victim blocked on its own next page; it comes back through
            // the readmission phase. Its freed capacity goes to the next
            // request whose admission failed this round, else to the first
            // waiting prompt, else to a resident prefill the head-of-line
            // rule kept from trying this round -- granting it back to the
            // victim's own readmission is the loop the grant exists to break.
            // With nobody to serve, retracting it would only cost the image's
            // copies and its restore: it waits for a completion instead. An
            // empty round has no completion to wait for, and its decodes take
            // the freed pages first (below): there the victim is retracted
            // whenever a decode is left to serve.
            const auto blocked = std::ranges::find_if(
                feedback.capacity_blocked, [this, &build, victim](const AdmissionFeedback::BlockedRequest& entry) {
                    Request* const request = entry.request;
                    // An earlier iteration may have retracted one of them.
                    return request != victim &&
                           (request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>() ||
                            (request->IsAnyOf<fsm::Submitted, fsm::Prefilling>() && prefillAllowed(*request, build)));
                });
            const auto waiting = std::ranges::find_if(candidates, [this, &build, victim](Request* request) {
                return request != victim && request->Is<fsm::Submitted>() && prefillAllowed(*request, build);
            });
            // When the victim is a prefill, its chunk failed admission and the
            // head-of-line rule kept every resident prefill behind it from
            // trying this round (a forced victim sitting the round out is
            // marked scheduled and stays out).
            const auto held_back = std::ranges::find_if(candidates, [this, &build, victim](Request* request) {
                return victim->Is<fsm::Prefilling>() && request != victim && request->Is<fsm::Prefilling>() &&
                       !build.Scheduled(*request) && prefillAllowed(*request, build);
            });
            const bool decode_left = std::ranges::any_of(candidates, [victim](Request* request) {
                return request != victim && request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>();
            });
            if (blocked != feedback.capacity_blocked.end()) {
                blocker = blocked->request;
                blocker_shortfall = blocked->shortfall;
            } else if (waiting != candidates.end()) {
                blocker = *waiting;
                blocker_shortfall = {};
            } else if (held_back != candidates.end()) {
                blocker = *held_back;
                blocker_shortfall = {};
            } else if (!empty_round || !decode_left) {
                return;
            }
        }
        // A victim nobody can image, or one retractVictim refuses after
        // publishing, is aborted: the last resort frees its pages all the same.
        std::optional<ImageShortfall> shortfall = choice.shortfall;
        if (!shortfall) {
            shortfall = retractVictim(*victim, build, write_back_operations);
        }
        if (shortfall) {
            onImageDoesNotFit(*victim, *shortfall, build);
        }

        if (empty_round) {
            // The round's decodes, none of which got a page, take the freed
            // pages before the blocker; a victim that is still the blocker had
            // nobody else to serve (docs/design/scheduler.md §2).
            scheduleDecodeBatch(feedback, build, candidates);
            if (build.pushed_decode || blocker == victim) {
                return;
            }
        }
        if (build.Full(config_.max_batch_size)) {
            return;
        }

        // On the D role every grant is a remote admission (a Submitted prompt
        // the peer prefills) or a blocked decode; a fused prefill grant can
        // join an already-built decode batch only in mixed mode.
        const bool blocked_on_decode = blocker->Is<fsm::Decoding>() || blocker->Is<fsm::PrefillDone>();
        const bool remote_grant = config_.role == Role::kD && !blocked_on_decode;
        if (!blocked_on_decode && !remote_grant && build.pushed_decode &&
            !(config_.role == Role::kFused && config_.enable_mixed_prefill_decode)) {
            return;
        }

        feedback.admission_failed = false;
        if (blocked_on_decode) {
            if (auto event = scheduleDecode(build.plan, feedback, blocker)) {
                pushOperation(build, *blocker, applyEventAndBuildOperation(blocker, std::move(*event)));
                blocker->TrackScheduledForward();
                return;
            }
        } else {
            // A D-role prompt admission is remote by construction: the whole
            // prompt admits at once and the peer's prefill rides
            // plan.remote_prefill beside whatever batch this round built.
            // Everything else is local prefill work joining the model batch.
            // A capacity grant after retraction belongs to the blocked
            // request alone. It never yields to a waiting prompt.
            const std::int32_t budget = remote_grant ? blocker->PrefillSize() : build.token_budget;
            const bool first_admission = blocker->Is<fsm::Submitted>();
            if (auto admitted =
                    schedulePrefillCandidate(build.plan, feedback, blocker, budget, config_.decode_input_tokens,
                                             build.load_backs, build.kv_page_budget, /*yield_tokens=*/0,
                                             /*must_complete=*/false)) {
                if (remote_grant) {
                    // The blocker is now RemotePrefilling: the peer's prefill
                    // is out against its pages (pdTransferInFlight).
                    build.scheduled.insert(blocker);
                    build.remote_prefill.emplace_back(std::move(*admitted));
                } else {
                    if (first_admission) {
                        prefill_policy_->FirstAdmissionSucceeded(candidates, *blocker);
                    }
                    pushOperation(build, *blocker, std::move(*admitted));
                    blocker->TrackScheduledForward();
                }
                return;
            }
        }
        if (!feedback.admission_failed) {
            return;  // not a capacity failure (zero-token alignment); stop retracting
        }
        blocker_shortfall = feedback.last_shortfall;
    }
}

// The debug knob: every |interval| plans, arm the oldest Decoding (interval >
// 0) or Prefilling (interval < 0) request. An armed request is kept out of
// this round's batch so that its outstanding forward lands, and is retracted
// at the first plan where it is quiescent -- bypassing the victim policy's
// exemption but not the image-fit refusal, which disarms it.
void Scheduler::maybeForceRetraction(PlanBuild& build, std::span<Request* const> candidates,
                                     std::vector<WriteBackOperation>& write_back_operations) {
    const std::int32_t interval = config_.debug_force_retraction_interval;
    if (interval == 0) {
        return;
    }
    const auto eligible = [interval, limit = config_.debug_force_retraction_max_per_request](const Request& request) {
        const bool is_kind = interval > 0 ? request.Is<fsm::Decoding>() : request.Is<fsm::Prefilling>();
        return is_kind && (!limit || request.ForcedRetractions() < *limit);
    };
    Request* armed = forced_victim_id_.empty() ? nullptr : findRequest(forced_victim_id_);
    if (armed != nullptr && !eligible(*armed)) {
        armed = nullptr;  // finished, moved on, or exhausted its forced budget
    }
    if (armed == nullptr) {
        forced_victim_id_.clear();
        if (plan_calls_ % std::abs(std::int64_t{interval}) != 0) {
            return;
        }
        const auto candidate = std::ranges::find_if(candidates, [&](Request* request) {
            return eligible(*request) && !pdTransferInFlight(*request) && !build.Scheduled(*request);
        });
        if (candidate == candidates.end()) {
            return;
        }
        armed = *candidate;
        forced_victim_id_ = armed->Id();
    }
    if (armed->ResultsInFlight() > 0) {
        build.scheduled.insert(armed);  // sit this round out so the forward lands
        return;
    }
    forced_victim_id_.clear();
    // The knob is not capacity pressure: a victim the probe refuses runs on
    // with nothing published; one retractVictim refuses after its
    // publication is aborted (see retractVictim).
    if (imageShortfall(*armed)) {
        spdlog::info("[Scheduler] forced retraction of request {} refused: its image does not fit", armed->Id());
        return;
    }
    if (const std::optional<ImageShortfall> shortfall = retractVictim(*armed, build, write_back_operations)) {
        onImageDoesNotFit(*armed, *shortfall, build);
    } else {
        armed->NoteForcedRetracted();
    }
}

std::vector<Request*> Scheduler::rankedReadmissions(std::span<Request* const> candidates) {
    const auto rank = [](const Request* request) {
        const fsm::Retracted& retracted = *request->GetIf<fsm::Retracted>();
        return std::pair{!retracted.ResumesGeneration(), retracted.RetractionEpoch()};
    };
    std::vector<Request*> landed;
    for (Request* request : candidates) {
        const auto* retracted = request->GetIf<fsm::Retracted>();
        if (retracted != nullptr && retracted->ImageLanded()) {
            landed.push_back(request);
        }
    }
    std::ranges::stable_sort(landed, [&rank](const Request* a, const Request* b) { return rank(a) < rank(b); });
    return landed;
}

// Head-of-line among readmissions: the first-ranked image may need more Device
// pages than are free while a smaller one behind it fits, so the ranked
// candidates are tried in turn (bounded) until one restores. Any landed image
// that waited for capacity seals new-prompt admission for the round, whether
// or not a later one restored: the pages it waits for must not go to a
// newcomer. A missing request-pool row or decode permit stops the scan without
// adding a KV-capacity barrier. With no row, newcomers cannot enter either.
// With no decode permit, a D node may still admit remote prefills into free
// resident rows unless an earlier KV failure already sealed new admission.
bool Scheduler::scheduleReadmission(AdmissionFeedback& feedback, PlanBuild& build,
                                    std::span<Request* const> candidates) {
    ProfileSpan profile_span{"Scheduler::scheduleReadmission"};
    bool new_prompts_sealed = false;
    std::int32_t attempts = 0;
    for (Request* readmission : rankedReadmissions(candidates)) {
        if (attempts == kMaxRestoreAttemptsPerRound) {
            break;
        }
        ++attempts;
        feedback.admission_failed = false;
        if (scheduleRestore(feedback, build, readmission)) {
            break;
        }
        if (!feedback.admission_failed) {
            break;
        }
        new_prompts_sealed = true;
        feedback.readmission_blocked = true;
    }
    return new_prompts_sealed;
}

// The readmission: fresh Device pages for the whole image, in the imaged
// buckets, plus the reserve the resumed state needs -- decided once per
// group, by kind, in ReservePrefillDemands exactly as a first chunk's is: the
// decode slot when the request resumes decoding or its completed prompt, the
// rest of the prompt plus the (escalated) admission headroom when it resumes
// mid-prefill. A restore takes no token budget and no batch slot: it is a
// cache op riding beside the batch, like a remote admission.
bool Scheduler::scheduleRestore(AdmissionFeedback& feedback, PlanBuild& build, Request* request) {
    const fsm::Retracted* retracted = request->GetIf<fsm::Retracted>();
    _assert(retracted != nullptr && retracted->ImageLanded(),
            "a restore resumes a Retracted request whose image landed");
    if (req_pool_allocator_.AvailableSlots() == 0) {
        spdlog::debug("[Scheduler] restore blocked: rid={} no free request slot", request->Id());
        return false;
    }
    DecodeSlotIndex decode_slot;
    if (config_.role == Role::kD && std::holds_alternative<fsm::ResumeDecoding>(retracted->shape)) {
        if (decode_slots_.AvailableSlots() == 0) {
            return false;  // Waiting for execution must not seal KV admission.
        }
        decode_slot = decode_slots_.Allocate();
    }
    const auto* resumes_prefilling = std::get_if<fsm::ResumePrefilling>(&retracted->shape);
    const std::int32_t resume_reserve =
        std::visit([](const auto& shape) { return shape.reserve_num_tokens_in_next_schedule_event; }, retracted->shape);
    // A mid-prefill victim still owes the prompt beyond its computed window.
    const std::int32_t unscheduled =
        resumes_prefilling == nullptr
            ? 0
            : request->PrefillSize() - (resumes_prefilling->window.begin + resumes_prefilling->window.size);
    const std::int32_t headroom = request->AdmissionHeadroom(kRetractionSafeSteps);
    const PrefillReserve reserve{
        .decode_input_tokens = std::max(config_.decode_input_tokens, resume_reserve),
        .completes_prefill = resumes_prefilling == nullptr,
        .prompt_headroom_tokens = headroom > 0 ? unscheduled + headroom : 0,
    };
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator_.NumGroups()));
    // The image rebuilds the State tables' two slots as they were; the first
    // scheduled step after the restore takes its own StateStep.
    std::vector<GroupDemand> demands = MakeGroupDemands(
        tables, config_.cache_groups, GroupDemand{.extent = DenseGrowth{0}}, StateStep{StateStep::Kind::kKeep});
    ReservePrefillDemands(demands, config_.cache_groups, reserve);

    // A victim taken before its first decode resumes its prompt: the restore
    // reserves the prompt end's copy-in blocks for the slots it rebuilds or
    // grows, the retraction having released the ones it held (none for a
    // dead prompt end, as at its first admission).
    const std::optional<CopyInPoint> copy_in_point =
        std::holds_alternative<fsm::ResumeDecoding>(retracted->shape)
            ? std::nullopt
            : promptEndCopyInPoint(*request, retracted->cache_progress.resume_tokens);
    AdmissionOutcome outcome =
        coordinator_.Restore(retracted->image, demands, copy_in_point, retracted->cache_progress.access_epoch);
    if (!std::holds_alternative<AdmissionResult>(outcome)) {
        ScopedPeerRetainedInputRelease peer_holds{coordinator_, requests_, /*exclude=*/nullptr};
        if (peer_holds.AnyReleased()) {
            outcome =
                coordinator_.Restore(retracted->image, demands, copy_in_point, retracted->cache_progress.access_epoch);
        }
    }
    if (!std::holds_alternative<AdmissionResult>(outcome)) {
        if (std::optional<AdmissionOutcome> lone = lone_requests_.Restore(
                *request, retracted->image, demands, copy_in_point, retracted->cache_progress.access_epoch)) {
            outcome = std::move(*lone);
        }
    }
    if (const auto* shortfall = std::get_if<AdmissionShortfall>(&outcome)) {
        spdlog::debug("[Scheduler] restore blocked: rid={} reserve_tokens={} headroom_tokens={}", request->Id(),
                      reserve.decode_input_tokens, reserve.prompt_headroom_tokens);
        feedback.admission_failed = true;
        feedback.last_shortfall = *shortfall;
        return false;
    }
    AdmissionResult result = std::get<AdmissionResult>(std::move(outcome));
    feedback.last_shortfall = {};
    recordAdmittedPages(build.plan, result);
    // The restore op owns the request-pool row it imports the blob into until
    // its ACK hands it to the resumed state (an abort meanwhile must not
    // re-grant a row still being written), and shares the blob slot.
    ReqPoolIndex restore_slot = req_pool_allocator_.Allocate();
    restore_slot.BindOwner(request->Id(), request->AdmissionId());
    SnapshotRestoreOperation op = tier_transfers_.StartSnapshotRestore(
        request->Id(), std::move(restore_slot), std::move(decode_slot), retracted->blob_slot,
        std::move(result.load_pairs), std::move(result.snapshot_pairs), retracted->cache_progress.access_epoch);
    op.telemetry.admission_id = request->AdmissionId();
    op.telemetry.previous_slot = retracted->previous_slot;
    op.telemetry.previous_slot_generation = retracted->previous_slot_generation;
    op.telemetry.restore_sequence = request->NextRestoreSequence();
    op.telemetry.committed_tokens = retracted->committed_tokens;
    op.telemetry.computed_tokens = retracted->computed_tokens;
    op.telemetry.prompt_tokens = request->PrefillSize();
    const std::uint32_t restore_op = op.op_id;
    request->Apply(
        fsm::ScheduleRestoreEvent{&coordinator_, std::move(tables), std::move(result.copy_in_blocks), restore_op});
    if (cache_event_sink_) {
        cache_event_sink_->OnRestoreScheduled(op);
    }
    build.snapshot_restores.push_back(std::move(op));
    build.scheduled.insert(request);
    spdlog::info("[Scheduler] restore: request {} ({} tokens) copies its image back", request->Id(),
                 request->TokenSize());
    return true;
}

}  // namespace tokenspeed
