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

#include "scheduler/scheduler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "cache/core/cache_types.h"
#include "cache/tier/transfer.h"
#include "core/profile_span.h"
#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "scheduler/capacity_model.h"
#include "scheduler/operations/admission.h"
#include "scheduler/operations/cache.h"
#include "scheduler/operations/forward.h"
#include "scheduler/operations/group_demands.h"
#include "scheduler/operations/prefill_chunk.h"
#include "scheduler/operations/progress.h"
#include "cache/prefix/prefix_hasher.h"
#include "scheduler/request.h"
#include "utils.h"

namespace tokenspeed {

namespace {

// Decode headroom every admission secures up front, and again per retraction
// the request has suffered, until it reaches the request's own generation
// budget. Large enough that a request escapes the retract/readmit cycle
// within a couple of rounds rather than inching toward safety.
constexpr std::int32_t kRetractionSafeSteps = 4096;

// Landed images the restore phase tries per round before giving up: a large
// image that does not fit must not seal the queue while a smaller one behind
// it would, but every failed attempt is an admission-planner pass, so the
// scan is bounded.
constexpr std::int32_t kMaxRestoreAttemptsPerRound = 4;

// Waiting prompts a P-role round probes for whole prompts to run beside a
// chunk that cannot finish -- those it gives way to
// (SchedulerConfig::prefill_chunk_yield_tokens) and those filling the budget
// it leaves: each probe walks the prompt's prefix pages, so the scan is
// bounded.
constexpr std::int32_t kMaxYieldProbesPerRound = 8;

constexpr std::int32_t kMaxPrefillBypasses = 8;

// An incomplete prefill keeps the head of line: admission reserved only this
// chunk, and a later candidate could strand it by consuming the capacity it
// needs to finish.
bool holdsHeadOfLine(const Request& request) {
    return request.Is<fsm::Prefilling>();
}

void recordPrefillBypass(std::span<Request* const> candidates, const Request* admitted) {
    // Count only for the oldest waiting prompt. Aging every older prompt
    // together would disable short-work preference after eight admissions.
    for (Request* older : candidates) {
        if (older == admitted) {
            break;
        }
        if (auto* waiting = older->GetIf<fsm::Submitted>()) {
            waiting->admission.prefill_bypasses =
                std::min(kMaxPrefillBypasses, waiting->admission.prefill_bypasses + 1);
            break;
        }
    }
}

template <typename Operation>
void fillBlockTables(Operation& operation, Request& request, const CacheCoordinator& coordinator,
                     std::span<const std::string> group_ids) {
    const auto& tables = request.BlockTablesRef();
    _assert(tables.size() == group_ids.size(), "forward tables/group_ids size mismatch");
    _assert(tables.size() == static_cast<std::size_t>(coordinator.NumGroups()),
            "forward tables/coordinator size mismatch");
    for (std::size_t i = 0; i < tables.size(); ++i) {
        operation.block_tables.emplace(
            group_ids[i], ForwardBlockTable{coordinator.Allocator(static_cast<std::int32_t>(i)), tables[i]});
    }
}

// The page boundary before a long prompt's replay tail where the forward that
// spans it also writes the State checkpoint
// (SchedulerConfig::state_checkpoint_in_forward); 0 means none. The D role
// computes no prompt, and without prefix caching nothing could reuse it.
std::int32_t inForwardStateCheckpoint(const CheckpointProductionConfig& production, const SchedulerConfig& config,
                                      const CacheCoordinator& coordinator, std::int32_t prompt_tokens) {
    if (!production.in_forward) {
        return 0;
    }
    return PrefillStateCheckpointTokens(coordinator, prompt_tokens, config.max_scheduled_tokens,
                                        config.prefix_replay_tokens);
}

// A local chunk of `tokens` from first_pos as its round's budget and junction
// shaped it, cut down to a page boundary when chunk ends publish periodic
// State checkpoints (SchedulerConfig::state_checkpoint_chunk_interval).
std::int32_t periodicCheckpointChunkTokens(const SchedulerConfig& config, const CacheCoordinator& coordinator,
                                           std::int32_t first_pos, std::int32_t tokens, std::int32_t unscheduled,
                                           std::int32_t junction_tokens) {
    if (config.state_checkpoint_chunk_interval == 0) {
        return tokens;
    }
    return PageAlignedChunkTokens(coordinator, first_pos, tokens, unscheduled, junction_tokens);
}

// Whether a chunk that ended at `frontier` publishes the live State there as
// a periodic checkpoint (SchedulerConfig::state_checkpoint_chunk_interval):
// the frontier lies on a page boundary at least the interval past the
// request's previous State checkpoint, where it resumed or the last chunk end
// that published.
bool endsAtPeriodicCheckpoint(const SchedulerConfig& config, const CacheCoordinator& coordinator,
                              const fsm::CacheProgress& progress, std::int32_t frontier) {
    const std::int32_t interval = config.state_checkpoint_chunk_interval;
    return interval > 0 && frontier % coordinator.PrefixGranularity() == 0 &&
           std::int64_t{frontier} - std::max(progress.resume_tokens, progress.chunk_state_checkpoint_tokens) >=
               interval;
}

// Adds the copy-in blocks an admission reserved (AdmissionResult::
// copy_in_blocks: null for the slots it allocated no block for) to the ones
// the request holds, slot by slot.
void holdCopyInBlocks(std::vector<std::vector<CacheBlockRef>>& held, std::vector<std::vector<CacheBlockRef>> reserved) {
    if (held.empty()) {
        held = std::move(reserved);
        return;
    }
    _assert(reserved.empty() || reserved.size() == held.size(), "copy-in blocks are held per cache group");
    for (std::size_t i = 0; i < reserved.size(); ++i) {
        _assert(reserved[i].size() == held[i].size(), "copy-in blocks of one point are held per slot");
        for (std::size_t slot = 0; slot < reserved[i].size(); ++slot) {
            if (reserved[i][slot]) {
                _assert(!held[i][slot], "a copy-in slot is reserved once");
                held[i][slot] = std::move(reserved[i][slot]);
            }
        }
    }
}

bool canConsumeReservedTokensInPlace(const CacheCoordinator& coordinator, std::span<const BlockTable> tables,
                                     std::int32_t num_tokens, std::int32_t num_computed_tokens) {
    for (std::int32_t i = 0; i < coordinator.NumGroups(); ++i) {
        const BlockTable& table = tables[static_cast<std::size_t>(i)];
        if (coordinator.GroupBlocksNeededFor(i, table, num_tokens) != 0 ||
            coordinator.GroupHasReclaimableBlocksAt(i, table, num_computed_tokens)) {
            return false;
        }
    }
    return true;
}

}  // namespace

// Whether a request's first decode publishes its prompt end and keeps writing
// past it (PublicationPoint::kOwnerContinues): the fused role with prefix
// caching, except at a prompt end the in-forward checkpoint makes dead
// (promptEndCheckpoint), which the first decode skips. The P role publishes
// its prompt end at finish, and the D role's prompt end arrived by transfer
// or was claimed. It reads only the prompt and where the request resumed, so
// every admission of the prompt decides as its first decode will.
bool Scheduler::firstDecodePublishesPromptEnd(const Request& request, std::int32_t resume_tokens) const {
    return config_.role == Role::kFused && !config_.disable_prefix_cache &&
           promptEndCheckpoint(request, resume_tokens) == 0;
}

// The point every admission of a request's prompt -- each chunk and a restore
// before the first decode -- reserves copy-in blocks for: the prompt end its
// first decode publishes and keeps writing past. Each admission reserves those
// of the slots whose blocks it allocates (CacheCoordinator::Admit), so the
// first admission, which prepays the prompt in full-history groups, holds
// them for those groups from then on. A dead prompt end has none: its first
// decode publishes no tail to move off, so no admission holds a block for it.
std::optional<CopyInPoint> Scheduler::promptEndCopyInPoint(const Request& request, std::int32_t resume_tokens) const {
    if (!firstDecodePublishesPromptEnd(request, resume_tokens)) {
        return std::nullopt;
    }
    return CopyInPoint{.tokens = request.PrefillSize()};
}

RequestProgress AdvanceRequestProgress(const Request& request, fsm::CacheProgress& cache_progress,
                                       std::int32_t num_computed_tokens, std::int32_t prefix_granularity,
                                       bool stream_completed_to_host, PublicationPoint point,
                                       bool allow_state_checkpoint, bool preserve_source_blocks,
                                       bool publish_to_cache) {
    if (!publish_to_cache) {
        // Without prefix caching no forward writes an in-forward checkpoint
        // (inForwardStateCheckpoint), so nothing is waiting to be published.
        _assert(cache_progress.state_checkpoint_tokens == 0 && cache_progress.state_checkpoint_blocks.empty(),
                "no in-forward State checkpoint is pending without prefix caching");
        return RequestProgress{.num_computed_tokens = num_computed_tokens};
    }
    const std::int32_t first_new_prefix_page = static_cast<std::int32_t>(cache_progress.prefix_hashes.size());
    const std::int32_t filled_prefix_pages = num_computed_tokens / prefix_granularity;
    if (filled_prefix_pages > first_new_prefix_page) {
        request.AppendPrefixHashes(cache_progress.prefix_hashes, filled_prefix_pages);
    }
    RequestProgress progress{.num_computed_tokens = num_computed_tokens};
    std::optional<TailPublication> tail;
    if (point != PublicationPoint::kChunk) {
        const std::string& prior =
            cache_progress.prefix_hashes.empty() ? std::string{} : cache_progress.prefix_hashes.back();
        tail = request.TailPublicationAt(num_computed_tokens, prior);
    }
    // A final point publishes the frontier's state even when its pages were
    // all published by an earlier step (a D request leaving at a page-aligned
    // frontier): the checkpoint is keyed by the last page's chain hash.
    // A retained in-forward checkpoint below is always eligible. Publishing
    // the live slot additionally requires a prefill-produced frontier (or an
    // unrestricted State group); an aligned decode state is not a checkpoint.
    const bool publish_state = allow_state_checkpoint && point != PublicationPoint::kChunk;
    const bool state_only = publish_state && !tail && !cache_progress.prefix_hashes.empty() &&
                            num_computed_tokens == filled_prefix_pages * prefix_granularity;
    // The in-forward State checkpoint a scheduled forward wrote is published
    // at the first point past it; its blocks move to the published holder,
    // which the returned spans view.
    cache_progress.published_state_checkpoint_blocks.clear();
    cache_progress.published_checkpoint_lifecycle.reset();
    std::int32_t state_checkpoint_pages = 0;
    if (auto checkpoint = cache_progress.TakeMaterializedCheckpoint(num_computed_tokens)) {
        _assert(checkpoint->tokens % prefix_granularity == 0, "an in-forward State checkpoint sits at a page boundary");
        state_checkpoint_pages = checkpoint->tokens / prefix_granularity;
        cache_progress.published_state_checkpoint_tokens = checkpoint->tokens;
        cache_progress.published_state_checkpoint_blocks = std::move(checkpoint->blocks);
        cache_progress.published_checkpoint_lifecycle = std::move(checkpoint->lifecycle);
    }

    if (first_new_prefix_page < static_cast<std::int32_t>(cache_progress.prefix_hashes.size()) || tail || state_only ||
        state_checkpoint_pages > 0) {
        progress.completed_pages = CompletedPages{
            .tokens = request.TokenSlice(0, num_computed_tokens),
            .prefix_hashes = cache_progress.prefix_hashes,
            .first_new_prefix_page = first_new_prefix_page,
            .tail = tail,
            .owner_tail = point == PublicationPoint::kOwnerContinues    ? OwnerTail::kCopiedIn
                          : point == PublicationPoint::kStateCheckpoint ? OwnerTail::kKept
                                                                        : OwnerTail::kFinal,
            .preserve_source_blocks = preserve_source_blocks,
            .publish_state = publish_state,
            .state_slot = cache_progress.prompt_end_rotated && num_computed_tokens == request.PrefillSize() ? 0 : 1,
            .state_checkpoint_pages = state_checkpoint_pages,
            .state_checkpoint_blocks = cache_progress.published_state_checkpoint_blocks,
            .checkpoint_lifecycle = cache_progress.published_checkpoint_lifecycle,
            .boundary_kind =
                point == PublicationPoint::kChunk ? CacheBoundaryKind::kChunk : CacheBoundaryKind::kEndpoint,
            .stream_completed_to_host = stream_completed_to_host,
        };
    }
    return progress;
}

namespace {

template <typename Event>
    requires(std::same_as<Event, fsm::SchedulePrefillFirstChunkEvent> || std::same_as<Event, fsm::SchedulePrefillEvent>)
PrefillOperation applyPrefillEvent(Request& request, Event& event, const CacheCoordinator& coordinator,
                                   std::span<const std::string> group_ids) {
    request.Apply(event);
    const PrefillInfo info = request.CurrentPrefillInfo();

    PrefillOperation operation;
    operation.request_id = request.Id();
    operation.request_pool_index = request.RequestPoolIndex();
    operation.input_length = info.extend_len;
    operation.prefill_length = request.PrefillSize();
    operation.input_ids = info.input_ids;
    operation.shifted_input_ids = info.shifted_input_ids;
    operation.extend_prefix_len = info.already_scheduled_len;
    operation.extend_replay_len = info.replay_len;
    fillBlockTables(operation, request, coordinator, group_ids);
    // The in-forward State checkpoint this forward writes: its position in
    // the chunk, and each State group's block as the row's third entry.
    const fsm::CacheProgress& cache_progress = request.CacheProgressRef();
    const std::int32_t checkpoint = cache_progress.state_checkpoint_tokens;
    if (checkpoint > info.already_scheduled_len && checkpoint < info.already_scheduled_len + info.extend_len) {
        operation.extend_state_checkpoint_len = checkpoint - info.already_scheduled_len;
        for (std::size_t i = 0; i < group_ids.size(); ++i) {
            if (const CacheBlockRef& block = cache_progress.state_checkpoint_blocks[i]) {
                operation.block_tables.at(group_ids[i]).checkpoint_page_id =
                    coordinator.Allocator(static_cast<std::int32_t>(i)).ResolveCacheBlockId(*block);
            }
        }
    }
    return operation;
}

DecodeOperation applyDecodeEvent(Request& request, fsm::ScheduleDecodeEvent event, std::int32_t decode_input_tokens,
                                 const CacheCoordinator& coordinator, std::span<const std::string> group_ids) {
    request.Apply(std::move(event));

    DecodeOperation operation{{
        .request_id = request.Id(),
        .request_pool_index = request.RequestPoolIndex(),
        .input_length = decode_input_tokens,
        .prefill_length = request.PrefillSize(),
    }};
    fillBlockTables(operation, request, coordinator, group_ids);
    return operation;
}

}  // namespace

Scheduler::AdmissionMatch Scheduler::matchPrefixAtAdmission(Request* request) {
    return matchPrefixAtAdmission(request, std::numeric_limits<std::int32_t>::max());
}

Scheduler::AdmissionMatch Scheduler::matchPrefixAtAdmission(Request* request, std::int32_t max_probe_tokens) {
    ProfileSpan profile_span{"Scheduler::matchPrefixAtAdmission"};
    // Only a first admission probes: a readmission copies the request's own
    // image back and matches nothing.
    _assert(request->Is<fsm::Submitted>(), "the admission probe is for a Submitted request");
    const auto probe = [this, request](const PromptPrefix& prompt) {
        if (config_.role == Role::kD) {
            return coordinator_.Prober().ProbeDecodePrefix(prompt, request->PrefillSize());
        }
        return coordinator_.Prober().ProbePromptPrefix(prompt);
    };
    AdmissionMatch match;
    // Without prefix caching nothing can match, so the prompt is not hashed.
    if (config_.disable_prefix_cache) {
        match.probe = probe(PromptPrefix{});
        return match;
    }
    const std::int32_t prefix_granularity = coordinator_.PrefixGranularity();
    // The final prompt token is always recomputed to produce logits. Some
    // consumers additionally require a larger prompt tail (for example, to
    // rebuild request-persistent state that is not stored in the KV cache).
    // Limit the probe itself so excluded hit pages are never claimed: admission
    // will allocate private writable pages for the replayed suffix. A request
    // may tighten the bound further (RequestSpec::max_cached_prefix_tokens) so
    // the positions it needs logits for are recomputed rather than matched.
    // The bound is in tokens: a hit may end at it exactly.
    const std::int32_t replay_tokens = std::max(config_.prefix_replay_tokens, 1);
    const std::int32_t max_cacheable_tokens = std::max(
        std::min({request->PrefillSize() - replay_tokens, request->MaxCachedPrefixTokens(), max_probe_tokens}), 0);
    // The last token is recomputed, so a page the prompt fills exactly can
    // never be hit -- except on the D role, whose prompt-end state check
    // needs the prompt's last page hashed when the prompt ends on it.
    const std::int32_t candidate_prefix_pages = config_.role == Role::kD
                                                    ? request->PrefillSize() / prefix_granularity
                                                    : std::max((request->PrefillSize() - 1) / prefix_granularity, 0);
    const auto hashes = request->PromptPrefixHashes().first(static_cast<std::size_t>(candidate_prefix_pages));
    match.candidate_prefix_hashes = hashes;
    auto& prepared_keys = request->GetIf<fsm::Submitted>()->admission.prefix_keys;
    if (!prepared_keys) {
        prepared_keys = coordinator_.Prober().PreparePrefixKeys(hashes);
    }
    // The KV walk stops at the probe bound; the D role also reads the prompt's
    // last page and its final tokens for the prompt-end state check.
    const PromptPrefix prompt{
        .prefix_hashes = hashes,
        .tokens = request->TokenSlice(0, request->PrefillSize()),
        .max_tokens = max_cacheable_tokens,
        .prepared_keys = prepared_keys,
    };
    match.probe = probe(prompt);
    // KV a shared L2 pool holds past its last checkpoint is a junction too:
    // the checkpoint cut there is where the next prompt sharing that KV, on
    // any rank, resumes. The proxy mirrors only the hit, so the reach comes
    // from the lookup's answer, which lies within the probe bound
    // (ApplySharedL2Answers).
    match.probe.host.kv_tokens =
        std::max(match.probe.host.kv_tokens, request->GetIf<fsm::Submitted>()->admission.shared_l2_kv_tokens);
    request->GetIf<fsm::Submitted>()->admission.cached_prefix_tokens =
        std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
    if (config_.role != Role::kD && coordinator_.Prober().EvictionStoresExtendPrefix(prompt, match.probe)) {
        match.waits_for_eviction_store = true;
        return match;
    }
    // Opt-in diagnostics deliberately walk more than matching needs. Emit
    // only a successful first admission, using the pre-admission snapshot.
    static const bool inspect_prefix = std::getenv("TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS") != nullptr;
    if (inspect_prefix) {
        const auto boundaries = coordinator_.Prober().InspectPrefixAvailability(prompt);
        std::string rows;
        for (const auto& boundary : boundaries) {
            if (!rows.empty()) {
                rows += ',';
            }
            rows += fmt::format("[{},{},{},{}]", boundary.tokens, boundary.device_missing, boundary.host_missing,
                                boundary.union_missing);
        }
        std::string group_names;
        for (const std::string& id : cache_group_ids_) {
            if (!group_names.empty()) {
                group_names += ',';
            }
            group_names += id;
        }
        std::string prompt_hashes;
        for (const std::string& hash : hashes) {
            if (!prompt_hashes.empty()) {
                prompt_hashes += ',';
            }
            prompt_hashes += hash;
        }
        match.prefix_diagnostic = fmt::format(
            "request={} prompt={} bound={} resumed={} kv={} groups={} hashes={} boundaries=[{}]", request->Id(),
            request->PrefillSize(), prompt.max_tokens,
            std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens),
            std::max(match.probe.device.kv_tokens, match.probe.host.kv_tokens), group_names, prompt_hashes, rows);
    }
    // The chain progress counts full pages only; a tail is a boundary, not a
    // hashed page.
    const std::int32_t hit_prefix_pages =
        std::max(match.probe.device.full_page_tokens, match.probe.host.full_page_tokens) / prefix_granularity;
    match.prefix_hashes = hashes.first(static_cast<std::size_t>(hit_prefix_pages));

    const std::int32_t extension_pages =
        std::max(match.probe.host.full_page_tokens - match.probe.device.full_page_tokens, 0) / prefix_granularity;
    const auto extension_begin = static_cast<std::size_t>(match.probe.device.full_page_tokens / prefix_granularity);
    match.extension_hashes = hashes.subspan(extension_begin, static_cast<std::size_t>(extension_pages));
    return match;
}

void Scheduler::recordAdmittedPages(ExecutionPlan& plan, const AdmissionResult& result) {
    RecordAdmittedPages(plan, cache_group_ids_, result);
}

std::optional<AdmissionResult> Scheduler::recordAdmission(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                          std::optional<AdmissionResult> admission) {
    if (!admission) {
        feedback.admission_failed = true;
        return std::nullopt;
    }
    recordAdmittedPages(plan, *admission);
    return admission;
}

std::optional<AdmissionResult> Scheduler::admitWithKvEventTracking(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                                   Request& request,
                                                                   std::span<const GroupDemand> demands,
                                                                   const RequestProgress& progress,
                                                                   std::optional<CopyInPoint> copy_in_point) {
    fsm::CacheProgress& cache_progress = request.CacheProgressRef();
    if (progress.completed_pages) {
        registerKvEventPublication(request, cache_progress.prefix_hashes, *progress.completed_pages);
    } else {
        registerKvEventPrefixPages(request, cache_progress.prefix_hashes,
                                   static_cast<std::int32_t>(cache_progress.prefix_hashes.size()),
                                   static_cast<std::int32_t>(cache_progress.prefix_hashes.size()));
    }
    const StepCopyIns copy_ins = StepCopyInsOf(request, progress, copy_in_point);
    const auto attempt = [&] {
        return recordAdmission(
            plan, feedback,
            coordinator_.Admit(coordinator_.Prober().ProbePrefix(std::span<const std::string>{}), demands, progress,
                               copy_ins.spent, copy_in_point, cache_progress.access_epoch,
                               /*session_id=*/{}, /*cache_group_id=*/{}));
    };
    std::optional<AdmissionResult> admission = attempt();
    if (!admission && !cache_progress.retained_input_checkpoint.empty()) {
        // Keeping an input for a later turn is optional. It must not stop
        // this request from obtaining the blocks its next forward needs.
        cache_progress.retained_input_checkpoint.clear();
        feedback.admission_failed = false;
        admission = attempt();
    }
    return admission;
}

std::optional<AdmissionResult> Scheduler::admitStep(ExecutionPlan& plan, AdmissionFeedback& feedback, Request& request,
                                                    StagedCacheProgress& staged, std::span<const GroupDemand> demands,
                                                    const RequestProgress& progress,
                                                    std::optional<CopyInPoint> copy_in_point) {
    if (std::optional<AdmissionResult> admission =
            admitWithKvEventTracking(plan, feedback, request, demands, progress, copy_in_point)) {
        return admission;
    }
    std::optional<AdmissionResult> admission =
        lone_requests_.AdmitStep(plan, request, staged, demands, progress, copy_in_point);
    feedback.admission_failed = !admission;
    return admission;
}

Scheduler::FirstChunkOutcome Scheduler::schedulePrefillFirstChunk(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                                  Request* request, std::int32_t remaining,
                                                                  std::int32_t decode_input_tokens,
                                                                  std::int64_t kv_token_limit,
                                                                  std::int32_t yield_tokens, bool must_complete,
                                                                  std::int32_t peer_landing_tokens) {
    ProfileSpan profile_span{"Scheduler::schedulePrefillFirstChunk"};
    // No admission is possible while slots are full. L3 preparation runs
    // independently before forward scheduling and needs no request slot.
    if (req_pool_allocator_.AvailableSlots() == 0) {
        return FirstChunkOutcome{};
    }
    // The D role's prompts are the peer's work, a peer landing's prefix the
    // holder's; every other first chunk is local.
    const fsm::PrefillSource source = config_.role == Role::kD  ? fsm::PrefillSource::kRemote
                                      : peer_landing_tokens > 0 ? fsm::PrefillSource::kPeer
                                                                : fsm::PrefillSource::kLocal;
    const std::int32_t prefix_granularity = coordinator_.PrefixGranularity();
    AdmissionMatch match = matchPrefixAtAdmission(request);
    // A peer landing resumes its local hit only at a page boundary, a block
    // boundary of every group: the block holding a tail hit's end would be
    // filled by the admission's copy or load as well as by the landing, and
    // the device's writes are not ordered with the reads'. A shorter probe
    // cuts the hit to the page boundary below, or further.
    if (source == fsm::PrefillSource::kPeer) {
        for (std::int32_t hit = std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
             hit % prefix_granularity != 0 && !match.waits_for_eviction_store;
             hit = std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens)) {
            match = matchPrefixAtAdmission(request, hit / prefix_granularity * prefix_granularity);
        }
    }
    if (match.waits_for_eviction_store) {
        // The ACK makes the segment visible. Re-probe then, without taking
        // pages or reporting a capacity failure while the copy is pending.
        return FirstChunkOutcome{};
    }

    const std::int32_t hit_tokens = std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
    // Where a landing ends: the whole prompt from the PD peer, a prefix from
    // a holder. A local hit that already reaches the holder's leaves nothing
    // to land.
    const std::int32_t landing_end = source == fsm::PrefillSource::kRemote ? request->PrefillSize()
                                     : source == fsm::PrefillSource::kPeer ? peer_landing_tokens
                                                                           : 0;
    if (source == fsm::PrefillSource::kPeer) {
        if (landing_end - hit_tokens < config_.peer_config->min_fetch_tokens) {
            request->peer_local_reason = landing_end <= hit_tokens ? "local_caught_up" : "below_min_fetch";
            return FirstChunkOutcome{};
        }
        if (landing_end > kv_token_limit) {
            request->peer_local_reason = "kv_budget";
            return FirstChunkOutcome{};
        }
    }
    // KV coverage beyond the state checkpoint the hit resumes from is the
    // junction: the first chunk is cut there so its natural checkpoint lands
    // where the KV is already cached.
    const std::int32_t kv_tokens = std::max(match.probe.device.kv_tokens, match.probe.host.kv_tokens);
    const std::int32_t junction_tokens = kv_tokens > hit_tokens ? kv_tokens : 0;
    _assert(junction_tokens == 0 || junction_tokens < request->PrefillSize(),
            "a junction lies inside the unmatched prompt");

    const std::int32_t unscheduled = request->PrefillSize() - hit_tokens;
    // A first chunk that cannot finish its prompt gives way to the whole
    // prompts carried behind it (prefill_chunk_yield_tokens); unchanged
    // without them.
    const auto local_chunk = [&](std::int32_t budget) {
        budget = static_cast<std::int32_t>(
            std::min<std::int64_t>(budget, std::max<std::int64_t>(0, kv_token_limit - hit_tokens)));
        return periodicCheckpointChunkTokens(
            config_, coordinator_, hit_tokens,
            PrefillChunkTokens(coordinator_, hit_tokens, /*resumes_hit=*/true, unscheduled, budget, junction_tokens),
            unscheduled, junction_tokens);
    };
    const std::int32_t unyielded_budget = remaining;
    if (source == fsm::PrefillSource::kLocal) {
        remaining =
            YieldingChunkBudget(coordinator_, hit_tokens, /*resumes_hit=*/true, unscheduled, remaining, yield_tokens);
    }
    remaining = static_cast<std::int32_t>(
        std::min<std::int64_t>(remaining, std::max<std::int64_t>(0, kv_token_limit - hit_tokens)));
    // A landing fills its span in one transfer; no junction cut can shorten
    // it.
    std::int32_t tokens_this_round =
        source != fsm::PrefillSource::kLocal
            ? landing_end - hit_tokens
            : periodicCheckpointChunkTokens(config_, coordinator_, hit_tokens,
                                            PrefillChunkTokens(coordinator_, hit_tokens, /*resumes_hit=*/true,
                                                               unscheduled, remaining, junction_tokens),
                                            unscheduled, junction_tokens);
    // The chunk gave way only if it ends before the one the whole budget
    // allowed: a junction or the KV limit may end both at the same place.
    if (source == fsm::PrefillSource::kLocal && remaining < unyielded_budget) {
        feedback.chunk_gave_way = tokens_this_round < local_chunk(unyielded_budget);
    }
    if (tokens_this_round == 0) {
        return FirstChunkOutcome{};
    }
    const std::int32_t after_tokens = hit_tokens + tokens_this_round;
    // Every admission on a decoding role (D, Fused) secures real headroom
    // before the prefill starts: the rest of the prompt plus decode room
    // that starts at one safe-step window and grows with each retraction
    // (Request::AdmissionHeadroom). Pages only -- the request still computes
    // one chunk per round, because the chunk size is a forward-pass limit
    // rather than a capacity one. The P role is exempt: it never decodes
    // locally and never retracts, so there is no decode room to prepay.
    const std::int32_t headroom = config_.role == Role::kP ? 0 : request->AdmissionHeadroom(kRetractionSafeSteps);
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator_.NumGroups()));
    // Whether another request holds pages. Alone, the request asks for what
    // max_single_request_tokens counts and waits for no release (below).
    const bool others_hold_pages = OthersHoldPages(requests_, *request);
    // The in-forward State checkpoint, when this chunk spans its boundary.
    const std::int32_t state_checkpoint =
        source == fsm::PrefillSource::kLocal
            ? inForwardStateCheckpoint(checkpoints_.production, config_, coordinator_, request->PrefillSize())
            : 0;
    auto checkpoint_plan = PlanCheckpointMaterialization(
        state_checkpoint, hit_tokens, tokens_this_round, junction_tokens, config_.max_scheduled_tokens,
        coordinator_.PrefixGranularity(), checkpoints_.production, config_.cache_groups);
    tokens_this_round = checkpoint_plan.chunk_tokens;
    bool writes_checkpoint = checkpoint_plan.NeedsExtraOutput();
    // The first chunk's demands for a chunk of `tokens`, with or without an
    // in-forward State checkpoint.
    const auto chunk_demands = [&](const CheckpointMaterializationPlan& materialization) {
        const auto tokens = materialization.chunk_tokens;
        // Sliding-window prepay (docs/design/scheduler.md §1). A remote
        // landing has no later local chunk: the peer fills the whole prompt.
        const std::int32_t later_chunk_tokens = source != fsm::PrefillSource::kRemote ? unscheduled - tokens : 0;
        // Only beside another page holder. Any holder, not only one sharing
        // the hit: hit pages may become shared after this admission.
        const bool prepays = (hit_tokens > 0 || later_chunk_tokens > 0) && others_hold_pages;
        const PrefillReserve reserve{
            .decode_input_tokens = decode_input_tokens,
            .completes_prefill = tokens == unscheduled,
            .prompt_headroom_tokens = headroom > 0 ? unscheduled - tokens + headroom : 0,
            .swa_hit_tokens = prepays ? hit_tokens : 0,
            .swa_later_chunk_tokens = prepays ? later_chunk_tokens : 0,
            .swa_prompt_after_hit_tokens = unscheduled,
        };
        // Every State table starts as [checkpoint or zero state, fresh] for a
        // local chunk, which reads slot 0 and writes slot 1; the PD peer's
        // landing fills slot 1 and reads nothing, so it leaves slot 0 null
        // unless the prompt-end checkpoint was claimed. A holder's landing
        // fills slot 1 as a local chunk's forward would, and the next chunk
        // rotates it in.
        std::vector<GroupDemand> demands = MakeGroupDemands(
            tables, config_.cache_groups, GroupDemand{.extent = DenseGrowth{tokens}},
            StateStep{.kind = source == fsm::PrefillSource::kRemote ? StateStep::Kind::kLand : StateStep::Kind::kRotate,
                      .checkpoint = false});
        materialization.ApplyOutputDemand(demands);
        ReservePrefillDemands(demands, config_.cache_groups, reserve);
        if (source != fsm::PrefillSource::kLocal) {
            // A full-history group's blocks up to the landing's end land
            // whole and are not zeroed (GroupDemand::landed_tokens). Cached
            // windows already own the hit's blocks, including a fresh partial
            // tail block. Replayable windows own no hit blocks: the peer must
            // fill their whole retained suffix.
            for (std::size_t i = 0; i < demands.size(); ++i) {
                const CacheGroupConfig& group = config_.cache_groups[i];
                if (group.attn_kind == AttnKind::kFull) {
                    demands[i].landed_tokens = landing_end;
                } else if (group.attn_kind == AttnKind::kSlidingWindow) {
                    const std::int32_t block_granularity =
                        coordinator_.GroupBlockGranularity(static_cast<std::int32_t>(i));
                    const std::int32_t hit_blocks = group.replayable ? 0 : CeilDiv(hit_tokens, block_granularity);
                    const std::int32_t retained_begin = std::max(0, landing_end - *group.sliding_window_tokens + 1);
                    demands[i].extent = SparseSuffix{
                        .extent_tokens = landing_end,
                        .first_block = std::max(hit_blocks, retained_begin / block_granularity),
                        .head_blocks =
                            group.sink_tokens / block_granularity + (group.sink_tokens % block_granularity != 0),
                    };
                }
            }
        }
        return demands;
    };
    // A carried prompt runs whole or waits: one this budget or its shaping
    // would leave incomplete is not admitted, and that is no capacity failure.
    if (must_complete && tokens_this_round != unscheduled) {
        return FirstChunkOutcome{};
    }
    // Accounting only, read before Admit takes the probe: what a Host suffix
    // adds when it carries the hit past the Device's own boundary (even when
    // it adds only a State checkpoint over Device KV).
    const bool host_won = match.probe.host.num_common_tokens > match.probe.device_only_hit_tokens;
    const std::int32_t host_gain_tokens = host_won ? hit_tokens - match.probe.device_only_hit_tokens : 0;
    // First admission has computed nothing to publish or reclaim. A failed
    // admission changes nothing; one that cannot also hold the in-forward
    // checkpoint's block ends the chunk at the boundary instead, so the next
    // chunk's admission publishes its live slot there, at the cost of a
    // round (a cache this full keeps no spare block). That optional block
    // never makes blocks leave one by one (docs/design/scheduler.md §1.4).
    // A prompt computed here reserves the copy-in blocks of its prompt end with
    // the blocks they serve, unless the prompt end is dead for a request
    // resuming at the hit. That includes a holder's landing: the rest of the
    // prompt computes here and its first decode publishes the prompt end, and
    // the landing's admission may prepay the tail's block. The PD peer's
    // landing computes no prompt here.
    const std::optional<CopyInPoint> copy_in_point =
        source != fsm::PrefillSource::kRemote ? promptEndCopyInPoint(*request, hit_tokens) : std::nullopt;
    // Read before the lone-request hand-over below may take the probe.
    const std::int32_t probed_device_full_page_tokens = match.probe.device.full_page_tokens;
    std::optional<AdmissionResult> admission;
    if (writes_checkpoint) {
        ++checkpoint_stats_->planned;
        admission = coordinator_.Admit(PrefixProbe{match.probe}, chunk_demands(checkpoint_plan), RequestProgress{},
                                       /*copy_in_blocks=*/{}, copy_in_point, /*request_access_epoch=*/std::nullopt,
                                       request->SessionId(), request->CacheGroupId());
        if (!admission && must_complete) {
            // Ending at the checkpoint would leave a carried prompt
            // incomplete: it waits, as for any block that does not fit.
            feedback.admission_failed = true;
            return FirstChunkOutcome{};
        }
        if (!admission) {
            ++checkpoint_stats_->chunk_end_fallbacks;
            checkpoint_plan = checkpoint_plan.WithoutExtraOutput();
            writes_checkpoint = checkpoint_plan.NeedsExtraOutput();
            tokens_this_round = checkpoint_plan.chunk_tokens;
        }
    }
    if (!admission) {
        const std::vector<GroupDemand> demands = chunk_demands(checkpoint_plan);
        admission = coordinator_.Admit(PrefixProbe{match.probe}, demands, RequestProgress{},
                                       /*copy_in_blocks=*/{}, copy_in_point, /*request_access_epoch=*/std::nullopt,
                                       request->SessionId(), request->CacheGroupId());
        if (!admission) {
            admission = lone_requests_.AdmitFirstChunk(plan, *request, std::move(match.probe), demands, copy_in_point);
        }
    }
    if (!admission) {
        feedback.admission_failed = true;
        return FirstChunkOutcome{};
    }
    registerKvEventPrefixPages(*request, match.candidate_prefix_hashes, 0,
                               static_cast<std::int32_t>(match.candidate_prefix_hashes.size()));
    request->HoldSessionAccess(std::move(admission->session_access));
    const bool completes_prefill = tokens_this_round == unscheduled;
    const std::int32_t decode_reserve = completes_prefill ? decode_input_tokens : 0;
    // Every Host hit is an entry the admission acquired in the same step, so
    // the admitted prefix is the probed one.
    _assert(std::max(admission->device_prefix_tokens, admission->host_prefix_tokens) == hit_tokens,
            "an admission claims exactly the prefix it probed");
    _assert(admission->junction_tokens == junction_tokens, "the junction changed between probe and admission");
    // A landing fills its destinations whole, unordered with the plan's
    // device work: none is zeroed, and none is a copy or load destination.
    std::vector<PeerPage> peer_destinations;
    if (source == fsm::PrefillSource::kPeer) {
        peer_destinations = peerLandingDestinations(tables, hit_tokens, landing_end);
        excludeLandedPages(*admission, peer_destinations);
    }
    recordAdmittedPages(plan, *admission);
    // host_prefix_tokens is a boundary: the Host loads the KV that lies beyond
    // the Device's prefix (0 when only checkpoints come from Host), and
    // nothing when the Device won.
    const std::int32_t host_hit_tokens = std::max(admission->host_prefix_tokens - admission->device_prefix_tokens, 0);
    if (!match.prefix_diagnostic.empty()) {
        spdlog::info("[PrefixCacheDiagnostic] {} device_hit_tokens={} host_hit_tokens={} host_gain_tokens={}",
                     match.prefix_diagnostic, hit_tokens - host_hit_tokens, host_hit_tokens, host_gain_tokens);
    }
    if (source == fsm::PrefillSource::kPeer) {
        request->pending_peer_hit = Request::PeerPrefixHit{hit_tokens, host_hit_tokens, landing_end};
    } else {
        prefix_hit_stats_.prompt_tokens += request->PrefillSize();
        prefix_hit_stats_.device_hit_tokens += hit_tokens - host_hit_tokens;
        prefix_hit_stats_.host_hit_tokens += host_hit_tokens;
    }
    prefix_hit_stats_.host_gain_tokens += host_gain_tokens;
    prefix_hit_stats_.unresumable_kv_tokens += junction_tokens > 0 ? junction_tokens - hit_tokens : 0;

    if (!match.extension_hashes.empty()) {
        // The Host-warm H2D destinations of full pages are filled on Host
        // already; publish them on the Device now (the layer-wise load makes
        // the bytes available before any forward reads them). A Host tail is
        // loaded into the hitter's private page and stays unpublished.
        const std::int32_t first_extension_prefix_page = probed_device_full_page_tokens / prefix_granularity;
        for (std::size_t i = 0; i < match.extension_hashes.size(); ++i) {
            coordinator_.CacheFullBlocks(
                tables, std::span<const std::string>(match.extension_hashes).subspan(i, 1), admission->access_epoch,
                first_extension_prefix_page + static_cast<std::int32_t>(i), CacheBoundaryKind::kChunk);
        }
    }
    fsm::CacheProgress cache_progress{
        .prefix_hashes = std::vector<std::string>(match.prefix_hashes.begin(), match.prefix_hashes.end()),
        .access_epoch = admission->access_epoch,
        .junction_tokens = admission->junction_tokens,
        .resumed_tail_hash = admission->resumed_tail_hash
                                 ? std::optional<std::string>{admission->resumed_tail_hash->ToString()}
                                 : std::nullopt,
        .resume_tokens = hit_tokens,
    };
    // Checkpoint demotion counts the first admissions that resume at each
    // page boundary: one more than a conversation's own makes it shared
    // (demoteSupersededCheckpoint).
    const std::int32_t resumed_pages = cache_progress.resume_tokens / prefix_granularity;
    if (checkpoint_lineage_ && resumed_pages > 0 && cache_progress.resume_tokens % prefix_granularity == 0 &&
        resumed_pages <= static_cast<std::int32_t>(cache_progress.prefix_hashes.size())) {
        checkpoint_lineage_->NoteResume(
            ContentHash{cache_progress.prefix_hashes[static_cast<std::size_t>(resumed_pages) - 1]});
    }
    if (writes_checkpoint) {
        cache_progress.state_checkpoint_tokens = state_checkpoint;
        cache_progress.checkpoint_lifecycle =
            std::make_shared<CheckpointLifecycle>(checkpoint_stats_, coordinator_.NumStateGroups());
        cache_progress.state_checkpoint_blocks = std::move(admission->state_checkpoint_blocks);
    }
    if (state_checkpoint > 0 && hit_tokens >= state_checkpoint) {
        cache_progress.retained_input_checkpoint =
            coordinator_.RetainInputCheckpoint(cache_progress.prefix_hashes, state_checkpoint);
    }
    return FirstChunkOutcome{.state_prefix_cached = admission->state_prefix_cached,
                             .event =
                                 fsm::SchedulePrefillFirstChunkEvent{
                                     tokens_this_round,
                                     decode_reserve,
                                     &req_pool_allocator_,
                                     source,
                                     &coordinator_,
                                     std::move(tables),
                                     hit_tokens,
                                     std::move(cache_progress),
                                     std::move(admission->copy_in_blocks),
                                     std::move(admission->load_pairs),
                                     // The P role holds a completed prompt until its result lands: the
                                     // remote decode that hands it off carries the bootstrap token.
                                     config_.role == Role::kP,
                                 },
                             .peer_destinations = std::move(peer_destinations)};
}

std::optional<fsm::SchedulePrefillEvent> Scheduler::schedulePrefill(
    ExecutionPlan& plan, AdmissionFeedback& feedback, Request* request, std::int32_t remaining,
    std::int32_t reserve_num_tokens_in_next_schedule_event, std::int64_t kv_token_limit, std::int32_t yield_tokens) {
    ProfileSpan profile_span{"Scheduler::schedulePrefill"};
    const std::int32_t unscheduled = request->UnscheduledPrefillSize();
    const std::int32_t first_pos = request->PrefillSize() - unscheduled;
    // As for a first chunk: a chunk that cannot finish gives way to the
    // whole prompts carried behind it.
    fsm::CacheProgress& cache_progress = request->CacheProgressRef();
    const std::int32_t state_checkpoint =
        inForwardStateCheckpoint(checkpoints_.production, config_, coordinator_, request->PrefillSize());
    // The chunk a budget gives: cut at the KV limit, a junction, and toward
    // an in-forward State checkpoint. 0 when no chunk fits.
    const auto chunk = [&](std::int32_t budget) {
        budget = static_cast<std::int32_t>(
            std::min<std::int64_t>(budget, std::max<std::int64_t>(0, kv_token_limit - first_pos)));
        const std::int32_t tokens =
            periodicCheckpointChunkTokens(config_, coordinator_, first_pos,
                                          PrefillChunkTokens(coordinator_, first_pos, /*resumes_hit=*/false,
                                                             unscheduled, budget, cache_progress.junction_tokens),
                                          unscheduled, cache_progress.junction_tokens);
        return tokens == 0
                   ? 0
                   : PlanCheckpointMaterialization(state_checkpoint, first_pos, tokens, cache_progress.junction_tokens,
                                                   config_.max_scheduled_tokens, coordinator_.PrefixGranularity(),
                                                   checkpoints_.production, config_.cache_groups)
                         .chunk_tokens;
    };
    const std::int32_t yielding =
        YieldingChunkBudget(coordinator_, first_pos, /*resumes_hit=*/false, unscheduled, remaining, yield_tokens);
    std::int32_t prefill_tokens = chunk(yielding);
    if (prefill_tokens == 0) {
        return std::nullopt;
    }
    // As for a first chunk: it gave way only if it ends before the chunk the
    // whole budget allowed.
    if (yielding < remaining) {
        feedback.chunk_gave_way = prefill_tokens < chunk(remaining);
    }
    auto checkpoint_plan = PlanCheckpointMaterialization(
        state_checkpoint, first_pos, prefill_tokens, cache_progress.junction_tokens, config_.max_scheduled_tokens,
        coordinator_.PrefixGranularity(), checkpoints_.production, config_.cache_groups);
    bool writes_checkpoint = checkpoint_plan.NeedsExtraOutput();
    // The chunk that ended at the junction publishes its natural checkpoint
    // there: its state, under the tail's hash, but not the KV the junction
    // has cached already (PublicationPoint::kStateCheckpoint). So does one
    // that happened to end at the in-forward checkpoint's boundary, and one
    // that ended where a periodic checkpoint is due
    // (SchedulerConfig::state_checkpoint_chunk_interval); every other chunk
    // end publishes only its completed full pages.
    const bool ends_at_junction = cache_progress.junction_tokens > 0 && first_pos == cache_progress.junction_tokens;
    const bool ends_at_state_checkpoint = state_checkpoint > 0 && first_pos == state_checkpoint;
    const bool ends_at_periodic_checkpoint = endsAtPeriodicCheckpoint(config_, coordinator_, cache_progress, first_pos);
    StagedCacheProgress staged{cache_progress};
    if (first_pos >= cache_progress.junction_tokens) {
        cache_progress.junction_tokens = 0;
    }
    if (ends_at_state_checkpoint) {
        cache_progress.published_state_checkpoint_tokens = state_checkpoint;
    }
    const RequestProgress progress = AdvanceRequestProgress(
        *request, cache_progress, request->NumComputedTokens(), coordinator_.PrefixGranularity(),
        config_.StreamsDeviceCacheToHost(),
        ends_at_junction || ends_at_state_checkpoint || ends_at_periodic_checkpoint ? PublicationPoint::kStateCheckpoint
                                                                                    : PublicationPoint::kChunk,
        /*allow_state_checkpoint=*/true, /*preserve_source_blocks=*/config_.role == Role::kP,
        /*publish_to_cache=*/config_.PublishesCompletedPages());

    std::vector<BlockTable>& tables = request->BlockTablesRef();
    // A chunk reads the state its predecessor wrote (slot 1 -> slot 0) and
    // writes a fresh slot 1. The prompt headroom was prepaid at first-chunk
    // admission.
    const auto chunk_demands = [&](const CheckpointMaterializationPlan& materialization) {
        const auto tokens = materialization.chunk_tokens;
        std::vector<GroupDemand> demands =
            MakeGroupDemands(tables, config_.cache_groups, GroupDemand{.extent = DenseGrowth{tokens}},
                             StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = false});
        materialization.ApplyOutputDemand(demands);
        ReservePrefillDemands(demands, config_.cache_groups,
                              PrefillReserve{
                                  .decode_input_tokens = reserve_num_tokens_in_next_schedule_event,
                                  .completes_prefill = tokens == unscheduled,
                                  .prompt_headroom_tokens = 0,
                              });
        return demands;
    };
    // The prompt end's copy-in blocks of the slots this chunk allocates.
    const std::optional<CopyInPoint> copy_in_point = promptEndCopyInPoint(*request, cache_progress.resume_tokens);
    // As for a first chunk: without room for the in-forward checkpoint's
    // block the chunk ends at the boundary instead.
    std::optional<AdmissionResult> admission;
    if (writes_checkpoint) {
        ++checkpoint_stats_->planned;
        AdmissionFeedback checkpoint_feedback;
        admission = admitWithKvEventTracking(plan, checkpoint_feedback, *request, chunk_demands(checkpoint_plan),
                                             progress, copy_in_point);
        if (!admission) {
            ++checkpoint_stats_->chunk_end_fallbacks;
            checkpoint_plan = checkpoint_plan.WithoutExtraOutput();
            writes_checkpoint = checkpoint_plan.NeedsExtraOutput();
            prefill_tokens = checkpoint_plan.chunk_tokens;
        }
    }
    if (!admission) {
        admission =
            admitStep(plan, feedback, *request, staged, chunk_demands(checkpoint_plan), progress, copy_in_point);
    }
    if (!admission) {
        return std::nullopt;
    }
    staged.Commit();
    // The periodic checkpoint counts only once this admission publishes it:
    // a step that does not fit may still commit its progress with the pages
    // published alone (LoneRequestRecovery::publishCompletedPagesFirst), and
    // its retry at the same frontier must still find the checkpoint due.
    if (ends_at_periodic_checkpoint) {
        cache_progress.chunk_state_checkpoint_tokens = first_pos;
    }
    holdCopyInBlocks(request->CopyInBlocksRef(), std::move(admission->copy_in_blocks));
    const bool completes_prefill = prefill_tokens == unscheduled;
    const std::int32_t decode_reserve = completes_prefill ? reserve_num_tokens_in_next_schedule_event : 0;
    if (writes_checkpoint) {
        cache_progress.state_checkpoint_tokens = state_checkpoint;
        cache_progress.checkpoint_lifecycle =
            std::make_shared<CheckpointLifecycle>(checkpoint_stats_, coordinator_.NumStateGroups());
        cache_progress.state_checkpoint_blocks = std::move(admission->state_checkpoint_blocks);
    }
    if (state_checkpoint > 0 && (ends_at_state_checkpoint ||
                                 (progress.completed_pages && progress.completed_pages->state_checkpoint_pages > 0))) {
        cache_progress.retained_input_checkpoint =
            coordinator_.RetainInputCheckpoint(cache_progress.prefix_hashes, state_checkpoint);
    }
    return fsm::SchedulePrefillEvent{prefill_tokens, decode_reserve, config_.role == Role::kP};
}

std::optional<fsm::ScheduleDecodeEvent> Scheduler::scheduleDecode(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                                  Request* request) {
    DecodeSlotIndex decode_slot;
    fsm::ForwardResources& resources = request->ForwardResourcesRef();
    if (config_.role == Role::kD && !resources.decode_slot.valid()) {
        if (decode_slots_.AvailableSlots() == 0) {
            return std::nullopt;  // Execution admission, not a KV capacity failure.
        }
        decode_slot = decode_slots_.Allocate();
    }
    std::vector<BlockTable>& tables = resources.block_tables;
    const std::int32_t num_computed_tokens = request->NumComputedTokens();
    std::int32_t reserve_tokens = request->ReserveNumTokensInNextScheduleEvent();
    if (config_.decode_input_tokens > 1) {
        const std::int32_t decode_width = std::max(config_.decode_input_tokens, reserve_tokens);
        const std::int32_t pending_decode_tokens =
            request->Is<fsm::Decoding>()
                ? std::min(request->ResultsInFlight(), config_.overlap_schedule_depth) * config_.decode_input_tokens
                : 0;
        // Every token-spanned group covers the same logical extent. Reuse
        // reserved speculative slots after a prefill interrupts decode instead
        // of charging another verify span on every restart.
        const std::int64_t verify_end = std::int64_t{num_computed_tokens} + pending_decode_tokens + decode_width;
        // Draft writes land in the next verify window up to the token limit; admission covers none without a budget.
        const std::int64_t draft_end =
            request->HasDeclaredBudget()
                ? std::min({verify_end + CapacityModel::DraftWindowTokens(config_), request->TokenLimit(),
                            std::int64_t{std::numeric_limits<std::int32_t>::max()}})
                : verify_end;
        const std::int32_t decode_end =
            CheckedInt32(std::max(verify_end, draft_end), "a decode window exceeds int32 token positions");
        std::int32_t reserved_end = decode_end;
        for (std::int32_t i = 0; i < coordinator_.NumGroups(); ++i) {
            if (coordinator_.GroupIsState(static_cast<std::size_t>(i))) {
                continue;
            }
            // The table's capacity, blocks * granularity, can pass INT32_MAX.
            const BlockTable& table = tables[static_cast<std::size_t>(i)];
            reserved_end = CheckedInt32(std::int64_t{table.NumBlocks()} * coordinator_.GroupBlockGranularity(i) -
                                        table.AvailableTokens());
            break;
        }
        reserve_tokens = std::max(decode_end - reserved_end, 0);
    }
    // The first decode on the fused role is the owner's prompt end: the
    // partial page and the state are published and the owner moves to fresh
    // blocks (the state by rotation: the first decode reads slot 0 and writes
    // the fresh slot 1). The P and D roles publish at finish only -- the P
    // never writes again, the D's prompt-end state arrived by transfer or was
    // claimed. This delivers the preceding prefill's checkpoints; decode
    // never creates an in-forward checkpoint. Every later decode writes slot
    // 1 in place and lets slot 0 go. Restricted groups cannot publish that
    // decode-produced live state at finish or retraction either. With the
    // in-forward checkpoint, a fused prompt end its pre-tail State checkpoint
    // makes dead (promptEndCheckpoint) is such a later decode instead: no
    // tail and no prompt-end state are published, the partial page stays the
    // owner's and the state is written in place. Its admissions reserved no
    // copy-in block for it, so it is skipped even if that checkpoint has left
    // the cache since.
    const bool first_decode = request->Is<fsm::PrefillDone>();
    fsm::CacheProgress& cache_progress = resources.cache_progress;
    const bool prompt_end = first_decode && firstDecodePublishesPromptEnd(*request, cache_progress.resume_tokens);
    const StateStep state_step{prompt_end                                 ? StateStep::Kind::kRotate
                               : first_decode && config_.role == Role::kD ? StateStep::Kind::kKeep
                                                                          : StateStep::Kind::kRelease};
    // Without publication the chain never grows, so no page completes a
    // publication point.
    const bool completed_page =
        config_.PublishesCompletedPages() && num_computed_tokens / coordinator_.PrefixGranularity() >
                                                 static_cast<std::int32_t>(cache_progress.prefix_hashes.size());
    const bool completed_checkpoint =
        cache_progress.state_checkpoint_tokens > 0 && num_computed_tokens >= cache_progress.state_checkpoint_tokens;
    // Between publication points, consuming an existing reserve cannot fail
    // and does not change the hash chain, so it needs no admission.
    if (!completed_page && !completed_checkpoint && state_step.kind != StateStep::Kind::kRotate &&
        canConsumeReservedTokensInPlace(coordinator_, tables, reserve_tokens, num_computed_tokens)) {
        coordinator_.ConsumeReservedTokens(tables, reserve_tokens);
        if (state_step.kind == StateStep::Kind::kRelease) {
            coordinator_.ReleaseStateInputs(tables);
        }
        cache_progress.published_state_checkpoint_blocks.clear();
        return fsm::ScheduleDecodeEvent{config_.decode_input_tokens, std::move(decode_slot)};
    }

    StagedCacheProgress staged{cache_progress};
    const RequestProgress progress =
        AdvanceRequestProgress(*request, cache_progress, num_computed_tokens, coordinator_.PrefixGranularity(),
                               config_.StreamsDeviceCacheToHost() && first_decode,
                               prompt_end ? PublicationPoint::kOwnerContinues : PublicationPoint::kChunk,
                               /*allow_state_checkpoint=*/coordinator_.CheckpointGranularity() == 1 || prompt_end,
                               /*preserve_source_blocks=*/config_.role == Role::kP,
                               /*publish_to_cache=*/config_.PublishesCompletedPages());

    std::vector<GroupDemand> demands =
        MakeGroupDemands(tables, config_.cache_groups, GroupDemand{.extent = DenseGrowth{reserve_tokens}}, state_step);
    // The first decode spends the prompt end's copy-in blocks; a decode
    // reserves none.
    if (!admitStep(plan, feedback, *request, staged, demands, progress, /*copy_in_point=*/std::nullopt)) {
        // Deferred decode allocation rests on a prompt's remote decode
        // taking no block: the Decode node allocated because the prompt
        // holds every page it needs. The prompt stays as it is and is tried
        // again; its Decode node's waiting timeout ends it.
        if (auto* done = request->GetIf<fsm::PrefillDone>();
            done != nullptr && config_.decode_allocation_policy == SchedulerConfig::DecodeAllocationPolicy::kDeferred &&
            !std::exchange(done->remote_decode_failure_logged, true)) {
            spdlog::error(
                "[Scheduler] deferred decode allocation: the remote decode of request {} ({} prompt tokens) was "
                "not admitted: it asked for {} more tokens{}{} with {} of {} Device LCM blocks empty; the prompt "
                "keeps its pages until its decode node gives up",
                request->Id(), request->PrefillSize(), reserve_tokens,
                completed_page ? ", a completed page's publication" : "",
                completed_checkpoint ? ", a State checkpoint" : "", EmptyLcmBlocks(), TotalLcmBlocks());
        }
        return std::nullopt;
    }
    staged.Commit();
    ++decode_admissions_;
    if (prompt_end) {
        cache_progress.prompt_end_rotated = true;
    }

    if (first_decode && cache_progress.retained_input_checkpoint.empty()) {
        const std::int32_t checkpoint =
            inForwardStateCheckpoint(checkpoints_.production, config_, coordinator_, request->PrefillSize());
        if (checkpoint > 0) {
            cache_progress.retained_input_checkpoint =
                coordinator_.RetainInputCheckpoint(cache_progress.prefix_hashes, checkpoint);
        }
    }
    return fsm::ScheduleDecodeEvent{config_.decode_input_tokens, std::move(decode_slot)};
}

LoadBackOperation Scheduler::startPrefixLoad(Request& request, std::vector<BlockTransfer> load_pairs) {
    LoadBackOperation operation = tier_transfers_.StartPrefixLoad(std::move(load_pairs));
    const ReqPoolIndex& slot = request.ForwardResourcesRef().req_pool_index;
    operation.request_id = request.Id();
    operation.telemetry.admission_id = request.AdmissionId();
    operation.telemetry.request_pool_index = slot.slot_;
    operation.telemetry.slot_generation = slot.generation();
    if (cache_event_sink_) {
        cache_event_sink_->OnPrefixLoadScheduled(operation);
    }
    return operation;
}

PrefillOperation Scheduler::applyEventAndBuildOperation(Request* request, fsm::SchedulePrefillFirstChunkEvent event,
                                                        std::vector<LoadBackOperation>& load_back_operations) {
    // The event consumes the Submitted state and with it any L3 Ready hold:
    // the admission's load pairs, and then the ordinary H2D ticket, own the
    // Host sources.
    PrefillOperation operation = applyPrefillEvent(*request, event, coordinator_, cache_group_ids_);
    std::vector<BlockTransfer> load_pairs = event.TakeLoadPairs();
    if (!load_pairs.empty()) {
        load_back_operations.push_back(startPrefixLoad(*request, std::move(load_pairs)));
    }
    return operation;
}

PrefillOperation Scheduler::applyEventAndBuildOperation(Request* request, fsm::SchedulePrefillEvent event) {
    return applyPrefillEvent(*request, event, coordinator_, cache_group_ids_);
}

DecodeOperation Scheduler::applyEventAndBuildOperation(Request* request, fsm::ScheduleDecodeEvent event) {
    // A decode op carries its token when its executor cannot otherwise know
    // it: the D side's first decode (the token crossed the wire with
    // RemotePrefillDoneEvent), the P side's remote decode (the peer sends it
    // on as the bootstrap token, and the P grammar holds the op until the
    // result lands), and the first decode after a restore on any role (the
    // request sits in a new slot; the capture its last forward left belongs
    // to the slot it was retracted from). Otherwise fused stays -1 on
    // purpose: overlap plans the decode BEFORE the result lands, and the
    // device fills the input from its in-flight capture. A restored request
    // is quiescent at its first decode, so LastToken() is the landed input.
    const bool needs_bootstrap_token = request->Is<fsm::PrefillDone>() && config_.role != Role::kFused;
    const bool needs_explicit_token = needs_bootstrap_token || request->ResumedByRestore();
    const std::int32_t explicit_token = needs_explicit_token ? request->LastToken() : -1;
    std::vector<std::int32_t> spec_candidate_ids =
        config_.role == Role::kP && needs_bootstrap_token ? request->TakeSpecCandidates() : std::vector<std::int32_t>{};
    // The event builds a fresh Decoding, so the restore marker is consumed here.
    DecodeOperation operation =
        applyDecodeEvent(*request, std::move(event), config_.decode_input_tokens, coordinator_, cache_group_ids_);
    if (needs_explicit_token) {
        operation.decode_input_id = explicit_token;
        operation.spec_candidate_ids = std::move(spec_candidate_ids);
    }
    return operation;
}

std::optional<PrefillOperation> Scheduler::schedulePrefillCandidate(ExecutionPlan& plan, AdmissionFeedback& feedback,
                                                                    Request* request, std::int32_t token_budget,
                                                                    std::int32_t decode_reserve,
                                                                    std::vector<LoadBackOperation>& load_backs,
                                                                    std::int32_t kv_page_budget,
                                                                    std::int32_t yield_tokens, bool must_complete) {
    const std::int64_t kv_token_limit = config_.max_kv_page_num == 0 || config_.role == Role::kD
                                            ? std::numeric_limits<std::int64_t>::max()
                                            : static_cast<std::int64_t>(kv_page_budget) * config_.prefix_granularity;
    if (request->Is<fsm::Prefilling>()) {
        _assert(!must_complete, "only a Submitted prompt is carried whole");
        if (auto event =
                schedulePrefill(plan, feedback, request, token_budget, decode_reserve, kv_token_limit, yield_tokens)) {
            return applyEventAndBuildOperation(request, std::move(*event));
        }
        return std::nullopt;
    }
    const bool local_over_peer = adaptive_device_peer_ && request->GetIf<fsm::Submitted>() &&
                                 request->GetIf<fsm::Submitted>()->admission.peer_hit.has_value();
    FirstChunkOutcome outcome = schedulePrefillFirstChunk(plan, feedback, request, token_budget, decode_reserve,
                                                          kv_token_limit, yield_tokens, must_complete,
                                                          /*peer_landing_tokens=*/0);
    if (outcome.event) {
        if (local_over_peer && !request->peer_local_reason) request->peer_local_reason = "local_scheduled_first";
        const auto* reason = std::exchange(request->peer_local_reason, nullptr);
        if (reason) plan.peer_local_choices.emplace_back(request->Id(), reason);
        const auto holder_tokens =
            local_over_peer ? request->GetIf<fsm::Submitted>()->admission.peer_hit->num_tokens : 0;
        PrefillOperation operation = applyEventAndBuildOperation(request, std::move(*outcome.event), load_backs);
        if (local_over_peer) {
            spdlog::debug("[PeerChoice] rid={} local reason={} local_tokens={} holder_tokens={}", request->Id(), reason,
                          operation.extend_prefix_len, holder_tokens);
        }
        operation.state_prefix_cached = outcome.state_prefix_cached;
        return operation;
    }
    return std::nullopt;
}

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
Scheduler::VictimChoice Scheduler::chooseVictim(std::span<Request* const> candidates, bool ignore_exemption) const {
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
        std::int32_t releasable_blocks;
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
                DecodeCandidate{request, coordinator_.NumNewlyReleasableLcmBlocks(request->BlockTablesRef())});
        }
    }
    std::ranges::stable_sort(ranked,
                             [](const Request* a, const Request* b) { return a->TokenSize() > b->TokenSize(); });
    const auto decode_rank = [](const DecodeCandidate& candidate) {
        return std::tuple{-candidate.releasable_blocks, candidate.request->GeneratedTokens(), candidate.request->Id()};
    };
    std::ranges::stable_sort(decodes, [&decode_rank](const DecodeCandidate& a, const DecodeCandidate& b) {
        return decode_rank(a) < decode_rank(b);
    });
    for (const DecodeCandidate& candidate : decodes) {
        ranked.push_back(candidate.request);
    }
    VictimChoice newest_choice{.victim = newest};
    for (Request* request : ranked) {
        const std::optional<ImageShortfall> shortfall = imageShortfall(*request);
        if (!shortfall) {
            return VictimChoice{.victim = request};
        }
        if (request == newest) {
            newest_choice.shortfall = shortfall;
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
        registerKvEventPublication(victim, cache_progress.prefix_hashes, *progress.completed_pages);
        coordinator_.CacheCompletedBlocks(victim.BlockTablesRef(), progress, cache_progress.access_epoch);
        if (peer_exports_) {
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

namespace {

// The State slot a decode step writes in place (GroupAllocator::AcquireStateLive).
constexpr std::size_t kLiveStateSlot = 1;

}  // namespace

Scheduler::StateCommitPages Scheduler::liveDeferredStatePages(const Request& request) const {
    StateCommitPages pages;
    if (request.NumComputedTokens() <= request.PrefillSize()) {
        return pages;  // no decode step has run, so no record has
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
            plan.state_folds[cache_group_ids_[group]].emplace_back(victim.RequestPoolIndex(), page);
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
    std::vector<std::int32_t> kv_event_tails = kvEventTailsOf(stores->image);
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
    // chooseVictim.)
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
        VictimChoice choice = chooseVictim(offered, /*ignore_exemption=*/false);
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
            choice = chooseVictim(offered, /*ignore_exemption=*/true);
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
            const auto blocked =
                std::ranges::find_if(feedback.capacity_blocked, [this, &build, victim](Request* request) {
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
                blocker = *blocked;
            } else if (waiting != candidates.end()) {
                blocker = *waiting;
            } else if (held_back != candidates.end()) {
                blocker = *held_back;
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
            // No chunk yield: it is a P-role option, and the P role never
            // retracts.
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
                    if (config_.enable_short_prefill_first && first_admission) {
                        recordPrefillBypass(candidates, blocker);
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
    std::optional<AdmissionResult> result =
        coordinator_.Restore(retracted->image, demands, copy_in_point, retracted->cache_progress.access_epoch);
    if (!result) {
        result = lone_requests_.Restore(*request, retracted->image, demands, copy_in_point,
                                        retracted->cache_progress.access_epoch);
    }
    if (!result) {
        spdlog::debug("[Scheduler] restore blocked: rid={} reserve_tokens={} headroom_tokens={}", request->Id(),
                      reserve.decode_input_tokens, reserve.prompt_headroom_tokens);
        feedback.admission_failed = true;
        return false;
    }
    recordAdmittedPages(build.plan, *result);
    // The restore op owns the request-pool row it imports the blob into until
    // its ACK hands it to the resumed state (an abort meanwhile must not
    // re-grant a row still being written), and shares the blob slot.
    ReqPoolIndex restore_slot = req_pool_allocator_.Allocate();
    restore_slot.BindOwner(request->Id(), request->AdmissionId());
    SnapshotRestoreOperation op = tier_transfers_.StartSnapshotRestore(
        request->Id(), std::move(restore_slot), std::move(decode_slot), retracted->blob_slot,
        std::move(result->load_pairs), std::move(result->snapshot_pairs), retracted->cache_progress.access_epoch);
    op.telemetry.admission_id = request->AdmissionId();
    op.telemetry.previous_slot = retracted->previous_slot;
    op.telemetry.previous_slot_generation = retracted->previous_slot_generation;
    op.telemetry.restore_sequence = request->NextRestoreSequence();
    op.telemetry.committed_tokens = retracted->committed_tokens;
    op.telemetry.computed_tokens = retracted->computed_tokens;
    op.telemetry.prompt_tokens = request->PrefillSize();
    const std::uint32_t restore_op = op.op_id;
    request->Apply(
        fsm::ScheduleRestoreEvent{&coordinator_, std::move(tables), std::move(result->copy_in_blocks), restore_op});
    if (cache_event_sink_) {
        cache_event_sink_->OnRestoreScheduled(op);
    }
    build.snapshot_restores.push_back(std::move(op));
    build.scheduled.insert(request);
    spdlog::info("[Scheduler] restore: request {} ({} tokens) copies its image back", request->Id(),
                 request->TokenSize());
    return true;
}

namespace {

struct PendingPrefill {
    Request* request;
    std::int32_t remaining_tokens;
};

// The next prompt by rank, with the work it was ranked by; a null request once
// none is left.
PendingPrefill popShortPrefill(std::vector<PendingPrefill>& pending) {
    if (pending.empty()) {
        return PendingPrefill{nullptr, 0};
    }
    // Reevaluate age after every admission, including inside one batch.
    // min_element preserves submission order for equal work or protected requests.
    const auto selected =
        std::min_element(pending.begin(), pending.end(), [](const PendingPrefill& a, const PendingPrefill& b) {
            const bool aged_a = a.request->GetIf<fsm::Submitted>()->admission.prefill_bypasses >= kMaxPrefillBypasses;
            const bool aged_b = b.request->GetIf<fsm::Submitted>()->admission.prefill_bypasses >= kMaxPrefillBypasses;
            if (aged_a != aged_b) {
                return aged_a;
            }
            return !aged_a && a.remaining_tokens < b.remaining_tokens;
        });
    const PendingPrefill popped = *selected;
    pending.erase(selected);
    return popped;
}

}  // namespace

std::optional<std::int32_t> Scheduler::wholePromptTokens(Request& request, Request* resident_holder,
                                                         bool has_state_group) {
    const AdmissionMatch match = matchPrefixAtAdmission(&request);
    if (match.waits_for_eviction_store) {
        return std::nullopt;
    }
    const std::int32_t hit_tokens = std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
    // KV coverage past the hit is a junction, where the first chunk is cut.
    const std::int32_t kv_tokens = std::max(match.probe.device.kv_tokens, match.probe.host.kv_tokens);
    if (kv_tokens > hit_tokens) {
        return std::nullopt;
    }
    // A resident holder's admission first publishes the pages its last chunk
    // completed. With a State group, a prompt sharing the first page its KV
    // lacks with them would mostly reach a junction then -- KV further than
    // any State checkpoint -- so it waits for a probe after the publication.
    // Without prefix caching nothing it publishes can be hit.
    if (resident_holder != nullptr && has_state_group && !config_.disable_prefix_cache) {
        const auto lacking = static_cast<std::size_t>(kv_tokens / coordinator_.PrefixGranularity());
        const std::span<const std::string> hashes = request.PromptPrefixHashes();
        const std::span<const std::string> holder_hashes = resident_holder->PromptPrefixHashes();
        if (lacking <
                static_cast<std::size_t>(resident_holder->NumComputedTokens() / coordinator_.PrefixGranularity()) &&
            lacking < hashes.size() && lacking < holder_hashes.size() && hashes[lacking] == holder_hashes[lacking]) {
            return std::nullopt;
        }
    }
    // A chunk spanning the in-forward checkpoint from inside a page ends at
    // it (PlanCheckpointMaterialization).
    const std::int32_t checkpoint =
        inForwardStateCheckpoint(checkpoints_.production, config_, coordinator_, request.PrefillSize());
    if (checkpoint > hit_tokens && (checkpoint - hit_tokens) % coordinator_.PrefixGranularity() != 0) {
        return std::nullopt;
    }
    return request.PrefillSize() - hit_tokens + coordinator_.ReplayTokens(hit_tokens);
}

std::vector<Scheduler::WholePrompt> Scheduler::wholePromptsAfter(std::span<Request* const> candidates, std::size_t from,
                                                                 const PlanBuild& build, Request* resident_holder) {
    bool has_state_group = false;
    for (std::int32_t i = 0; i < coordinator_.NumGroups(); ++i) {
        has_state_group = has_state_group || coordinator_.GroupIsState(static_cast<std::size_t>(i));
    }
    std::vector<WholePrompt> whole_prompts;
    std::int32_t probes = 0;
    for (std::size_t index = from; index < candidates.size() && probes < kMaxYieldProbesPerRound; ++index) {
        Request* request = candidates[index];
        if (!request->Is<fsm::Submitted>() || build.Scheduled(*request)) {
            continue;
        }
        ++probes;
        const std::optional<std::int32_t> tokens = wholePromptTokens(*request, resident_holder, has_state_group);
        if (tokens && *tokens <= std::max(config_.prefill_chunk_yield_tokens, build.token_budget)) {
            whole_prompts.push_back(WholePrompt{
                .index = index,
                .request = request,
                .tokens = *tokens,
                // What pushOperation charges a chunk ending at the prompt end.
                .pages = CeilDiv(request->PrefillSize(), config_.prefix_granularity),
            });
        }
    }
    return whole_prompts;
}

std::vector<Scheduler::WholePrompt> Scheduler::carriedPrompts(std::span<const WholePrompt> whole_prompts,
                                                              std::size_t from, const PlanBuild& build,
                                                              bool holder_is_new, std::int32_t holder_max_pages) const {
    std::vector<WholePrompt> carried;
    const std::int64_t slots =
        static_cast<std::int64_t>(req_pool_allocator_.AvailableSlots()) - (holder_is_new ? 1 : 0);
    const std::int64_t page_budget = static_cast<std::int64_t>(build.kv_page_budget) - holder_max_pages;
    std::int64_t tokens = 0;
    std::int64_t pages = 0;
    for (const WholePrompt& prompt : whole_prompts) {
        // A prompt larger than the knob is never given way to; only the
        // budget a chunk leaves on its own may take it (carryWholePrompts).
        if (prompt.index < from || prompt.tokens > config_.prefill_chunk_yield_tokens ||
            !prompt.request->Is<fsm::Submitted>() || build.Scheduled(*prompt.request)) {
            continue;
        }
        const std::size_t count = carried.size() + 1;
        if (tokens + prompt.tokens > config_.prefill_chunk_yield_tokens ||
            build.operations.size() + 1 + count > static_cast<std::size_t>(config_.max_batch_size) ||
            static_cast<std::int64_t>(count) > slots ||
            (config_.max_kv_page_num > 0 && pages + prompt.pages > page_budget)) {
            break;
        }
        tokens += prompt.tokens;
        pages += prompt.pages;
        carried.push_back(prompt);
    }
    return carried;
}

std::int32_t Scheduler::carryWholePrompts(AdmissionFeedback& feedback, PlanBuild& build,
                                          std::span<Request* const> candidates, std::span<const WholePrompt> carried,
                                          std::int32_t decode_reserve) {
    ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
    _assert(!build.operations.empty(), "the holder's row is pushed before the prompts it carries");
    const auto holder_row = static_cast<std::ptrdiff_t>(build.operations.size()) - 1;
    std::int32_t admitted_prompts = 0;
    for (const WholePrompt& prompt : carried) {
        if (build.Full(config_.max_batch_size) || lone_requests_.ActedInPlan()) {
            break;
        }
        Request* request = prompt.request;
        // The holder left at least what the probes found the carried prompts
        // take; one whose prefix the holder's admission evicted may take
        // more now, and then waits.
        if (!request->Is<fsm::Submitted>() || build.Scheduled(*request) || prompt.tokens > build.token_budget) {
            continue;
        }
        feedback.admission_failed = false;
        if (auto admitted = schedulePrefillCandidate(build.plan, feedback, request, build.token_budget, decode_reserve,
                                                     build.load_backs, build.kv_page_budget, /*yield_tokens=*/0,
                                                     /*must_complete=*/true)) {
            if (config_.enable_short_prefill_first) {
                recordPrefillBypass(candidates, request);
            }
            pushOperation(build, *request, std::move(*admitted));
            request->TrackScheduledForward();
            ++admitted_prompts;
            _assert(!holdsHeadOfLine(*request), "a carried prompt completes in its round");
        } else if (feedback.admission_failed) {
            feedback.NoteCapacityBlocked(request);
            break;
        }
    }
    // Admitted first, the holder still runs last: its row moves behind the
    // carried prompts', so the batch's completing prefills form a prefix and
    // its one incomplete prefill follows them, as the runtime requires
    // (docs/design/unified_path.md, "Prefill requests without generated
    // outputs"). Nothing carried, nothing moves.
    const auto holder = build.operations.begin() + holder_row;
    std::rotate(holder, holder + 1, build.operations.end());
    return admitted_prompts;
}

bool Scheduler::prefillAllowed(const Request& request, const PlanBuild& build) const {
    return config_.role != Role::kFused ||
           (build.options.allow_prefill &&
            (request.Is<fsm::Prefilling>() || !build.options.apply_prefill_watermark || belowPrefillWatermark()));
}

// Local prefill phases shared by the P and fused grammars: resident chunks
// (they hold pages), then new prompts. One loop per tier so the order is
// visible.
//
// Head-of-line: an incomplete prefill that scheduled stops further prefill
// work (nothing may consume the capacity it still needs), and a resident
// chunk that FAILED admission stops it too -- admitting behind it would
// strand it. A readmission whose restore failed for capacity waits without
// becoming the capacity blocker (retracting a victim for it is pure thrash
// -- the two simply do not fit together), but it does seal new-prompt
// admission (new_prompts_sealed): a newcomer taking the pages it is waiting
// for would starve it. A lone-request compaction ends the plan's prefill
// phases: a block it moved that nothing holds -- the probe's tail block once
// the retry copied it, a hit page of a retry that failed -- gets its bytes
// from the plan's copies, which the runtime runs after the plan's stores
// (an eviction's write-back), so no later admission may evict it
// (docs/design/scheduler.md §1.4). A capacity retraction's grant may still
// admit one request in that plan, behind a victim maybeRetractForCapacity
// offers only when the plan fills none of its blocks: a resident's
// compaction then moved only what stays held (a copy-in block) or nothing.
//
// With prefill_chunk_yield_tokens (P role), a chunk that cannot finish its
// prompt -- a resident's or a new prompt's first -- first gives up the tokens
// of the waiting prompts it can carry whole (carriedPrompts, from the round's
// once-probed wholePromptsAfter list; for a new prompt only those behind it),
// and after it keeps the head of line those prompts are admitted complete in
// the same forward (carryWholePrompts), their rows ahead of its own. On the P
// role, with or without that option, any chunk that keeps the head of line
// then fills the budget it leaves the same way: from the same list in
// submission order or, with enable_short_prefill_first, from the new prompts
// still ranked, in rank order (popShortPrefill; for a resident's chunk ranked
// after its admission), so a protected prompt goes first. The carry keeps
// submission order either way. The chunk is still admitted first, and a
// resident's chunk that fails admission still stops everything behind it. A
// chunk whose admission compacted carries and fills none: they would be later
// admissions in the compaction's plan. The fused role does neither.
void Scheduler::scheduleLocalPrefillWork(AdmissionFeedback& feedback, PlanBuild& build,
                                         std::span<Request* const> candidates, bool new_prompts_sealed,
                                         std::int32_t decode_reserve) {
    ProfileSpan profile_span{"Scheduler::scheduleLocalPrefillWork"};
    std::optional<std::vector<WholePrompt>> whole_prompts;
    for (const bool resident : {true, false}) {
        if (build.Full(config_.max_batch_size) || build.token_budget <= 0 ||
            (!resident && (new_prompts_sealed || req_pool_allocator_.AvailableSlots() == 0))) {
            return;
        }
        const bool short_work_first = !resident && config_.enable_short_prefill_first;
        std::vector<PendingPrefill> pending;
        // Ranks the new prompts no phase scheduled yet; also for a resident
        // chunk's fill, after its admission.
        const auto rank_new_prompts = [&] {
            pending.reserve(candidates.size());
            for (Request* request : candidates) {
                if (!request->Is<fsm::Submitted>() || build.Scheduled(*request)) {
                    continue;
                }
                // Rank only: admission probes again after earlier admissions may evict pages.
                const auto match = matchPrefixAtAdmission(request);
                const auto hit_tokens =
                    std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
                const auto remaining = match.waits_for_eviction_store ? std::numeric_limits<std::int32_t>::max()
                                                                      : request->PrefillSize() - hit_tokens +
                                                                            coordinator_.ReplayTokens(hit_tokens);
                pending.push_back(PendingPrefill{request, remaining});
            }
        };
        if (short_work_first) {
            rank_new_prompts();
        }
        auto fifo = candidates;
        const auto next_request = [&]() -> Request* {
            if (short_work_first) {
                return popShortPrefill(pending).request;
            }
            if (fifo.empty()) {
                return nullptr;
            }
            Request* request = fifo.front();
            fifo = fifo.subspan(1);
            return request;
        };
        while (true) {
            if (build.Full(config_.max_batch_size) || build.token_budget <= 0 ||
                (!resident && req_pool_allocator_.AvailableSlots() == 0) || lone_requests_.ActedInPlan()) {
                return;
            }
            Request* request = next_request();
            if (request == nullptr) {
                break;
            }
            if ((resident ? !request->Is<fsm::Prefilling>() : !request->Is<fsm::Submitted>()) ||
                build.Scheduled(*request)) {
                continue;
            }
            // A prompt whose peer landing waits for room is admitted only as one.
            if (!resident && request->GetIf<fsm::Submitted>()->admission.peer_hit) {
                if (!adaptive_device_peer_) continue;
                // Respect the normal priority order before committing pages.
                schedulePeerLandings(feedback, build, std::span(&request, 1), new_prompts_sealed);
                if (build.Scheduled(*request)) continue;
            }
            if (!prefillAllowed(*request, build)) {
                // Recheck after every admission: a resident's final chunk or
                // an earlier newcomer may have crossed the watermark.
                return;
            }
            // The carry takes the prompts submitted after this one, in
            // submission order, even when it was ranked; so does the fill
            // when the prompts are not ranked.
            std::size_t from = 0;
            if (config_.role == Role::kP && !resident) {
                from = static_cast<std::size_t>(std::ranges::find(candidates, request) - candidates.begin()) + 1;
            }
            // Whether this chunk may hold the head of line: a resident's rest
            // past the budget, or a new prompt that could not finish it even
            // with no hit replayed.
            std::vector<WholePrompt> carried;
            std::int32_t yield_tokens = 0;
            if (config_.prefill_chunk_yield_tokens > 0 &&
                request->PrefillRoundsGivenWay() < config_.prefill_chunk_yield_max_rounds &&
                (resident ? request->UnscheduledPrefillSize() : request->PrefillSize()) > build.token_budget) {
                if (!whole_prompts) {
                    whole_prompts = wholePromptsAfter(candidates, from, build, resident ? request : nullptr);
                }
                // A resident's chunk ends within the budget; a new prompt's
                // hit is unknown before its admission, so its prompt end.
                const std::int64_t holder_end =
                    resident ? static_cast<std::int64_t>(request->PrefillSize() - request->UnscheduledPrefillSize()) +
                                   build.token_budget
                             : request->PrefillSize();
                const auto holder_max_pages = static_cast<std::int32_t>((holder_end + config_.prefix_granularity - 1) /
                                                                        config_.prefix_granularity);
                carried = carriedPrompts(*whole_prompts, from, build, /*holder_is_new=*/!resident, holder_max_pages);
                for (const WholePrompt& prompt : carried) {
                    yield_tokens += prompt.tokens;
                }
            }
            feedback.admission_failed = false;
            feedback.chunk_gave_way = false;
            if (auto admitted = schedulePrefillCandidate(build.plan, feedback, request, build.token_budget,
                                                         decode_reserve, build.load_backs, build.kv_page_budget,
                                                         yield_tokens, /*must_complete=*/false)) {
                if (short_work_first) {
                    recordPrefillBypass(candidates, request);
                }
                spdlog::debug("[Scheduler] prefill {} scheduled ({} tokens)", request->Id(), admitted->input_length);
                pushOperation(build, *request, std::move(*admitted));
                request->TrackScheduledForward();
                if (holdsHeadOfLine(*request)) {
                    // A round counts toward prefill_chunk_yield_max_rounds
                    // only when the chunk really gave way: it was cut shorter
                    // for the carry, or a carried prompt ran beside it.
                    const bool chunk_cut = feedback.chunk_gave_way;
                    if (carryWholePrompts(feedback, build, candidates, carried, decode_reserve) > 0 || chunk_cut) {
                        request->NotePrefillGaveWay();
                    }
                    // On the P role, whatever prefill_chunk_yield_tokens, the
                    // budget the chunk still leaves -- a junction, say, ended
                    // it short -- goes to other whole prompts, admitted the
                    // same way, unless a carried one already failed for
                    // capacity or the chunk's admission compacted.
                    if (config_.role == Role::kP && !build.Full(config_.max_batch_size) && !feedback.admission_failed &&
                        !lone_requests_.ActedInPlan()) {
                        if (config_.enable_short_prefill_first) {
                            // With the new prompts ranked, in rank order,
                            // submitted before this prompt or not: a
                            // protected one first, priority reevaluated after
                            // each admission. A resident's chunk ranks them
                            // after its admission, which published what its
                            // last chunk completed.
                            if (resident) {
                                rank_new_prompts();
                            }
                            while (!build.Full(config_.max_batch_size) && build.token_budget > 0 &&
                                   req_pool_allocator_.AvailableSlots() > 0 && !feedback.admission_failed) {
                                // Drop those the carry admitted (the pop reads
                                // a waiting prompt's bypasses) and those whose
                                // ranked work exceeds the budget left: it only
                                // shrinks, so popping them would only skip
                                // them, at O(n) a pop.
                                std::erase_if(pending, [&build](const PendingPrefill& prompt) {
                                    return build.Scheduled(*prompt.request) ||
                                           prompt.remaining_tokens > build.token_budget;
                                });
                                const PendingPrefill next = popShortPrefill(pending);
                                if (next.request == nullptr) {
                                    break;
                                }
                                // Admitted on the work it was ranked by; its
                                // admission probes again.
                                const WholePrompt prompt{.request = next.request, .tokens = next.remaining_tokens};
                                carryWholePrompts(feedback, build, candidates, std::span<const WholePrompt>(&prompt, 1),
                                                  decode_reserve);
                            }
                        } else {
                            // Otherwise those behind it in the round's list.
                            if (!whole_prompts) {
                                // Probed after the admission, which published
                                // what a resident's last chunk completed: none
                                // is stale.
                                whole_prompts = wholePromptsAfter(candidates, from, build, /*resident_holder=*/nullptr);
                            }
                            const auto behind = std::ranges::find_if(
                                *whole_prompts, [from](const WholePrompt& prompt) { return prompt.index >= from; });
                            carryWholePrompts(feedback, build, candidates,
                                              std::span<const WholePrompt>(behind, whole_prompts->end()),
                                              decode_reserve);
                        }
                    }
                    return;
                }
            } else if (feedback.admission_failed) {
                spdlog::debug("[Scheduler] prefill {} blocked on capacity", request->Id());
                feedback.NoteCapacityBlocked(request);
                if (resident) {
                    return;
                }
            }
        }
    }
}

// The decode batch shared by the D and fused grammars: every PrefillDone
// (its first decode) and Decoding candidate. The budget guard protects the
// replay reserve of a prefill scheduled beside them in mixed mode; on the D
// role decodes consume no budget, so it never binds there.
void Scheduler::scheduleDecodeBatch(AdmissionFeedback& feedback, PlanBuild& build,
                                    std::span<Request* const> candidates) {
    ProfileSpan profile_span{"Scheduler::scheduleDecodeBatch"};
    for (Request* request : candidates) {
        if (build.Full(config_.max_batch_size) ||
            build.token_budget < build.pending_prefill_reserve + config_.decode_input_tokens) {
            return;
        }
        if ((!request->Is<fsm::PrefillDone>() && !request->Is<fsm::Decoding>()) || build.Scheduled(*request)) {
            continue;
        }
        feedback.admission_failed = false;
        if (auto event = scheduleDecode(build.plan, feedback, request)) {
            pushOperation(build, *request, applyEventAndBuildOperation(request, std::move(*event)));
            request->TrackScheduledForward();
        } else if (feedback.admission_failed) {
            feedback.NoteCapacityBlocked(request);
        }
    }
}

void Scheduler::schedulePrefillWork(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                                    bool new_prompts_sealed) {
    if (!adaptive_device_peer_) schedulePeerLandings(feedback, build, candidates, new_prompts_sealed);
    scheduleLocalPrefillWork(feedback, build, candidates, new_prompts_sealed, config_.decode_input_tokens);
    if (adaptive_device_peer_ && build.Full(config_.max_batch_size))
        schedulePeerLandings(feedback, build, candidates, new_prompts_sealed);
}

// P role: prefill worker. Completed prompts leave on plan.remote_decode
// first -- their KV pages stay pinned until the transfer finishes
// (pdTransferInFlight: on this role every page-holding state is pinned, from
// the first scheduled chunk to the PD ACK), so releasing them outranks
// feeding more prompt work -- then the prefill phases run with the same
// completing-chunk decode reserve as every other role: this node never
// decodes locally, but the forward that completes a prompt drafts the first
// candidate window into that reserve before the remote decode ships it. No
// retraction either: a P node's pressure valve is the transfer itself, so
// this grammar never calls maybeRetractForCapacity and nothing here is ever
// restored.
void Scheduler::buildPrefillWorkerPlan(AdmissionFeedback& feedback, PlanBuild& build,
                                       std::span<Request* const> candidates) {
    ProfileSpan profile_span{"Scheduler::buildPrefillWorkerPlan"};
    // The prompt decodes on the peer node: its KV goes out on the plan's own
    // stream, occupying no token budget and no batch slot. A prompt still
    // waiting for its final chunk's result is in PrefillAwaitingResult, not
    // PrefillDone, so the bootstrap token the transfer needs is real. No
    // TrackScheduledForward: the counter guards this engine's own pages
    // against its own forwards, and the peer's decode writes none of them;
    // its fence is the PD ACK.
    for (Request* request : candidates) {
        if (request->Is<fsm::PrefillDone>()) {
            if (auto event = scheduleDecode(build.plan, feedback, request)) {
                build.scheduled.insert(request);
                build.remote_decode.emplace_back(applyEventAndBuildOperation(request, std::move(*event)));
            }
        }
    }

    schedulePrefillWork(feedback, build, candidates, /*new_prompts_sealed=*/false);
}

// D role: decode worker. One restore rides beside the decode batch, then at
// most ONE remote admission rides plan.remote_prefill beside it too.
// Retraction picks decode victims and retries the blocked admission in the
// same round. Nothing on this role is ever Prefilling: a prompt is the peer's
// work, and a retracted request comes back by restore, never by a local
// prefill.
void Scheduler::buildDecodeWorkerPlan(AdmissionFeedback& feedback, PlanBuild& build,
                                      std::span<Request* const> candidates,
                                      std::vector<WriteBackOperation>& write_back_operations) {
    ProfileSpan profile_span{"Scheduler::buildDecodeWorkerPlan"};
    maybeForceRetraction(build, candidates, write_back_operations);

    // Phase 1: the one readmission this round may restore. It resumes a
    // streaming client, so it takes capacity ahead of fresh work. A restore
    // that does not fit simply waits -- it never triggers retraction
    // (swapping it with a victim is pure thrash) and never stalls the decodes
    // below -- but it seals the remote admission: a newcomer taking the pages
    // it waits for would starve it.
    const bool new_prompts_sealed = scheduleReadmission(feedback, build, candidates);

    // Phase 2: the decode batch. Running requests keep their permits; ready
    // prefills use only the remaining execution capacity.
    scheduleDecodeBatch(feedback, build, candidates);

    // Phase 3: at most one remote admission -- the whole prompt reserves at
    // once, so admitting a queue's worth in one round would drain the pool
    // before any of their KV arrives. It rides plan.remote_prefill beside
    // the decode batch: no token budget, no batch slot. No
    // TrackScheduledForward: the peer runs this prefill, so no forward of
    // this engine's is out against the pages; the RemotePrefilling state it
    // enters is what holds them (pdTransferInFlight). As in
    // scheduleLocalPrefillWork, nothing is admitted after a lone-request
    // compaction in the plan.
    if (!new_prompts_sealed) {
        for (Request* request : candidates) {
            if (lone_requests_.ActedInPlan()) {
                break;
            }
            if (!request->Is<fsm::Submitted>()) {
                continue;
            }
            feedback.admission_failed = false;
            if (auto admitted = schedulePrefillCandidate(build.plan, feedback, request, request->PrefillSize(),
                                                         config_.decode_input_tokens, build.load_backs,
                                                         build.kv_page_budget, /*yield_tokens=*/0,
                                                         /*must_complete=*/false)) {
                build.scheduled.insert(request);
                build.remote_prefill.emplace_back(std::move(*admitted));
                break;
            }
            if (feedback.admission_failed) {
                spdlog::debug("[Scheduler] decode preallocation blocked: rid={} prompt_tokens={}", request->Id(),
                              request->PrefillSize());
                feedback.NoteCapacityBlocked(request);
            }
        }
    }

    maybeRetractForCapacity(feedback, build, candidates, write_back_operations);
}

// Fused role: one engine does everything locally. The one readmission this
// round may restore goes first on every mode -- it resumes a streaming client
// and takes no budget. In mixed mode resident decodes then take their token
// budget -- a client is streaming them, and a long prefill chunk must not
// starve them -- leaving the budget a pending local prefill cannot advance
// without (MinPrefillChunkTokens); the prefill phases spend the rest. Outside
// mixed mode prefill work runs alone, and decodes get a round only when no
// prefill scheduled.
//
// With prefill_decode_interval N, a round that schedules a prefill chunk owes
// the running decodes N decode rounds: until they have run, decodes are
// scheduled first, and a round that scheduled any skips the prefill phases.
// A round with no decode to schedule runs prefill work as usual, so the
// engine never idles to honor the interval. No prompt is held back more
// than N rounds in total, across its chunks and other prompts' intervals: a
// prompt held back N rounds suspends the interval, and the round runs as if
// none were owed.
//
// prefill_decode_min_interval M is owed the same way, but nothing suspends
// it: an overdue prompt's chunks alternate with M decode rounds instead of
// running back to back.
// With max_consecutive_prefill_rounds K, the suspension is bounded instead:
// an overdue prompt suspends the interval only until K prefill rounds have
// run back to back; the round that reaches K owes the decodes the whole
// interval again, which no overdue prompt can suspend. In exchange the
// held-back count restarts whenever a prompt's chunk runs, so the N-round
// bound applies to each chunk, not to the prompt in total.
// With prefill_interval_min_decoding T (which requires K), N and M (held or
// not) are owed only while at least T requests are ready to decode before
// the round. With fewer, K still bounds the run: once K prefill rounds in a
// row have held a decode back, the next round owes one decode round, which
// ends the run; otherwise the round runs as if none were owed. The counters
// follow its plan as for any other round.
void Scheduler::buildFusedPlan(AdmissionFeedback& feedback, PlanBuild& build, std::span<Request* const> candidates,
                               std::vector<WriteBackOperation>& write_back_operations) {
    ProfileSpan profile_span{"Scheduler::buildFusedPlan"};
    maybeForceRetraction(build, candidates, write_back_operations);

    const bool new_prompts_sealed = scheduleReadmission(feedback, build, candidates);
    const bool interval_owes_decodes =
        intervalDecodingThresholdMet(candidates)
            ? (prefill_min_rounds_left_ > 0 || (prefill_deferral_rounds_left_ > 0 &&
                                                !(prefillSuspensionAllowed() && prefillDeferralExhausted(candidates))))
            : prefillRunCappedBelowThreshold();
    // The prompts waiting for a prefill chunk before this round: the ones
    // whose chunk the round runs restart their held-back count below.
    std::vector<Request*> waiting_prefill;
    // Whether a request was ready to decode before this round: a prefill
    // round stalls a decode only then.
    bool decodes_waiting = false;
    if (config_.max_consecutive_prefill_rounds > 0) {
        std::ranges::copy_if(candidates, std::back_inserter(waiting_prefill), [](const Request* request) {
            return request->IsAnyOf<fsm::Submitted, fsm::Prefilling>();
        });
        decodes_waiting = std::ranges::any_of(
            candidates, [](const Request* request) { return request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>(); });
    }
    if (config_.enable_mixed_prefill_decode) {
        // The decode batch's prefill reserve exists to protect a prefill that
        // may ride beside it; with the delay gate closed no prefill can, so
        // the decodes take the whole budget.
        const bool has_local_prefill =
            !interval_owes_decodes && std::ranges::any_of(candidates, [this, &build](const Request* request) {
                return request->IsAnyOf<fsm::Prefilling, fsm::Submitted>() && prefillAllowed(*request, build);
            });
        build.pending_prefill_reserve = has_local_prefill ? MinPrefillChunkTokens(coordinator_) : 0;
        scheduleDecodeBatch(feedback, build, candidates);
    } else if (interval_owes_decodes) {
        scheduleDecodeBatch(feedback, build, candidates);
    }

    const bool prefill_phases_skipped = interval_owes_decodes && build.pushed_decode;
    if (build.options.allow_prefill && !prefill_phases_skipped) {
        // Resident chunks are held back with the fresh prompts: a chunk that
        // keeps extending every round would keep the whole attention-DP group
        // out of its decode path for exactly as long, which is what batching
        // the prefills into rounds is meant to avoid. The next open round
        // resumes it; a prompt's chunks therefore cluster instead of
        // scattering across rounds.
        schedulePrefillWork(feedback, build, candidates, new_prompts_sealed);
    }

    if (!config_.enable_mixed_prefill_decode && !interval_owes_decodes && !build.pushed_prefill) {
        scheduleDecodeBatch(feedback, build, candidates);
    }

    // The prompts this round held back, taken before a retraction can make
    // one of them its victim: that one sat the round out all the same.
    std::vector<Request*> held_back;
    if (prefill_phases_skipped) {
        std::ranges::copy_if(candidates, std::back_inserter(held_back), [](const Request* request) {
            return request->IsAnyOf<fsm::Submitted, fsm::Prefilling>();
        });
    }

    maybeRetractForCapacity(feedback, build, candidates, write_back_operations);

    // A retraction's grant may have scheduled the prefill, so count last; a
    // prompt the grant scheduled was not held back.
    for (Request* request : held_back) {
        if (!build.Scheduled(*request)) {
            request->NotePrefillDeferred();
        }
    }
    for (Request* request : waiting_prefill) {
        if (build.prefilled.contains(request)) {
            request->ResetPrefillDeferred();
        }
    }
    if (build.pushed_prefill) {
        prefill_deferral_rounds_left_ = config_.prefill_decode_interval;
        prefill_min_rounds_left_ = config_.prefill_decode_min_interval;
    } else if (build.pushed_decode) {
        prefill_deferral_rounds_left_ = std::max(prefill_deferral_rounds_left_ - 1, 0);
        prefill_min_rounds_left_ = std::max(prefill_min_rounds_left_ - 1, 0);
    }
    if (config_.max_consecutive_prefill_rounds > 0) {
        // A round that decodes ends the run (in mixed mode, even beside a
        // prefill chunk), and so does one with no decode to hold back: a run
        // of prefill while nothing decodes stalls nothing. A run that
        // reaches the cap holds the interval its last round started until
        // the decodes have been paid.
        if (build.pushed_decode || !decodes_waiting) {
            consecutive_prefill_rounds_ = 0;
        } else if (build.pushed_prefill) {
            consecutive_prefill_rounds_ =
                std::min(consecutive_prefill_rounds_ + 1, config_.max_consecutive_prefill_rounds);
        }
        if (build.pushed_prefill && consecutive_prefill_rounds_ >= config_.max_consecutive_prefill_rounds) {
            prefill_interval_held_ = true;
        } else if (prefill_deferral_rounds_left_ == 0) {
            prefill_interval_held_ = false;
        }
    }
}

bool Scheduler::intervalDecodingThresholdMet(std::span<Request* const> candidates) const {
    if (config_.prefill_interval_min_decoding == 0) {
        return true;
    }
    // The same set decodes_waiting tests: a fused prompt is PrefillDone from
    // the round that schedules its last chunk, before that forward lands.
    const auto ready_to_decode = std::ranges::count_if(
        candidates, [](const Request* request) { return request->IsAnyOf<fsm::PrefillDone, fsm::Decoding>(); });
    return ready_to_decode >= config_.prefill_interval_min_decoding;
}

bool Scheduler::prefillRunCappedBelowThreshold() const {
    // The run count is kept whenever K > 0, which the threshold requires; it
    // is capped at K and reset by every round that decodes.
    return consecutive_prefill_rounds_ >= config_.max_consecutive_prefill_rounds;
}

bool Scheduler::prefillSuspensionAllowed() const {
    return config_.max_consecutive_prefill_rounds == 0 ||
           (!prefill_interval_held_ && consecutive_prefill_rounds_ < config_.max_consecutive_prefill_rounds);
}

bool Scheduler::prefillDeferralExhausted(std::span<Request* const> candidates) const {
    return std::ranges::any_of(candidates, [this](const Request* request) {
        return request->IsAnyOf<fsm::Submitted, fsm::Prefilling>() &&
               request->PrefillDeferredRounds() >= config_.prefill_decode_interval;
    });
}

Scheduler::BuiltOperations Scheduler::buildForwardOperations(ExecutionPlan& plan, std::vector<Request*> candidates,
                                                             std::vector<WriteBackOperation>& write_back_operations,
                                                             PlanOptions options) {
    ProfileSpan profile_span{"Scheduler::buildForwardOperations"};
    // The candidates arrive in submission order (requests_ is the FIFO),
    // identical on every rank -- so within a phase, older requests win.
    AdmissionFeedback feedback;
    PlanBuild build{plan, options};
    build.token_budget = config_.max_scheduled_tokens;
    build.kv_page_budget = config_.max_kv_page_num;
    switch (config_.role) {
        case Role::kP:
            buildPrefillWorkerPlan(feedback, build, candidates);
            break;
        case Role::kD:
            buildDecodeWorkerPlan(feedback, build, candidates, write_back_operations);
            break;
        case Role::kFused:
            buildFusedPlan(feedback, build, candidates, write_back_operations);
            break;
    }

    // Who the no-progress abort would take (NextExecutionPlan,
    // docs/design/scheduler.md §1.4, §2): the request that failed for
    // capacity, else the landed image the restore phase tried first (in a
    // stall its restore failed, as did every other the round tried), when no
    // other request holds pages -- there is no release left that could fund
    // it.
    const auto blocked = std::ranges::find_if(feedback.capacity_blocked, [](const Request* request) {
        return request->IsAnyOf<fsm::Submitted, fsm::Prefilling, fsm::PrefillDone, fsm::Decoding>();
    });
    const std::vector<Request*> landed = rankedReadmissions(candidates);
    Request* const stuck = blocked != feedback.capacity_blocked.end() ? *blocked
                           : !landed.empty()                          ? landed.front()
                                                                      : nullptr;
    const bool alone = stuck != nullptr && !OthersHoldPages(requests_, *stuck);

    if (!build.remote_decode.empty()) {
        plan.remote_decode.emplace(std::move(build.remote_decode));
    }
    if (!build.remote_prefill.empty()) {
        plan.remote_prefill.emplace(std::move(build.remote_prefill));
    }
    return BuiltOperations{
        .forward = std::move(build.operations),
        .load_backs = std::move(build.load_backs),
        .snapshot_stores = std::move(build.snapshot_stores),
        .snapshot_restores = std::move(build.snapshot_restores),
        .blocked_alone = alone ? stuck : nullptr,
    };
}

}  // namespace tokenspeed
