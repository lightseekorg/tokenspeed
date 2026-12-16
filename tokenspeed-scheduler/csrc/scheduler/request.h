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

#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "cache/core/cache_types.h"
#include "core/token_container.h"
#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "fsm/states.h"
#include "core/request_spec.h"
#include "utils.h"

namespace tokenspeed {

class Request {
public:
    Request(const RequestSpec& spec, std::int32_t prefix_granularity, bool awaits_bootstrap);

    // Last reason a hinted reader kept local admission available. Emitted only when it takes it.
    const char* peer_local_reason{nullptr};
    const std::string& Id() const { return id_; }
    std::uint64_t AdmissionId() const { return admission_id_; }
    bool ImportedReady() const { return imported_ready_; }
    struct ReadyClaim {
        std::string claim_id;
        std::string executor_id;
        std::string reservation_id;
        bool local_executor;
        bool accepted{false};
    };
    const std::optional<ReadyClaim>& Claim() const { return ready_claim_; }
    void HoldReadyClaim(ReadyClaim claim) { ready_claim_ = std::move(claim); }
    void AcceptReadyClaim() { ready_claim_.value().accepted = true; }
    void MarkReady(std::uint64_t sequence) { ready_sequence_ = sequence; }
    std::uint64_t ReadySequence() const { return ready_sequence_; }
    bool ExportingReady() const { return ready_claim_ && !ready_claim_->local_executor; }
    std::uint64_t NextRestoreSequence() {
        if (restore_sequence_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("request restore sequence exhausted");
        }
        return ++restore_sequence_;
    }
    const std::string& SessionId() const { return session_id_; }
    const std::string& CacheGroupId() const { return cache_group_id_; }
    const std::string& PeerHolder() const { return peer_holder_; }
    std::span<const std::int32_t> SharedPrefixTokens() const { return shared_prefix_tokens_; }
    // The registration of its group/session owner under the access epoch that
    // its first admission returned: held for the request's whole life, which
    // every later admission, publication and restore under that epoch lies in.
    void HoldSessionAccess(SessionAccess session_access) { session_access_ = std::move(session_access); }

    // Decode headroom an admission must secure before the prefill starts:
    // one safe-step window up front, plus one more per retraction suffered
    // -- being retracted means the previous admission was still too
    // optimistic. Capped by the generation budget the request can STILL
    // use, which makes the escalation terminate. Remaining, not declared: a
    // restore re-reserves on top of the tokens already generated, so a
    // readmission that reserved the full declared budget would demand
    // prompt + generated + max_new -- more than the request can ever write,
    // and possibly more than the pool holds, leaving it Retracted forever.
    //
    // A request with no declared budget (max_new_tokens == 0) demands none,
    // and keeps demanding none however often it is retracted. That looks
    // like an omission but is the only safe reading: the declared budget is
    // what bounds the escalation, and without one there is nothing to stop
    // it from demanding more than the pool can ever hold -- at which point
    // the request could not be readmitted at all. An undeclared budget
    // stays optimistic and relies on the victim policy to make progress.
    std::int32_t AdmissionHeadroom(std::int32_t safe_steps) const {
        return static_cast<std::int32_t>(std::min<std::int64_t>(RemainingNewTokens(), escalatedWindows(safe_steps)));
    }
    // Saturates rather than wraps; by then the windows cover any budget.
    void NoteRetracted() {
        if (retraction_count_ < std::numeric_limits<std::int32_t>::max()) {
            ++retraction_count_;
        }
    }

    // Only successful retractions by the debug entry consume its optional
    // budget. Capacity retractions keep using the separate counter above.
    std::int32_t ForcedRetractions() const { return forced_retraction_count_; }
    void NoteForcedRetracted() {
        if (forced_retraction_count_ < std::numeric_limits<std::int32_t>::max()) {
            ++forced_retraction_count_;
        }
    }

    // Decode rounds in which the prefill/decode interval held this prompt
    // back (Submitted or Prefilling). Never reset by default, so the
    // interval's bound on it spans every chunk; with
    // max_consecutive_prefill_rounds the scheduler restarts it whenever one
    // of the prompt's chunks runs, so the bound applies per chunk.
    std::int32_t PrefillDeferredRounds() const { return prefill_deferred_rounds_; }
    void NotePrefillDeferred() { ++prefill_deferred_rounds_; }
    void ResetPrefillDeferred() { prefill_deferred_rounds_ = 0; }

    // Rounds in which this prompt's chunk gave way to carried prompts
    // (prefill_chunk_yield_tokens): it was cut shorter or a carried prompt
    // ran beside it. Never reset, so prefill_chunk_yield_max_rounds bounds
    // the prompt across all its chunks.
    std::int32_t PrefillRoundsGivenWay() const { return prefill_rounds_given_way_; }
    void NotePrefillGaveWay() { ++prefill_rounds_given_way_; }

    // P role, deferred decode allocation: a pd::DestinationReadyEvent
    // arrived, so every Decode rank allocated the destination. Until then a
    // computed prompt waits for it in PrefillAwaitingDestination instead of
    // sending its KV.
    bool DestinationReady() const { return destination_ready_; }
    void MarkDestinationReady() { destination_ready_ = true; }

    // True when the last admission's headroom already covers every token
    // this request could still generate. Retracting such a request is pure
    // thrash -- its readmission must take back exactly what the retraction
    // freed -- so the victim policy skips it. (An undeclared budget is
    // never covered: nothing was reserved for it.)
    //
    // Judged against the budget that was open AT ADMISSION, never the
    // current one. The windows were sized then, and decode spends them
    // exactly as fast as it shrinks RemainingNewTokens(), so holding them
    // against today's remainder would count spent headroom as still held:
    // a request that outgrew a partial reserve would look covered the
    // moment its remainder dipped under the window, and once every
    // resident request looked covered nothing could be retracted to free
    // the next page.
    bool ReserveCoversGeneration(std::int32_t safe_steps) const {
        return max_new_tokens_ > 0 && escalatedWindows(safe_steps) >= RemainingNewTokensAtAdmission();
    }

    // Tokens generated so far / still permitted. Both compare against the
    // SUBMITTED prompt, which no retraction or restore changes.
    std::int32_t GeneratedTokens() const { return std::max(0, TokenSize() - submitted_prompt_size_); }
    std::int32_t RemainingNewTokens() const { return std::max(0, max_new_tokens_ - GeneratedTokens()); }
    bool HasDeclaredBudget() const { return max_new_tokens_ > 0; }
    // The submitted prompt plus the declared budget.
    std::int64_t TokenLimit() const { return std::int64_t{submitted_prompt_size_} + max_new_tokens_; }
    bool HasGeneratedOutput() const { return GeneratedTokens() > 0; }
    // The budget that was still open when the current admission was granted:
    // stamped by the admission events (a first chunk, a restore), frozen for
    // the admission's whole life where RemainingNewTokens() shrinks with
    // every decode.
    std::int32_t RemainingNewTokensAtAdmission() const {
        return std::max(0, max_new_tokens_ - generated_tokens_at_admission_);
    }

    // Longest prompt prefix the admission probe may claim from the prefix
    // cache (RequestSpec::max_cached_prefix_tokens); INT32_MAX means
    // unbounded. Only a first admission probes: a restore copies the
    // request's own image back and matches nothing.
    std::int32_t MaxCachedPrefixTokens() const { return max_cached_prefix_tokens_; }

    template <typename Event>
    void Apply(Event&& event) {
        // An admission that secures headroom records the generation budget it
        // saw, so the retraction exemption is judged against that budget and
        // not today's remainder.
        if constexpr (std::same_as<std::remove_cvref_t<Event>, fsm::SchedulePrefillFirstChunkEvent> ||
                      std::same_as<std::remove_cvref_t<Event>, fsm::ScheduleRestoreEvent>) {
            generated_tokens_at_admission_ = GeneratedTokens();
        }
        state_ = std::visit(
            [&event](auto&& state) -> fsm::State {
                return fsm::ToState(std::forward<Event>(event)(std::forward<decltype(state)>(state)));
            },
            std::move(state_));
        if constexpr (std::same_as<std::remove_cvref_t<Event>, fsm::SchedulePrefillFirstChunkEvent>) {
            forwardResources("first admission").req_pool_index.BindOwner(id_, admission_id_);
        }
    }

    template <typename State>
    bool Is() const {
        return std::holds_alternative<State>(state_);
    }

    template <typename... States>
    bool IsAnyOf() const {
        return (std::holds_alternative<States>(state_) || ...);
    }

    template <typename State>
    State* GetIf() {
        return std::get_if<State>(&state_);
    }

    template <typename State>
    const State* GetIf() const {
        return std::get_if<State>(&state_);
    }

    fsm::AdmissionResources* AdmissionResourcesPtr() {
        return std::visit(
            [](auto& state) -> fsm::AdmissionResources* {
                using State = std::remove_cvref_t<decltype(state)>;
                if constexpr (std::same_as<State, fsm::Prefetching>) {
                    return &state.Admission();
                } else if constexpr (std::same_as<State, fsm::Submitted> || std::same_as<State, fsm::Bootstrapping> ||
                                     std::same_as<State, fsm::PeerLooking>) {
                    return &state.admission;
                }
                return nullptr;
            },
            state_);
    }

    const fsm::AdmissionResources* AdmissionResourcesPtr() const {
        return std::visit(
            [](const auto& state) -> const fsm::AdmissionResources* {
                using State = std::remove_cvref_t<decltype(state)>;
                if constexpr (std::same_as<State, fsm::Prefetching>) {
                    return &state.Admission();
                } else if constexpr (std::same_as<State, fsm::Submitted> || std::same_as<State, fsm::Bootstrapping> ||
                                     std::same_as<State, fsm::PeerLooking>) {
                    return &state.admission;
                }
                return nullptr;
            },
            state_);
    }

    bool AwaitsBootstrap() const {
        const auto* prefetch = GetIf<fsm::Prefetching>();
        return Is<fsm::Bootstrapping>() || (prefetch != nullptr && prefetch->AwaitsBootstrap());
    }

    // True in every state that carries ForwardResources. Ready preparation
    // may also own physical pages in AdmissionResources before it is runnable.
    // Other Bootstrapping, Submitted, Prefetching, Retracted and Finished
    // states hold no pages; Restoring owns fresh pages being filled.
    bool HoldsPages() const {
        return std::visit(Overloaded{
                              [](const fsm::HoldsForwardResources auto&) { return true; },
                              [](const auto&) { return false; },
                          },
                          state_);
    }

    // Forwards scheduled for this request whose results have not come back.
    // Every state that holds pages answers this; the page-less ones
    // (Submitted, Retracted, Finished) owe nothing by construction.
    std::int32_t ResultsInFlight() const {
        return std::visit(Overloaded{
                              [](const fsm::HoldsForwardResources auto& s) { return s.resources.results_in_flight; },
                              [](const auto&) { return 0; },
                          },
                          state_);
    }

    void TrackScheduledForward() {
        std::visit(Overloaded{
                       [](fsm::HoldsForwardResources auto& s) { s.resources.TrackScheduledForward(); },
                       [](auto&) {},
                   },
                   state_);
    }

    void NoteResultLanded() {
        std::visit(Overloaded{
                       [](fsm::HoldsForwardResources auto& s) { s.resources.ResultLanded(); },
                       [](auto&) {},
                   },
                   state_);
    }

    std::vector<std::span<const std::int32_t>> FullPrefixPages(bool except_last) const {
        return token_container_.FullPrefixPages(prefix_granularity_, except_last);
    }
    // Full prefix pages [first_page, past_end_page), all of them complete. A
    // step hashes only the pages it completed through this, never a view of
    // the whole context.
    std::vector<std::span<const std::int32_t>> PrefixPages(std::int32_t first_page, std::int32_t past_end_page) const {
        return token_container_.PrefixPages(prefix_granularity_, first_page, past_end_page);
    }
    // Immutable input-page identities, owned by this request. Admission may
    // retry against changing cache contents without hashing the input again.
    // Every returned span stays valid, with unchanged contents, for the
    // request's lifetime: later calls only append to the same storage.
    std::span<const std::string> PromptPrefixHashes();
    // Compute only the requested prompt prefix; storage can be bounded below
    // the admission frontier. Later calls extend the same immutable chain.
    std::span<const std::string> PromptPrefixHashes(std::int32_t num_pages);
    // Append complete pages, reusing prompt identities already computed by
    // admission or storage. Does not force hashing an unfinished prompt.
    void AppendPrefixHashes(std::vector<std::string>& hashes, std::int32_t num_pages) const;
    // The external KV-event hashes (HashKvBlock) of the first num_pages full
    // pages, each chained on the one before. A page is hashed once, the first
    // time it is asked for: its tokens never change.
    std::span<const std::uint64_t> KvEventBlockHashes(std::size_t num_pages);
    // Looks up a previously cached or remembered KV-event block hash for `page`
    // without forcing FNV-1a hashing of earlier cached prefix pages.
    std::optional<std::uint64_t> CachedKvEventBlockHash(std::size_t page) const noexcept;
    // Records an already-known KV-event block hash (from `kv_event_boundaries_`
    // or newly computed) when extending this request's contiguous cached window.
    void RememberKvEventBlockHash(std::size_t page, std::uint64_t hash);
    std::span<const std::int32_t> TokenSlice(std::int32_t begin, std::int32_t size) const {
        return token_container_.TokenSlice(TokenContainer::Window{.begin = begin, .size = size});
    }
    // The partial prefix page ending at num_computed_tokens, hashed under
    // `prior` (the chain hash of the last full page below it, "" for page 0);
    // nullopt when the frontier is page-aligned.
    std::optional<TailPublication> TailPublicationAt(std::int32_t num_computed_tokens, const std::string& prior) const;

    std::int32_t TokenSize() const { return token_container_.Size(); }
    std::int32_t LastToken() const { return token_container_.LastToken(); }
    // P role: the drafter candidates that arrived with the final chunk's
    // ExtendResult, held until the remote-decode operation carries them out.
    void StoreSpecCandidates(std::vector<std::int32_t> ids) { spec_candidate_ids_ = std::move(ids); }
    std::vector<std::int32_t> TakeSpecCandidates() { return std::exchange(spec_candidate_ids_, {}); }
    std::int32_t PrefillSize() const { return token_container_.PrefillSize(); }
    PrefillInfo CurrentPrefillInfo() const;
    // Tokens whose KV and state the ordered forward stream has written, or
    // is writing, ahead of any later plan: the end of a scheduled prefill
    // window, or -- once decoding -- every token but the last, which is the
    // sampled input the next forward computes. Exact for any verify width;
    // the frontier for prefix publication and retention.
    std::int32_t NumComputedTokens() const;

    std::int32_t UnscheduledPrefillSize() const {
        return std::visit(Overloaded{
                              [](const fsm::Submitted&) -> std::int32_t { return -1; },
                              [this](const fsm::Prefilling& state) -> std::int32_t {
                                  return PrefillSize() - (state.window.begin + state.window.size);
                              },
                              [](const auto&) -> std::int32_t { return 0; },
                          },
                          state_);
    }

    std::int32_t RequestPoolIndex() const { return forwardResources("RequestPoolIndex").RequestPoolIndex(); }

    bool HasDecodeSlot() const { return forwardResources("HasDecodeSlot").decode_slot.valid(); }

    // Execution workspace row in 1..max_batch_size (decode permit on Role::kD,
    // request row otherwise; -1 if unassigned). Requires ForwardResources.
    // See docs/design/scheduler.md#execution-slots.
    std::int32_t ExecutionSlot(Role role) const {
        const fsm::ForwardResources& resources = forwardResources("ExecutionSlot");
        if (role == Role::kD) {
            return resources.decode_slot.valid() ? resources.decode_slot.slot_ : -1;
        }
        return resources.RequestPoolIndex();
    }

    // Whether a forward ran under the current ForwardResources (requires ForwardResources).
    bool ExecutionSlotForwarded() const { return forwardResources("ExecutionSlotForwarded").execution_slot_forwarded; }

    // The reference must not outlive the request or cross Request::Apply.
    fsm::ForwardResources& ForwardResourcesRef() { return forwardResources("ForwardResourcesRef"); }

    const std::vector<BlockTable>& BlockTablesRef() const { return forwardResources("BlockTablesRef").block_tables; }

    std::vector<BlockTable>& BlockTablesRef() { return forwardResources("BlockTablesRef").block_tables; }

    // The copy-in blocks the request holds for its prompt end
    // (fsm::ForwardResources::copy_in_blocks).
    std::vector<std::vector<CacheBlockRef>>& CopyInBlocksRef() {
        return forwardResources("CopyInBlocksRef").copy_in_blocks;
    }

    fsm::CacheProgress CacheProgress() const { return forwardResources("CacheProgress").cache_progress; }
    // Written by the scheduler when an admission succeeds, like the block
    // tables the same admission fills: resources and progress land at
    // admission time, and a state transition only moves them on.
    fsm::CacheProgress& CacheProgressRef() { return forwardResources("CacheProgressRef").cache_progress; }

    // True from a restore's ACK until the first decode is scheduled: the
    // device holds no in-flight capture for the request's next input, so that
    // decode carries its token explicitly (fsm::RestoreMarker).
    bool ResumedByRestore() const {
        return std::visit(Overloaded{
                              [](const fsm::PrefillDone& state) { return state.ResumedByRestore(); },
                              [](const fsm::Decoding& state) { return state.ResumedByRestore(); },
                              [](const auto&) { return false; },
                          },
                          state_);
    }

    std::int32_t ReserveNumTokensInNextScheduleEvent() const {
        return std::visit(
            Overloaded{
                [](const fsm::PrefillDone& state) { return state.ReserveNumTokensInNextScheduleEvent(); },
                [](const fsm::PrefillAwaitingResult& state) { return state.ReserveNumTokensInNextScheduleEvent(); },
                [](const fsm::PrefillAwaitingDestination& state) {
                    return state.ReserveNumTokensInNextScheduleEvent();
                },
                [](const fsm::Decoding& state) { return state.ReserveNumTokensInNextScheduleEvent(); },
                [this](const auto&) -> std::int32_t {
                    throw std::logic_error(
                        "Request::ReserveNumTokensInNextScheduleEvent: expected PrefillDone or Decoding; got " +
                        StateName());
                },
            },
            state_);
    }

    std::string StateName() const {
        return std::visit(
            Overloaded{
                [](const fsm::Bootstrapping&) -> std::string { return "Bootstrapping"; },
                [](const fsm::Submitted&) -> std::string { return "Submitted"; },
                [](const fsm::Prefetching&) -> std::string { return "Prefetching"; },
                [](const fsm::PeerLooking&) -> std::string { return "PeerLooking"; },
                [](const fsm::Prefilling&) -> std::string { return "Prefilling"; },
                [](const fsm::RemotePrefilling&) -> std::string { return "RemotePrefilling"; },
                [](const fsm::PrefillAwaitingResult&) -> std::string { return "PrefillAwaitingResult"; },
                [](const fsm::PrefillAwaitingDestination&) -> std::string { return "PrefillAwaitingDestination"; },
                [](const fsm::PrefillDone&) -> std::string { return "PrefillDone"; },
                [](const fsm::Decoding&) -> std::string { return "Decoding"; },
                [](const fsm::PdTransferring&) -> std::string { return "PdTransferring"; },
                [](const fsm::Retracted&) -> std::string { return "Retracted"; },
                [](const fsm::Restoring&) -> std::string { return "Restoring"; },
                [](const fsm::Finishing&) -> std::string { return "Finishing"; },
                [](const fsm::Finished&) -> std::string { return "Finished"; },
            },
            state_);
    }

private:
    friend struct SchedulerTestAccess;
    fsm::ForwardResources& forwardResources(const char* operation);
    const fsm::ForwardResources& forwardResources(const char* operation) const;
    // One safe-step window plus one per retraction, in int64: 2^19
    // retractions of 4096-step windows already pass INT32_MAX.
    std::int64_t escalatedWindows(std::int32_t safe_steps) const {
        return std::int64_t{safe_steps} * (std::int64_t{retraction_count_} + 1);
    }

    std::string id_;
    std::uint64_t admission_id_{0};
    bool imported_ready_{false};
    std::optional<ReadyClaim> ready_claim_;
    std::uint64_t ready_sequence_{0};
    std::uint64_t restore_sequence_{0};
    std::string session_id_;
    std::string cache_group_id_;
    std::string peer_holder_;
    std::vector<std::int32_t> shared_prefix_tokens_;
    SessionAccess session_access_;
    TokenContainer token_container_;
    std::int32_t submitted_prompt_size_{0};
    std::int32_t max_new_tokens_{0};
    std::int32_t max_cached_prefix_tokens_{std::numeric_limits<std::int32_t>::max()};
    std::int32_t retraction_count_{0};
    std::int32_t forced_retraction_count_{0};
    std::int32_t prefill_deferred_rounds_{0};
    std::int32_t prefill_rounds_given_way_{0};
    // GeneratedTokens() when the current admission was granted.
    std::int32_t generated_tokens_at_admission_{0};
    std::vector<std::int32_t> spec_candidate_ids_;
    bool destination_ready_{false};
    std::int32_t prefix_granularity_{};
    std::optional<std::vector<std::string>> prompt_prefix_hashes_{};
    std::size_t kv_event_block_hash_begin_{0};
    std::vector<std::uint64_t> kv_event_block_hashes_;
    fsm::State state_;
};

}  // namespace tokenspeed
