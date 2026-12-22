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

#include "scheduler/prefill_policy.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/profile_span.h"
#include "fsm/forward_states.h"
#include "scheduler/request.h"
#include "scheduler/types.h"
#include "utils.h"

namespace tokenspeed {
namespace {

constexpr std::int64_t kMaxPrefillBypasses = 8;
constexpr std::int32_t kPrefillAgeRounds = 4;
constexpr std::int32_t kMaxYieldProbesPerRound = 8;

struct WholePrompt {
    std::size_t index;
    Request* request;
    std::int32_t tokens;
    std::int32_t pages;
};

// The serial policies probe a bounded FIFO list once for carry and FIFO fill.
std::vector<WholePrompt> wholePromptsAfter(PrefillSchedulingContext& context, std::size_t from,
                                           Request* resident_holder) {
    const auto& config = context.Config();
    const auto candidates = context.Candidates();
    std::vector<WholePrompt> prompts;
    std::int32_t probes = 0;
    for (std::size_t index = from; index < candidates.size() && probes < kMaxYieldProbesPerRound; ++index) {
        Request* request = candidates[index];
        if (!request->Is<fsm::Submitted>() || !context.Eligible(*request)) continue;
        ++probes;
        const auto tokens = context.WholePromptTokens(*request, resident_holder);
        if (tokens && *tokens <= std::max(config.prefill_chunk_yield_tokens, context.Budget().tokens)) {
            prompts.push_back({index, request, *tokens, CeilDiv(request->PrefillSize(), config.prefix_granularity)});
        }
    }
    return prompts;
}

std::vector<WholePrompt> carriedPrompts(PrefillSchedulingContext& context, std::span<const WholePrompt> prompts,
                                        std::size_t from, bool holder_is_new, std::int32_t holder_max_pages) {
    const auto& config = context.Config();
    const auto budget = context.Budget();
    const std::int64_t slots = std::int64_t{budget.request_slots} - (holder_is_new ? 1 : 0);
    const std::int64_t page_budget = std::int64_t{budget.kv_pages} - holder_max_pages;
    std::vector<WholePrompt> carried;
    std::int64_t tokens = 0;
    std::int64_t pages = 0;
    for (const auto& prompt : prompts) {
        if (prompt.index < from || prompt.tokens > config.prefill_chunk_yield_tokens ||
            !prompt.request->Is<fsm::Submitted>() || !context.Eligible(*prompt.request))
            continue;
        const auto count = static_cast<std::int64_t>(carried.size()) + 1;
        if (tokens + prompt.tokens > config.prefill_chunk_yield_tokens || count + 1 > budget.batch_slots ||
            count > slots || (config.max_kv_page_num > 0 && pages + prompt.pages > page_budget))
            break;
        tokens += prompt.tokens;
        pages += prompt.pages;
        carried.push_back(prompt);
    }
    return carried;
}

struct CarryResult {
    std::int32_t admitted{0};
    bool stopped{false};
};

CarryResult carryWholePrompts(PrefillSchedulingContext& context, std::span<const WholePrompt> prompts) {
    ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
    CarryResult result;
    for (const auto& prompt : prompts) {
        const auto budget = context.Budget();
        if (budget.stopped) return {result.admitted, true};
        if (!prompt.request->Is<fsm::Submitted>() || !context.Eligible(*prompt.request) ||
            prompt.tokens > budget.tokens)
            continue;
        const auto admission =
            context.Admit({{prompt.index, prompt.request}, budget.tokens, 0, PrefillCompletion::kRequireComplete});
        if (admission.status == PrefillAdmissionStatus::kScheduled)
            ++result.admitted;
        else if (admission.status == PrefillAdmissionStatus::kCapacityBlocked ||
                 admission.status == PrefillAdmissionStatus::kStopped)
            return {result.admitted, true};
    }
    return result;
}

class FifoSelection {
public:
    explicit FifoSelection(PrefillSchedulingContext& context) : pending_{context.Candidates()} {}
    std::optional<PrefillCandidate> Next(PrefillSchedulingContext&) {
        if (pending_.empty()) return std::nullopt;
        Request* request = pending_.front();
        pending_ = pending_.subspan(1);
        return PrefillCandidate{next_index_++, request};
    }
    void Fill(PrefillSchedulingContext& context, std::optional<std::vector<WholePrompt>>& whole_prompts,
              std::size_t from) {
        if (!whole_prompts) whole_prompts = wholePromptsAfter(context, from, nullptr);
        const auto behind =
            std::ranges::find_if(*whole_prompts, [from](const auto& prompt) { return prompt.index >= from; });
        carryWholePrompts(context, std::span<const WholePrompt>(behind, whole_prompts->end()));
    }

private:
    std::span<Request* const> pending_;
    std::size_t next_index_{0};
};

class ShortPrefillSelection {
public:
    explicit ShortPrefillSelection(PrefillSchedulingContext&) {}
    std::optional<PrefillCandidate> Next(PrefillSchedulingContext& context) {
        Load(context);
        // Ordinary admission changes only the popped request's state. Fill
        // skips prompts admitted by carry or exceeding the remaining budget.
        return popNext(context, std::numeric_limits<std::int32_t>::max(), /*check_eligible=*/false);
    }
    void Fill(PrefillSchedulingContext& context, std::optional<std::vector<WholePrompt>>&, std::size_t) {
        Load(context);  // A resident's admission has now published its progress.
        while (!context.Budget().stopped && context.Budget().request_slots > 0) {
            const auto candidate = popNext(context, context.Budget().tokens, /*check_eligible=*/true);
            if (!candidate) return;
            ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
            const auto result =
                context.Admit({*candidate, context.Budget().tokens, 0, PrefillCompletion::kRequireComplete});
            if (result.status == PrefillAdmissionStatus::kCapacityBlocked ||
                result.status == PrefillAdmissionStatus::kStopped)
                return;
        }
    }

private:
    struct Candidate {
        Request* request;
        std::size_t index;
        std::int32_t remaining_tokens;
    };
    struct HeapEntry {
        std::int32_t primary;
        std::int64_t secondary;
        std::size_t pos;
    };
    struct WaitExpiration {
        std::chrono::steady_clock::time_point submitted_at;
        std::size_t pos;
    };
    // Min-heap comparators (std::make_heap is a max-heap); `pos` preserves submission order.
    static bool worseRank(const HeapEntry& a, const HeapEntry& b) noexcept {
        if (a.primary != b.primary) return a.primary > b.primary;
        if (a.secondary != b.secondary) return a.secondary > b.secondary;
        return a.pos > b.pos;
    }
    static bool laterSubmission(const WaitExpiration& a, const WaitExpiration& b) noexcept {
        if (a.submitted_at != b.submitted_at) return a.submitted_at > b.submitted_at;
        return a.pos > b.pos;
    }
    static HeapEntry makeHeapEntry(ShortPrefillAging aging, const Request& request, std::int32_t remaining,
                                   std::int32_t chunk, std::size_t pos,
                                   std::chrono::steady_clock::time_point wait_cutoff) {
        switch (aging) {
            case ShortPrefillAging::kDisabled:
                return HeapEntry{.primary = remaining, .secondary = 0, .pos = pos};
            case ShortPrefillAging::kWaitRounds: {
                const std::int64_t age = request.GetIf<fsm::Submitted>()->admission.short_prefill_age;
                const bool aged = age >= kPrefillAgeRounds && remaining != std::numeric_limits<std::int32_t>::max();
                const std::int32_t work = aged ? std::min(remaining, chunk) : remaining;
                return HeapEntry{.primary = work, .secondary = aged ? -age : std::int64_t{0}, .pos = pos};
            }
            case ShortPrefillAging::kBypass: {
                const bool aged = request.GetIf<fsm::Submitted>()->admission.short_prefill_age >= kMaxPrefillBypasses;
                return HeapEntry{
                    .primary = aged ? 0 : 1,
                    .secondary = aged ? std::int64_t{0} : std::int64_t{remaining},
                    .pos = pos,
                };
            }
            case ShortPrefillAging::kWaitTime: {
                const bool overdue =
                    remaining != std::numeric_limits<std::int32_t>::max() && request.SubmittedAt() <= wait_cutoff;
                return HeapEntry{
                    .primary = overdue ? 0 : 1,
                    .secondary = overdue ? std::int64_t{0} : std::int64_t{remaining},
                    .pos = pos,
                };
            }
        }
        throw std::invalid_argument("Scheduler: unhandled ShortPrefillAging mode");
    }
    bool exceedsBudget(const HeapEntry& top, std::int32_t max_remaining_tokens) const {
        switch (aging_) {
            case ShortPrefillAging::kDisabled:
            case ShortPrefillAging::kWaitRounds:
                return top.primary > max_remaining_tokens;
            case ShortPrefillAging::kBypass:
            case ShortPrefillAging::kWaitTime:
                return top.primary != 0 && top.secondary > max_remaining_tokens;
        }
        throw std::invalid_argument("Scheduler: unhandled ShortPrefillAging mode");
    }
    static bool isFillEligible(const Candidate& candidate, const PrefillSchedulingContext& context,
                               std::int32_t max_remaining_tokens) {
        return candidate.request->Is<fsm::Submitted>() && context.Eligible(*candidate.request) &&
               candidate.remaining_tokens <= max_remaining_tokens;
    }
    std::optional<PrefillCandidate> tryTakeCandidate(std::size_t pos, PrefillSchedulingContext& context,
                                                     std::int32_t max_remaining_tokens, bool check_eligible) {
        if (!active_[pos]) return std::nullopt;
        const Candidate& candidate = candidates_[pos];
        active_[pos] = 0;
        if (check_eligible && !isFillEligible(candidate, context, max_remaining_tokens)) {
            return std::nullopt;
        }
        return PrefillCandidate{candidate.index, candidate.request};
    }
    std::optional<PrefillCandidate> popNext(PrefillSchedulingContext& context, std::int32_t max_remaining_tokens,
                                            bool check_eligible) {
        // Under bypass aging, FirstAdmissionSucceeded increments only the
        // oldest still-Submitted prompt in FIFO order, so only the front live
        // candidate in candidates_ can cross kMaxPrefillBypasses after Load().
        // Any prompt already aged at Load() sits at the top of rank_heap_ in
        // submission order.
        if (aging_ == ShortPrefillAging::kBypass) {
            while (fifo_head_ < candidates_.size()) {
                if (!active_[fifo_head_]) {
                    ++fifo_head_;
                    continue;
                }
                const Candidate& front = candidates_[fifo_head_];
                const auto* submitted = front.request->GetIf<fsm::Submitted>();
                if (submitted == nullptr || (check_eligible && !isFillEligible(front, context, max_remaining_tokens))) {
                    active_[fifo_head_] = 0;
                    ++fifo_head_;
                    continue;
                }
                if (submitted->admission.short_prefill_age >= kMaxPrefillBypasses) {
                    active_[fifo_head_] = 0;
                    ++fifo_head_;
                    return PrefillCandidate{front.index, front.request};
                }
                break;
            }
        } else if (aging_ == ShortPrefillAging::kWaitTime && !wait_expirations_.empty()) {
            // Load() already ranked overdue prompts at primary = 0; wait_expirations_
            // holds only future expirations, and promoted entries push a primary = 0
            // copy whose stale primary = 1 entry is later dropped via active_.
            const auto wait_cutoff = context.Now() - std::chrono::seconds{wait_seconds_};
            while (!wait_expirations_.empty() && wait_expirations_.front().submitted_at <= wait_cutoff) {
                std::pop_heap(wait_expirations_.begin(), wait_expirations_.end(), laterSubmission);
                const std::size_t pos = wait_expirations_.back().pos;
                wait_expirations_.pop_back();
                if (!active_[pos]) continue;
                rank_heap_.push_back(HeapEntry{.primary = 0, .secondary = 0, .pos = pos});
                std::push_heap(rank_heap_.begin(), rank_heap_.end(), worseRank);
            }
        }
        while (!rank_heap_.empty()) {
            if (check_eligible && exceedsBudget(rank_heap_.front(), max_remaining_tokens)) {
                return std::nullopt;
            }
            std::pop_heap(rank_heap_.begin(), rank_heap_.end(), worseRank);
            const HeapEntry entry = rank_heap_.back();
            rank_heap_.pop_back();
            if (auto taken = tryTakeCandidate(entry.pos, context, max_remaining_tokens, check_eligible)) {
                return taken;
            }
        }
        return std::nullopt;
    }
    void Load(PrefillSchedulingContext& context) {
        if (loaded_) return;
        loaded_ = true;
        const auto& config = context.Config();
        aging_ = config.short_prefill_aging;
        wait_seconds_ = config.short_prefill_wait_seconds;
        const std::int32_t chunk = config.max_scheduled_tokens;
        const auto candidates = context.Candidates();
        candidates_.reserve(candidates.size());
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (!request->Is<fsm::Submitted>() || !context.Eligible(*request)) continue;
            const std::int32_t remaining = context.EstimateRemaining(*request);
            candidates_.push_back(Candidate{.request = request, .index = index, .remaining_tokens = remaining});
        }
        const auto wait_cutoff = aging_ == ShortPrefillAging::kWaitTime
                                     ? context.Now() - std::chrono::seconds{wait_seconds_}
                                     : std::chrono::steady_clock::time_point{};
        rank_heap_.reserve(candidates_.size());
        if (aging_ == ShortPrefillAging::kWaitTime) {
            wait_expirations_.reserve(candidates_.size());
        }
        for (std::size_t pos = 0; pos < candidates_.size(); ++pos) {
            const Candidate& candidate = candidates_[pos];
            const HeapEntry entry =
                makeHeapEntry(aging_, *candidate.request, candidate.remaining_tokens, chunk, pos, wait_cutoff);
            rank_heap_.push_back(entry);
            if (aging_ == ShortPrefillAging::kWaitTime && entry.primary != 0 &&
                candidate.remaining_tokens != std::numeric_limits<std::int32_t>::max()) {
                wait_expirations_.push_back(
                    WaitExpiration{.submitted_at = candidate.request->SubmittedAt(), .pos = pos});
            }
        }
        active_.assign(candidates_.size(), 1);
        std::make_heap(rank_heap_.begin(), rank_heap_.end(), worseRank);
        if (!wait_expirations_.empty()) {
            std::make_heap(wait_expirations_.begin(), wait_expirations_.end(), laterSubmission);
        }
    }
    bool loaded_{false};
    ShortPrefillAging aging_{ShortPrefillAging::kBypass};
    std::int32_t wait_seconds_{0};
    std::size_t fifo_head_{0};
    std::vector<Candidate> candidates_;
    std::vector<std::uint8_t> active_;
    std::vector<HeapEntry> rank_heap_;
    std::vector<WaitExpiration> wait_expirations_;
};

// Shared serial policy: residents first; a partial keeps the line and only
// P-role whole prompts may use its remaining budget. New policies need not
// use this algorithm: Schedule can submit any safe selection and quota.
template <typename Selection, typename NewPrompts>
bool scheduleTier(PrefillSchedulingContext& context, Selection& selection, NewPrompts& new_prompts, bool resident,
                  std::optional<std::vector<WholePrompt>>& whole_prompts) {
    const auto& config = context.Config();
    while (true) {
        const auto budget = context.Budget();
        if (budget.stopped || (!resident && budget.request_slots == 0)) return false;
        const auto candidate = selection.Next(context);
        if (!candidate) return true;
        Request* request = candidate->request;
        if ((resident ? !request->Is<fsm::Prefilling>() : !request->Is<fsm::Submitted>()) ||
            !context.Eligible(*request))
            continue;
        if (!context.PrefillAllowed(*request)) return false;
        const std::size_t from = config.role == Role::kP && !resident ? candidate->index + 1 : 0;
        std::vector<WholePrompt> carried;
        std::int32_t yield_tokens = 0;
        if (config.prefill_chunk_yield_tokens > 0 &&
            request->PrefillRoundsGivenWay() < config.prefill_chunk_yield_max_rounds &&
            (resident ? request->UnscheduledPrefillSize() : request->PrefillSize()) > budget.tokens) {
            if (!whole_prompts) whole_prompts = wholePromptsAfter(context, from, resident ? request : nullptr);
            const std::int64_t holder_end =
                resident ? std::int64_t{request->PrefillSize() - request->UnscheduledPrefillSize()} + budget.tokens
                         : request->PrefillSize();
            const auto holder_pages =
                CheckedInt32(holder_end / config.prefix_granularity + (holder_end % config.prefix_granularity != 0));
            carried = carriedPrompts(context, *whole_prompts, from, !resident, holder_pages);
            for (const auto& prompt : carried) yield_tokens += prompt.tokens;
        }
        const auto result = context.Admit({*candidate, budget.tokens, yield_tokens, PrefillCompletion::kAllowPartial});
        if (result.status == PrefillAdmissionStatus::kStopped) return false;
        if (result.status == PrefillAdmissionStatus::kCapacityBlocked && (resident || result.device_capacity_exhausted))
            return false;
        if (result.status != PrefillAdmissionStatus::kScheduled || !result.incomplete) continue;
        const auto carry = carryWholePrompts(context, carried);
        if (carry.admitted > 0 || result.chunk_gave_way) request->NotePrefillGaveWay();
        if (config.role == Role::kP && !carry.stopped && !context.Budget().stopped) {
            new_prompts.Fill(context, whole_prompts, from);
        }
        return false;
    }
}

template <typename Selection>
void scheduleSerial(PrefillSchedulingContext& context) {
    FifoSelection residents{context};
    Selection new_prompts{context};
    std::optional<std::vector<WholePrompt>> whole_prompts;
    if (scheduleTier(context, residents, new_prompts, true, whole_prompts)) {
        scheduleTier(context, new_prompts, new_prompts, false, whole_prompts);
    }
}

class FifoPrefillPolicy final : public PrefillPolicy {
public:
    void Schedule(PrefillSchedulingContext& context) override { scheduleSerial<FifoSelection>(context); }
    void FirstAdmissionSucceeded(std::span<Request* const>, const Request&) override {}
};

class ShortPrefillFirstPolicy final : public PrefillPolicy {
public:
    explicit ShortPrefillFirstPolicy(ShortPrefillAging aging) : aging_{aging} {}
    void Schedule(PrefillSchedulingContext& context) override { scheduleSerial<ShortPrefillSelection>(context); }
    void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) override {
        if (aging_ != ShortPrefillAging::kBypass) return;
        // Only the oldest waiting prompt ages; aging every earlier prompt
        // would turn short-first back into FIFO after eight admissions.
        for (Request* older : fifo) {
            if (older == &admitted) break;
            if (auto* waiting = older->GetIf<fsm::Submitted>()) {
                waiting->admission.short_prefill_age =
                    std::min(kMaxPrefillBypasses, waiting->admission.short_prefill_age + 1);
                break;
            }
        }
    }

private:
    ShortPrefillAging aging_;
};

}  // namespace

std::unique_ptr<PrefillPolicy> MakePrefillPolicy(PrefillSchedulingPolicyKind kind, ShortPrefillAging aging) {
    switch (kind) {
        case PrefillSchedulingPolicyKind::kFifo:
            return std::make_unique<FifoPrefillPolicy>();
        case PrefillSchedulingPolicyKind::kShortPrefillFirst:
            return std::make_unique<ShortPrefillFirstPolicy>(aging);
    }
    throw std::invalid_argument("Scheduler: prefill_scheduling_policy must be fifo or short-prefill-first");
}

}  // namespace tokenspeed
