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
        // removes prompts admitted by carry before reusing the ranking.
        if (pending_.empty()) return std::nullopt;
        // Stable ties and protected requests retain submission order. Age is
        // read after every successful first admission, including within a batch.
        auto selected = pending_.begin();
        if (context.Config().short_prefill_aging == ShortPrefillAging::kDisabled) {
            selected = std::ranges::min_element(pending_, {}, &Candidate::remaining_tokens);
        } else if (context.Config().short_prefill_aging == ShortPrefillAging::kWaitTime) {
            const auto cutoff =
                std::chrono::steady_clock::now() - std::chrono::seconds{context.Config().short_prefill_wait_seconds};
            selected = std::ranges::min_element(pending_, {}, [cutoff](const Candidate& prompt) {
                const bool aged = prompt.request->SubmittedAt() <= cutoff &&
                                  prompt.remaining_tokens != std::numeric_limits<std::int32_t>::max();
                return std::pair{!aged, aged ? 0 : prompt.remaining_tokens};
            });
        } else if (context.Config().short_prefill_aging == ShortPrefillAging::kWaitRounds) {
            selected = std::ranges::min_element(
                pending_, {}, [chunk = context.Config().max_scheduled_tokens](const Candidate& prompt) {
                    const auto age = prompt.request->GetIf<fsm::Submitted>()->admission.short_prefill_age;
                    const bool aged =
                        age >= kPrefillAgeRounds && prompt.remaining_tokens != std::numeric_limits<std::int32_t>::max();
                    const auto work = aged ? std::min(prompt.remaining_tokens, chunk) : prompt.remaining_tokens;
                    return std::pair{work, aged ? -age : std::int64_t{0}};
                });
        } else {
            // Bypasses can accrue between admissions in the same batch.
            selected = std::ranges::min_element(pending_, {}, [](const Candidate& prompt) {
                const bool aged =
                    prompt.request->GetIf<fsm::Submitted>()->admission.short_prefill_age >= kMaxPrefillBypasses;
                return std::pair{!aged, aged ? 0 : prompt.remaining_tokens};
            });
        }
        const PrefillCandidate candidate{selected->index, selected->request};
        pending_.erase(selected);
        return candidate;
    }
    void Fill(PrefillSchedulingContext& context, std::optional<std::vector<WholePrompt>>&, std::size_t) {
        Load(context);  // A resident's admission has now published its progress.
        while (!context.Budget().stopped && context.Budget().request_slots > 0) {
            // The carry may have admitted a ranked prompt. Remove it before
            // the rank comparison reads its waiting-state bypass count.
            const auto budget = context.Budget();
            std::erase_if(pending_, [&context, budget](const auto& prompt) {
                return !prompt.request->template Is<fsm::Submitted>() || !context.Eligible(*prompt.request) ||
                       prompt.remaining_tokens > budget.tokens;
            });
            const auto candidate = Next(context);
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
    void Load(PrefillSchedulingContext& context) {
        if (loaded_) return;
        loaded_ = true;
        const auto candidates = context.Candidates();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (request->Is<fsm::Submitted>() && context.Eligible(*request)) {
                pending_.push_back({request, index, context.EstimateRemaining(*request)});
            }
        }
    }
    bool loaded_{false};
    std::vector<Candidate> pending_;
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
        if (result.status == PrefillAdmissionStatus::kCapacityBlocked && resident) return false;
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

bool EarlyPrefillSearch::TrySchedule(PrefillSchedulingContext& context) {
    constexpr std::size_t kMaxProbes = 32;
    constexpr std::int32_t kMaxEarlyTokens = 8192;
    const auto budget = context.Budget();
    if (budget.stopped || budget.request_slots < 2 || budget.batch_slots < 2 || budget.tokens < 2) return false;

    const auto candidates = context.Candidates();
    // Keep the cursor independent of running decodes. A resident chunk
    // always keeps its place, even if two submitted prompts are ready.
    // A closed prefill gate rejects every prompt alike, so it returns here,
    // before the cursor or the saved shortest prompt changes.
    std::vector<std::size_t> waiting;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto* request = candidates[i];
        if (request->Is<fsm::Prefilling>()) return false;
        if (request->Is<fsm::Submitted>() && request->PrefillDeferredRounds() >= SchedulerConfig::kEarlyPrefillRounds &&
            context.Eligible(*request) && context.PrefillAllowed(*request)) {
            waiting.push_back(i);
        }
    }
    if (waiting.size() < 2) return false;

    // Rotate through deep queues. If the previous shortest is outside this
    // window, spend one probe on it so prompts in different windows can pair.
    const bool rotate = waiting.size() > kMaxProbes;
    if (rotate) {
        next_ %= waiting.size();
        std::rotate(waiting.begin(), waiting.begin() + next_, waiting.end());
        auto advance = kMaxProbes;
        if (previous_best_id_) {
            const auto tail = std::span{waiting}.subspan(kMaxProbes);
            const auto saved = std::ranges::find(tail, *previous_best_id_,
                                                 [&](std::size_t i) -> const auto& { return candidates[i]->Id(); });
            if (saved != tail.end()) {
                --advance;
                waiting[advance] = *saved;
            }
        }
        next_ = (next_ + advance) % waiting.size();
        waiting.resize(kMaxProbes);
        std::ranges::sort(waiting);
    }

    const auto limit = std::min(budget.tokens, kMaxEarlyTokens);
    std::vector<WholePrompt> prompts;
    for (const auto i : waiting) {
        auto* request = candidates[i];
        // A prompt that leaves no page for a second one cannot pair, however
        // few input tokens its cached prefix leaves.
        const auto pages = CeilDiv(request->PrefillSize(), context.Config().prefix_granularity);
        if (context.Config().max_kv_page_num > 0 && pages >= budget.kv_pages) continue;
        const auto tokens = context.WholePromptTokens(*request, nullptr);
        if (tokens && *tokens <= limit) prompts.push_back({i, request, *tokens, pages});
    }
    std::ranges::stable_sort(prompts, {}, &WholePrompt::tokens);
    previous_best_id_.reset();
    if (rotate && !prompts.empty()) previous_best_id_ = prompts.front().request->Id();
    if (prompts.size() < 2 || prompts[1].tokens > limit - prompts[0].tokens) return false;

    if (context.Config().max_kv_page_num > 0 && std::int64_t{prompts[0].pages} + prompts[1].pages > budget.kv_pages)
        return false;

    // The first admission can change the next prefix match. Recheck the
    // remaining quota on every admission and never start a partial chunk.
    auto left = limit;
    for (const auto& prompt : prompts) {
        if (prompt.tokens > left || context.Budget().request_slots == 0) break;
        const auto result =
            context.Admit({{prompt.index, prompt.request}, left, 0, PrefillCompletion::kRequireComplete});
        if (result.status != PrefillAdmissionStatus::kScheduled) break;
        left -= result.input_tokens;
    }
    return left < limit;
}

std::unique_ptr<PrefillPolicy> MakePrefillPolicy(PrefillSchedulingPolicyKind kind, ShortPrefillAging aging) {
    switch (kind) {
        case PrefillSchedulingPolicyKind::kFifo:
            return std::make_unique<FifoPrefillPolicy>();
        case PrefillSchedulingPolicyKind::kShortPrefillFirst:
        case PrefillSchedulingPolicyKind::kShortPrefillFirstEarly:
            return std::make_unique<ShortPrefillFirstPolicy>(aging);
    }
    throw std::invalid_argument("Scheduler: unknown prefill_scheduling_policy");
}

}  // namespace tokenspeed
