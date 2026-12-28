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
#include <tuple>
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
    bool aging_priority;
};

// FIFO selection probes a bounded FIFO list once for carry and fill.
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
            prompts.push_back(
                {index, request, *tokens, CeilDiv(request->PrefillSize(), config.prefix_granularity), false});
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

template <typename NewPrompts>
CarryResult carryWholePrompts(PrefillSchedulingContext& context, std::span<const WholePrompt> prompts,
                              NewPrompts& new_prompts) {
    ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
    CarryResult result;
    for (const auto& prompt : prompts) {
        const auto budget = context.Budget();
        if (budget.stopped) return {result.admitted, true};
        if (!prompt.request->Is<fsm::Submitted>() || !context.Eligible(*prompt.request) ||
            prompt.tokens > budget.tokens) {
            if (prompt.aging_priority) {
                new_prompts.OnPriorityCarrySkipped(*prompt.request);
                return {result.admitted, false};
            }
            continue;
        }
        const auto admission =
            context.Admit({{prompt.index, prompt.request}, budget.tokens, 0, PrefillCompletion::kRequireComplete});
        if (admission.status == PrefillAdmissionStatus::kScheduled) {
            ++result.admitted;
            new_prompts.OnCarriedAdmitted(context, *prompt.request);
        } else if (admission.status == PrefillAdmissionStatus::kStopped) {
            return {result.admitted, true};
        } else if (prompt.aging_priority) {
            // The prompt placed first for aging could not run (evicted,
            // unavailable, or capacity-blocked). Leave the aging allowance
            // unspent and yield straight to ranked Fill so the next oldest
            // eligible prompt can take priority before younger carries run.
            new_prompts.OnPriorityCarrySkipped(*prompt.request);
            return {result.admitted, false};
        } else if (admission.status == PrefillAdmissionStatus::kCapacityBlocked) {
            return {result.admitted, true};
        }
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
    void OnAdmitted() {}
    void OnCarriedAdmitted(PrefillSchedulingContext&, const Request&) {}
    void OnPriorityCarrySkipped(const Request&) {}
    std::vector<WholePrompt> Carry(PrefillSchedulingContext& context, std::size_t from, bool holder_is_new,
                                   Request& holder, std::int32_t holder_max_pages) {
        Request* resident_holder = holder_is_new ? nullptr : &holder;
        if (!whole_prompts_) whole_prompts_ = wholePromptsAfter(context, from, resident_holder);
        return carriedPrompts(context, *whole_prompts_, from, holder_is_new, holder_max_pages);
    }
    void Fill(PrefillSchedulingContext& context, std::size_t from) {
        if (!whole_prompts_) whole_prompts_ = wholePromptsAfter(context, from, nullptr);
        const auto behind =
            std::ranges::find_if(*whole_prompts_, [from](const auto& prompt) { return prompt.index >= from; });
        carryWholePrompts(context, std::span<const WholePrompt>(behind, whole_prompts_->end()), *this);
    }

private:
    std::span<Request* const> pending_;
    std::size_t next_index_{0};
    std::optional<std::vector<WholePrompt>> whole_prompts_;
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
        const auto aging = context.Config().short_prefill_aging;
        pending_overdue_promotion_ = false;
        auto selected = pending_.begin();
        if (aging == ShortPrefillAging::kDisabled || (aging == ShortPrefillAging::kWaitTime && promoted_overdue_)) {
            selected = std::ranges::min_element(pending_, {}, &Candidate::remaining_tokens);
        } else if (aging == ShortPrefillAging::kWaitTime) {
            const auto cutoff = WaitTimeCutoff(context);
            selected = std::ranges::min_element(pending_, {}, [cutoff](const Candidate& prompt) {
                const bool aged = prompt.request->SubmittedAt() <= cutoff &&
                                  prompt.remaining_tokens != std::numeric_limits<std::int32_t>::max();
                return std::tuple{!aged, aged ? prompt.request->SubmittedAt() : cutoff,
                                  aged ? 0 : prompt.remaining_tokens};
            });
            pending_overdue_promotion_ = selected->request->SubmittedAt() <= cutoff &&
                                         selected->remaining_tokens != std::numeric_limits<std::int32_t>::max();
        } else if (aging == ShortPrefillAging::kWaitRounds) {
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
        last_selected_remaining_ = selected->remaining_tokens;
        pending_.erase(selected);
        return candidate;
    }
    void OnAdmitted() {
        admitted_any_ = true;
        if (pending_overdue_promotion_) {
            promoted_overdue_ = true;
            pending_overdue_promotion_ = false;
        }
    }
    void OnCarriedAdmitted(PrefillSchedulingContext& context, const Request& request) {
        admitted_any_ = true;
        if (context.Config().short_prefill_aging == ShortPrefillAging::kWaitTime && !promoted_overdue_ &&
            request.SubmittedAt() <= WaitTimeCutoff(context)) {
            promoted_overdue_ = true;
        }
    }
    void OnPriorityCarrySkipped(const Request& request) { skipped_priority_carry_ = &request; }
    std::vector<WholePrompt> Carry(PrefillSchedulingContext& context, std::size_t /*from*/, bool holder_is_new,
                                   Request& holder, std::int32_t holder_max_pages) {
        const auto& config = context.Config();
        const auto budget = context.Budget();
        const std::int64_t slots = std::int64_t{budget.request_slots} - (holder_is_new ? 1 : 0);
        const std::int64_t page_budget = std::int64_t{budget.kv_pages} - holder_max_pages;
        if (budget.batch_slots <= 1 || slots <= 0 || (config.max_kv_page_num > 0 && page_budget <= 0)) return {};
        // Skip carry construction when a new holder's uncached suffix plus
        // replay already fits the remaining token budget (YieldingChunkBudget
        // would ignore yield anyway, and junction cuts still run Fill).
        if (holder_is_new) {
            const std::int32_t holder_remaining =
                admitted_any_ ? context.EstimateRemaining(holder) : last_selected_remaining_;
            if (holder_remaining == std::numeric_limits<std::int32_t>::max() || holder_remaining <= budget.tokens) {
                return {};
            }
        }
        Request* resident_holder = holder_is_new ? nullptr : &holder;
        // A resident's admission publishes completed pages and checkpoints that
        // Fill must observe afterwards, so do not populate pending_ ahead of it.
        std::vector<Candidate> ranked;
        if (resident_holder != nullptr) {
            ranked = CollectCandidates(context, config.prefill_chunk_yield_tokens);
        } else {
            Load(context);
            ranked.reserve(pending_.size());
            for (const Candidate& prompt : pending_) {
                if (prompt.remaining_tokens <= config.prefill_chunk_yield_tokens) {
                    ranked.push_back(prompt);
                }
            }
        }
        if (ranked.empty()) return {};
        std::vector<WholePrompt> carried;
        std::int64_t tokens = 0;
        std::int64_t pages = 0;
        const auto try_carry = [&](const Candidate& prompt, bool aging_priority) {
            const auto count = static_cast<std::int64_t>(carried.size()) + 1;
            if (count + 1 > budget.batch_slots || count > slots) return false;
            if (tokens + prompt.remaining_tokens > config.prefill_chunk_yield_tokens) return false;
            if (!prompt.request->Is<fsm::Submitted>() || !context.Eligible(*prompt.request)) return false;
            const std::int32_t prompt_pages = CeilDiv(prompt.request->PrefillSize(), config.prefix_granularity);
            if (config.max_kv_page_num > 0 && pages + prompt_pages > page_budget) return false;
            const auto whole_tokens = context.WholePromptTokens(*prompt.request, resident_holder);
            if (!whole_tokens || tokens + *whole_tokens > config.prefill_chunk_yield_tokens) return false;
            tokens += *whole_tokens;
            pages += prompt_pages;
            carried.push_back({prompt.index, prompt.request, *whole_tokens, prompt_pages, aging_priority});
            return true;
        };
        const auto aging = config.short_prefill_aging;
        Request* priority_carried = nullptr;
        if (aging == ShortPrefillAging::kWaitTime && !promoted_overdue_ && !pending_overdue_promotion_) {
            const auto cutoff = WaitTimeCutoff(context);
            std::vector<Candidate> overdue;
            for (const Candidate& prompt : ranked) {
                if (prompt.request->SubmittedAt() <= cutoff) {
                    overdue.push_back(prompt);
                }
            }
            std::ranges::stable_sort(overdue, {},
                                     [](const Candidate& prompt) { return prompt.request->SubmittedAt(); });
            for (const Candidate& prompt : overdue) {
                if (try_carry(prompt, /*aging_priority=*/true)) {
                    priority_carried = prompt.request;
                    break;
                }
            }
        } else if (aging == ShortPrefillAging::kBypass) {
            for (const Candidate& prompt : ranked) {
                if (prompt.request->GetIf<fsm::Submitted>()->admission.short_prefill_age >= kMaxPrefillBypasses) {
                    if (try_carry(prompt, /*aging_priority=*/true)) {
                        priority_carried = prompt.request;
                        break;
                    }
                }
            }
        }
        if (aging == ShortPrefillAging::kWaitRounds) {
            std::ranges::stable_sort(ranked, {}, [](const Candidate& prompt) {
                const auto age = prompt.request->GetIf<fsm::Submitted>()->admission.short_prefill_age;
                const bool aged = age >= kPrefillAgeRounds;
                return std::pair{prompt.remaining_tokens, aged ? -age : std::int64_t{0}};
            });
        } else {
            std::ranges::stable_sort(ranked, {}, &Candidate::remaining_tokens);
        }
        for (const Candidate& prompt : ranked) {
            if (prompt.request == priority_carried) continue;
            const auto count = static_cast<std::int64_t>(carried.size()) + 1;
            if (count + 1 > budget.batch_slots || count > slots) break;
            if (tokens + prompt.remaining_tokens > config.prefill_chunk_yield_tokens) break;
            try_carry(prompt, /*aging_priority=*/false);
        }
        return carried;
    }
    void Fill(PrefillSchedulingContext& context, std::size_t) {
        Load(context);  // A resident's admission has now published its progress.
        while (!context.Budget().stopped && context.Budget().request_slots > 0) {
            // The carry may have admitted a ranked prompt or skipped a failed
            // aging-priority carry. Remove those before ranking reads waiting
            // state or retries the blocked priority prompt.
            const auto budget = context.Budget();
            std::erase_if(pending_, [this, &context, budget](const auto& prompt) {
                return prompt.request == skipped_priority_carry_ || !prompt.request->template Is<fsm::Submitted>() ||
                       !context.Eligible(*prompt.request) || prompt.remaining_tokens > budget.tokens;
            });
            const auto candidate = Next(context);
            if (!candidate) return;
            ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
            const auto result =
                context.Admit({*candidate, context.Budget().tokens, 0, PrefillCompletion::kRequireComplete});
            if (result.status == PrefillAdmissionStatus::kScheduled) {
                OnAdmitted();
            } else if (result.status == PrefillAdmissionStatus::kCapacityBlocked ||
                       result.status == PrefillAdmissionStatus::kStopped) {
                return;
            }
        }
    }

private:
    struct Candidate {
        Request* request;
        std::size_t index;
        std::int32_t remaining_tokens;
    };
    std::chrono::steady_clock::time_point WaitTimeCutoff(const PrefillSchedulingContext& context) {
        if (!wait_time_cutoff_) {
            wait_time_cutoff_ =
                std::chrono::steady_clock::now() - std::chrono::seconds{context.Config().short_prefill_wait_seconds};
        }
        return *wait_time_cutoff_;
    }
    static std::vector<Candidate> CollectCandidates(PrefillSchedulingContext& context, std::int32_t max_remaining) {
        std::vector<Candidate> result;
        const auto candidates = context.Candidates();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (request->Is<fsm::Submitted>() && context.Eligible(*request)) {
                const std::int32_t remaining = context.EstimateRemaining(*request);
                if (remaining <= max_remaining) {
                    result.push_back({request, index, remaining});
                }
            }
        }
        return result;
    }
    void Load(PrefillSchedulingContext& context) {
        if (loaded_) return;
        loaded_ = true;
        pending_ = CollectCandidates(context, std::numeric_limits<std::int32_t>::max());
    }
    bool loaded_{false};
    bool admitted_any_{false};
    bool promoted_overdue_{false};
    bool pending_overdue_promotion_{false};
    std::int32_t last_selected_remaining_{0};
    const Request* skipped_priority_carry_{nullptr};
    std::optional<std::chrono::steady_clock::time_point> wait_time_cutoff_;
    std::vector<Candidate> pending_;
};

// Shared serial policy: residents first; a partial keeps the line and only
// P-role whole prompts may use its remaining budget. New policies need not
// use this algorithm: Schedule can submit any safe selection and quota.
template <typename Selection, typename NewPrompts>
bool scheduleTier(PrefillSchedulingContext& context, Selection& selection, NewPrompts& new_prompts, bool resident) {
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
        std::int64_t yield_tokens = 0;
        if (config.prefill_chunk_yield_tokens > 0 &&
            request->PrefillPacing().rounds_given_way < config.prefill_chunk_yield_max_rounds &&
            (resident ? request->UnscheduledPrefillSize() : request->PrefillSize()) > budget.tokens) {
            const std::int64_t holder_end =
                resident ? std::int64_t{request->PrefillSize() - request->UnscheduledPrefillSize()} + budget.tokens
                         : request->PrefillSize();
            const auto holder_pages = CheckedInt32(CeilDiv(holder_end, std::int64_t{config.prefix_granularity}));
            carried = new_prompts.Carry(context, from, !resident, *request, holder_pages);
            for (const auto& prompt : carried) yield_tokens += prompt.tokens;
        }
        const auto result =
            context.Admit({*candidate, budget.tokens, CheckedInt32(yield_tokens), PrefillCompletion::kAllowPartial});
        if (result.status == PrefillAdmissionStatus::kStopped) return false;
        if (result.status == PrefillAdmissionStatus::kCapacityBlocked && resident) return false;
        if (result.status != PrefillAdmissionStatus::kScheduled) continue;
        selection.OnAdmitted();
        if (!result.incomplete) continue;
        const auto carry = carryWholePrompts(context, carried, new_prompts);
        if (carry.admitted > 0 || result.chunk_gave_way)
            ++request->GetIf<fsm::Prefilling>()->prefill.pacing.rounds_given_way;
        if (config.role == Role::kP && !carry.stopped && !context.Budget().stopped) {
            new_prompts.Fill(context, from);
        }
        return false;
    }
}

template <typename Selection>
void scheduleSerial(PrefillSchedulingContext& context) {
    FifoSelection residents{context};
    Selection new_prompts{context};
    if (scheduleTier(context, residents, new_prompts, true)) {
        scheduleTier(context, new_prompts, new_prompts, false);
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
