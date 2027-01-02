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
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const auto& prompt = prompts[i];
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
            if (new_prompts.OnCarriedAdmitted(context, *prompt.request, /*has_more_carried=*/i + 1 < prompts.size())) {
                return {result.admitted, false};
            }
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
    bool OnCarriedAdmitted(PrefillSchedulingContext&, const Request&, bool) { return false; }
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

struct EmptyCarryMemo {
    CarryCacheState state;
    std::int32_t max_yield{0};
    std::int64_t page_budget{0};
    std::vector<const Request*> scanned_submitted;
};

class ShortPrefillSelection {
public:
    explicit ShortPrefillSelection(std::optional<EmptyCarryMemo>& empty_carry) : empty_carry_{empty_carry} {}
    std::optional<PrefillCandidate> Next(PrefillSchedulingContext& context) {
        Load(context);
        // Ordinary admission changes only the popped request's state. Fill
        // removes prompts admitted by carry before reusing the ranking.
        if (pending_.empty()) return std::nullopt;
        // Stable ties and protected requests retain submission order. Age is
        // read after every successful first admission, including within a batch.
        const auto aging = context.Config().short_prefill_aging;
        aging_.pending_overdue_promotion = false;
        auto selected = pending_.begin();
        if (aging == ShortPrefillAging::kDisabled ||
            (aging == ShortPrefillAging::kWaitTime && aging_.promoted_overdue)) {
            selected = std::ranges::min_element(pending_, {}, &Candidate::remaining_tokens);
        } else if (aging == ShortPrefillAging::kWaitTime) {
            const auto cutoff = aging_.WaitTimeCutoff(context);
            selected = std::ranges::min_element(pending_, {}, [cutoff](const Candidate& prompt) {
                const bool aged = prompt.request->SubmittedAt() <= cutoff &&
                                  prompt.remaining_tokens != std::numeric_limits<std::int32_t>::max();
                return std::tuple{!aged, aged ? prompt.request->SubmittedAt() : cutoff,
                                  aged ? 0 : prompt.remaining_tokens};
            });
            aging_.pending_overdue_promotion = selected->request->SubmittedAt() <= cutoff &&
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
        removed_[selected->index] = 1;
        pending_.erase(selected);
        return candidate;
    }
    void OnAdmitted() {
        admitted_any_ = true;
        carry_cache_.reset();
        aging_.bypass_unfit = nullptr;
        if (aging_.pending_overdue_promotion) {
            aging_.promoted_overdue = true;
            aging_.pending_overdue_promotion = false;
        }
    }
    // Returns true when carry should hand the remaining budget to ranked Fill
    // immediately because the oldest waiting prompt reached bypass protection
    // and fits the remaining budget.
    bool OnCarriedAdmitted(PrefillSchedulingContext& context, const Request& request, bool has_more_carried) {
        admitted_any_ = true;
        carry_cache_.reset();
        const auto& config = context.Config();
        if (config.short_prefill_aging == ShortPrefillAging::kWaitTime && !aging_.promoted_overdue &&
            request.SubmittedAt() <= aging_.WaitTimeCutoff(context)) {
            aging_.promoted_overdue = true;
        }
        if (has_more_carried && config.short_prefill_aging == ShortPrefillAging::kBypass && config.role == Role::kP) {
            const auto budget = context.Budget();
            if (!budget.stopped && budget.request_slots > 0 && budget.tokens > 0) {
                for (Request* older : context.Candidates()) {
                    if (older == &request) break;
                    if (const auto* waiting = older->GetIf<fsm::Submitted>()) {
                        if (waiting->admission.short_prefill_age >= kMaxPrefillBypasses &&
                            older != aging_.bypass_unfit && context.Eligible(*older)) {
                            const bool fits_pages =
                                config.max_kv_page_num == 0 ||
                                CeilDiv(older->PrefillSize(), config.prefix_granularity) <= budget.kv_pages;
                            if (fits_pages && context.EstimateRemainingWithin(*older, budget.tokens).has_value()) {
                                return true;
                            }
                            aging_.bypass_unfit = older;
                        }
                        break;
                    }
                }
            }
        }
        return false;
    }
    void OnPriorityCarrySkipped(const Request& request) { aging_.skipped_priority_carry = &request; }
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
        if (holder_is_new && !admitted_any_ &&
            (last_selected_remaining_ == std::numeric_limits<std::int32_t>::max() ||
             last_selected_remaining_ <= budget.tokens)) {
            return {};
        }
        const std::int32_t max_yield = std::min(config.prefill_chunk_yield_tokens, context.MaxYieldTokens(holder));
        if (max_yield <= 0) return {};
        if (!holder_is_new) {
            // A resident's admission publishes completed pages and checkpoints
            // that Fill must observe afterwards, so do not populate pending_
            // ahead of it.
            const std::int64_t effective_page_budget =
                config.max_kv_page_num > 0 ? page_budget : std::numeric_limits<std::int64_t>::max();
            const CarryCacheState carry_state = context.CarryState();
            if (empty_carry_ && empty_carry_->state == carry_state && max_yield <= empty_carry_->max_yield &&
                effective_page_budget <= empty_carry_->page_budget &&
                AllEligibleSubmittedScanned(context, empty_carry_->scanned_submitted)) {
                return {};
            }
            std::vector<const Request*> scanned_submitted;
            std::vector<CarryEntry> entries;
            const auto candidates = context.Candidates();
            for (std::size_t index = 0; index < candidates.size(); ++index) {
                Request* request = candidates[index];
                if (!request->Is<fsm::Submitted>() || !context.Eligible(*request)) continue;
                scanned_submitted.push_back(request);
                const std::int32_t pages = CeilDiv(request->PrefillSize(), config.prefix_granularity);
                if (config.max_kv_page_num > 0 && pages > page_budget) continue;
                const auto remaining = context.EstimateRemainingWithin(*request, max_yield);
                if (!remaining) continue;
                entries.push_back({request, index, *remaining, pages});
            }
            if (entries.empty()) {
                empty_carry_ = EmptyCarryMemo{
                    .state = carry_state,
                    .max_yield = max_yield,
                    .page_budget = effective_page_budget,
                    .scanned_submitted = std::move(scanned_submitted),
                };
                return {};
            }
            empty_carry_.reset();
            CarryPlan plan = BuildCarryPlan(context, budget, std::move(entries));
            return SelectCarry(context, plan, budget, max_yield, slots, page_budget, /*holder_is_new=*/false, &holder);
        }
        Load(context);
        if (!carry_cache_ || !SameCarryBudget(carry_cache_->budget, budget)) {
            const std::int32_t max_entry_remaining = std::min(config.prefill_chunk_yield_tokens, budget.tokens);
            std::vector<CarryEntry> entries;
            entries.reserve(pending_.size());
            for (const Candidate& prompt : pending_) {
                if (prompt.remaining_tokens > max_entry_remaining || !prompt.request->Is<fsm::Submitted>() ||
                    !context.Eligible(*prompt.request)) {
                    continue;
                }
                std::int32_t remaining = prompt.remaining_tokens;
                if (admitted_any_) {
                    const auto refreshed = context.EstimateRemainingWithin(*prompt.request, max_entry_remaining);
                    if (!refreshed) continue;
                    remaining = *refreshed;
                }
                entries.push_back({prompt.request, prompt.index, remaining,
                                   CeilDiv(prompt.request->PrefillSize(), config.prefix_granularity)});
            }
            carry_cache_ = BuildCarryPlan(context, budget, std::move(entries));
        }
        return SelectCarry(context, *carry_cache_, budget, max_yield, slots, page_budget, /*holder_is_new=*/true,
                           nullptr);
    }
    void Fill(PrefillSchedulingContext& context, std::size_t) {
        Load(context);  // A resident's admission has now published its progress.
        while (!context.Budget().stopped && context.Budget().request_slots > 0) {
            // The carry may have admitted a ranked prompt or skipped a failed
            // aging-priority carry. Remove those before ranking reads waiting
            // state or retries the blocked priority prompt.
            const auto budget = context.Budget();
            std::erase_if(pending_, [this, &context, budget](const auto& prompt) {
                return prompt.request == aging_.skipped_priority_carry ||
                       !prompt.request->template Is<fsm::Submitted>() || !context.Eligible(*prompt.request) ||
                       prompt.remaining_tokens > budget.tokens;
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
    struct CarryEntry {
        Request* request;
        std::size_t index;
        std::int32_t remaining_tokens;
        std::int32_t pages;
        bool whole_tokens_probed{false};
        std::optional<std::int32_t> whole_tokens;
    };
    struct CarryPlan {
        PrefillBudget budget;
        std::vector<CarryEntry> ranked;
        std::vector<std::size_t> priority_order;
    };
    struct RoundAgingState {
        bool promoted_overdue{false};
        bool pending_overdue_promotion{false};
        const Request* skipped_priority_carry{nullptr};
        const Request* bypass_unfit{nullptr};
        std::optional<std::chrono::steady_clock::time_point> wait_time_cutoff;

        std::chrono::steady_clock::time_point WaitTimeCutoff(const PrefillSchedulingContext& context) {
            if (!wait_time_cutoff) {
                wait_time_cutoff = std::chrono::steady_clock::now() -
                                   std::chrono::seconds{context.Config().short_prefill_wait_seconds};
            }
            return *wait_time_cutoff;
        }
    };
    static bool SameCarryBudget(const PrefillBudget& a, const PrefillBudget& b) {
        return a.tokens == b.tokens && a.kv_pages == b.kv_pages && a.request_slots == b.request_slots &&
               a.batch_slots == b.batch_slots && a.stopped == b.stopped;
    }
    static bool AllEligibleSubmittedScanned(const PrefillSchedulingContext& context,
                                            std::span<const Request* const> scanned) {
        std::size_t pos = 0;
        for (const Request* request : context.Candidates()) {
            if (!request->Is<fsm::Submitted>() || !context.Eligible(*request)) continue;
            while (pos < scanned.size() && scanned[pos] != request) ++pos;
            if (pos == scanned.size()) return false;
            ++pos;
        }
        return true;
    }
    CarryPlan BuildCarryPlan(PrefillSchedulingContext& context, const PrefillBudget& budget,
                             std::vector<CarryEntry> entries) {
        CarryPlan plan{.budget = budget, .ranked = std::move(entries), .priority_order = {}};
        const auto aging = context.Config().short_prefill_aging;
        if (aging == ShortPrefillAging::kWaitRounds) {
            std::ranges::stable_sort(plan.ranked, {}, [](const CarryEntry& entry) {
                const auto age = entry.request->GetIf<fsm::Submitted>()->admission.short_prefill_age;
                const bool aged = age >= kPrefillAgeRounds;
                return std::pair{entry.remaining_tokens, aged ? -age : std::int64_t{0}};
            });
        } else {
            std::ranges::stable_sort(plan.ranked, {}, &CarryEntry::remaining_tokens);
        }
        if (aging == ShortPrefillAging::kWaitTime && !aging_.promoted_overdue) {
            const auto cutoff = aging_.WaitTimeCutoff(context);
            for (std::size_t i = 0; i < plan.ranked.size(); ++i) {
                if (plan.ranked[i].request->SubmittedAt() <= cutoff) {
                    plan.priority_order.push_back(i);
                }
            }
            std::ranges::stable_sort(plan.priority_order, {}, [&plan](std::size_t i) {
                return std::pair{plan.ranked[i].request->SubmittedAt(), plan.ranked[i].index};
            });
        } else if (aging == ShortPrefillAging::kBypass) {
            for (std::size_t i = 0; i < plan.ranked.size(); ++i) {
                if (plan.ranked[i].request->GetIf<fsm::Submitted>()->admission.short_prefill_age >=
                    kMaxPrefillBypasses) {
                    plan.priority_order.push_back(i);
                }
            }
            std::ranges::sort(plan.priority_order, {}, [&plan](std::size_t i) { return plan.ranked[i].index; });
        }
        return plan;
    }
    std::vector<WholePrompt> SelectCarry(PrefillSchedulingContext& context, CarryPlan& plan,
                                         const PrefillBudget& budget, std::int32_t max_yield, std::int64_t slots,
                                         std::int64_t page_budget, bool holder_is_new, Request* resident_holder) const {
        if (plan.ranked.empty() || max_yield <= 0) return {};
        const auto& config = context.Config();
        std::vector<WholePrompt> carried;
        std::int64_t tokens = 0;
        std::int64_t pages = 0;
        const auto try_carry = [&](CarryEntry& entry, bool aging_priority) {
            if (holder_is_new && removed_[entry.index] != 0) return false;
            const auto count = static_cast<std::int64_t>(carried.size()) + 1;
            if (count + 1 > budget.batch_slots || count > slots) return false;
            if (tokens + entry.remaining_tokens > max_yield) return false;
            if (!entry.request->Is<fsm::Submitted>() || !context.Eligible(*entry.request)) return false;
            if (config.max_kv_page_num > 0 && pages + entry.pages > page_budget) return false;
            if (!entry.whole_tokens_probed) {
                entry.whole_tokens = context.WholePromptTokens(*entry.request, resident_holder);
                entry.whole_tokens_probed = true;
            }
            if (!entry.whole_tokens || tokens + *entry.whole_tokens > max_yield) return false;
            tokens += *entry.whole_tokens;
            pages += entry.pages;
            carried.push_back({entry.index, entry.request, *entry.whole_tokens, entry.pages, aging_priority});
            return true;
        };
        const auto aging = config.short_prefill_aging;
        Request* priority_carried = nullptr;
        const bool check_priority =
            (aging == ShortPrefillAging::kWaitTime && !aging_.promoted_overdue && !aging_.pending_overdue_promotion) ||
            aging == ShortPrefillAging::kBypass;
        if (check_priority) {
            for (const std::size_t idx : plan.priority_order) {
                if (try_carry(plan.ranked[idx], /*aging_priority=*/true)) {
                    priority_carried = plan.ranked[idx].request;
                    break;
                }
            }
        }
        for (CarryEntry& entry : plan.ranked) {
            if ((holder_is_new && removed_[entry.index] != 0) || entry.request == priority_carried) continue;
            const auto count = static_cast<std::int64_t>(carried.size()) + 1;
            if (count + 1 > budget.batch_slots || count > slots) break;
            if (tokens + entry.remaining_tokens > max_yield) break;
            try_carry(entry, /*aging_priority=*/false);
        }
        return carried;
    }
    void Load(PrefillSchedulingContext& context) {
        if (loaded_) return;
        loaded_ = true;
        const auto candidates = context.Candidates();
        removed_.assign(candidates.size(), 0);
        pending_.clear();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (request->Is<fsm::Submitted>() && context.Eligible(*request)) {
                pending_.push_back({request, index, context.EstimateRemaining(*request)});
            }
        }
    }
    std::optional<EmptyCarryMemo>& empty_carry_;
    bool loaded_{false};
    bool admitted_any_{false};
    std::int32_t last_selected_remaining_{0};
    RoundAgingState aging_;
    std::vector<Candidate> pending_;
    std::vector<std::uint8_t> removed_;
    std::optional<CarryPlan> carry_cache_;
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
void scheduleSerial(PrefillSchedulingContext& context, Selection& new_prompts) {
    FifoSelection residents{context};
    if (scheduleTier(context, residents, new_prompts, true)) {
        scheduleTier(context, new_prompts, new_prompts, false);
    }
}

class FifoPrefillPolicy final : public PrefillPolicy {
public:
    void Schedule(PrefillSchedulingContext& context) override {
        FifoSelection new_prompts{context};
        scheduleSerial(context, new_prompts);
    }
    void FirstAdmissionSucceeded(std::span<Request* const>, const Request&) override {}
};

class ShortPrefillFirstPolicy final : public PrefillPolicy {
public:
    explicit ShortPrefillFirstPolicy(ShortPrefillAging aging) : aging_{aging} {}
    void Schedule(PrefillSchedulingContext& context) override {
        ShortPrefillSelection new_prompts{empty_carry_};
        scheduleSerial(context, new_prompts);
    }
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
    std::optional<EmptyCarryMemo> empty_carry_;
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
