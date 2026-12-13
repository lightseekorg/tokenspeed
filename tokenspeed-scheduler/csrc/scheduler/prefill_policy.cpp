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
        const auto candidate = Pop(context.Config().short_prefill_aging);
        if (!candidate) return std::nullopt;
        return PrefillCandidate{candidate->index, candidate->request};
    }

    void Fill(PrefillSchedulingContext& context, std::optional<std::vector<WholePrompt>>&, std::size_t) {
        Load(context);  // A resident's admission has now published its progress.
        while (true) {
            const auto budget = context.Budget();
            if (budget.stopped || budget.request_slots == 0) return;
            const auto candidate = Pop(context.Config().short_prefill_aging);
            if (!candidate) return;
            // A carry can consume a ranked prompt. The remaining budget
            // only shrinks, so a row too large for this fill stays too large.
            if (candidate->remaining_tokens > budget.tokens || !context.Eligible(*candidate->request)) continue;
            ProfileSpan profile_span{"Scheduler::carryWholePrompts"};
            const auto result = context.Admit(
                {{candidate->index, candidate->request}, budget.tokens, 0, PrefillCompletion::kRequireComplete});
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
        std::int32_t work;
        std::int64_t priority;

        auto Rank() const { return std::tie(work, priority, index); }
    };

    // Heap entries index the FIFO. The keys stay valid even if a carry
    // moves a request out of Submitted. The index breaks ties in FIFO order.
    auto LowerPriority() const {
        return [this](std::size_t a, std::size_t b) { return pending_[a].Rank() > pending_[b].Rank(); };
    }

    std::optional<Candidate> Pop(ShortPrefillAging aging) {
        // Only the oldest waiter can gain bypass priority within a batch.
        // Consume it directly when it does and skip its heap entry later.
        if (aging == ShortPrefillAging::kBypass) {
            while (oldest_ < pending_.size()) {
                auto& candidate = pending_[oldest_];
                const auto* waiting = candidate.request ? candidate.request->GetIf<fsm::Submitted>() : nullptr;
                if (waiting) {
                    if (waiting->admission.short_prefill_age < kMaxPrefillBypasses) break;
                    ++oldest_;
                    return candidate;
                }
                ++oldest_;
            }
        }
        while (!heap_.empty()) {
            std::ranges::pop_heap(heap_, LowerPriority());
            const auto index = heap_.back();
            heap_.pop_back();
            if (index < oldest_) continue;
            auto& candidate = pending_[index];
            if (!candidate.request->Is<fsm::Submitted>()) continue;
            const auto result = candidate;
            candidate.request = nullptr;
            return result;
        }
        return std::nullopt;
    }

    void Load(PrefillSchedulingContext& context) {
        if (loaded_) return;
        loaded_ = true;
        const auto candidates = context.Candidates();
        const auto& config = context.Config();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            const auto* waiting = request->GetIf<fsm::Submitted>();
            if (!waiting || !context.Eligible(*request)) continue;
            const auto age = waiting->admission.short_prefill_age;
            const auto remaining = context.EstimateRemaining(*request);
            auto work = remaining;
            std::int64_t priority = 0;
            if (config.short_prefill_aging == ShortPrefillAging::kWaitRounds && age >= kPrefillAgeRounds &&
                remaining != std::numeric_limits<std::int32_t>::max()) {
                work = std::min(remaining, config.max_scheduled_tokens);
                priority = -age;
            } else if (config.short_prefill_aging == ShortPrefillAging::kBypass && age >= kMaxPrefillBypasses) {
                work = 0;
                priority = -1;
            }
            heap_.push_back(pending_.size());
            pending_.push_back({request, index, remaining, work, priority});
        }
        std::ranges::make_heap(heap_, LowerPriority());
    }
    bool loaded_{false};
    std::size_t oldest_{0};
    std::vector<Candidate> pending_;
    std::vector<std::size_t> heap_;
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
