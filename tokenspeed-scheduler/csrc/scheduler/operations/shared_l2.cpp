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
#include <stdexcept>
#include <utility>
#include <vector>

#include "utils.h"

namespace tokenspeed {

Scheduler::SharedL2WriteSources Scheduler::prepareSharedL2Writes(const Request& request,
                                                                 const fsm::CacheProgress& progress,
                                                                 const RequestProgress& completed) const {
    if (!shared_l2_proxy_) return {};

    // Skip prefix pages confirmed by the pool lookup or already queued by earlier chunks.
    const std::int32_t first_store_page = progress.shared_l2_covered_prefix_pages;
    SharedL2WriteSources sources{.first_store_page = first_store_page};
    if (completed.completed_pages && tier_transfers_.HasSharedL2WriteCapacity(*config_.shared_l2_config)) {
        // Pin the finished request's own blocks before cache deduplication.
        sources.pinned_sources =
            coordinator_.PinCompletedBlocksForStore(request.BlockTablesRef(), completed, first_store_page);
    } else {
        // Publication still queues keys from this page even without an early write.
        _assert(first_store_page >= 0 && static_cast<std::size_t>(first_store_page) <= progress.prefix_hashes.size(),
                "shared L2 covered prefix pages out of range for published prefix hashes");
    }
    return sources;
}

void Scheduler::handleEvent(const cache::SharedL2WriteDone& event) {
    tier_transfers_.CompleteSharedL2Write(event);
}

std::vector<SharedL2WriteOperation> Scheduler::TakeEarlySharedL2Writes() {
    return std::exchange(early_shared_l2_writes_, {});
}

std::vector<SharedL2Lookup> Scheduler::StartSharedL2Lookups() {
    return collectSharedL2Lookups(/*provisional=*/false);
}

std::vector<SharedL2Lookup> Scheduler::StartProvisionalSharedL2Lookups() {
    return collectSharedL2Lookups(/*provisional=*/true);
}

std::vector<SharedL2Lookup> Scheduler::collectSharedL2Lookups(bool provisional) {
    std::vector<SharedL2Lookup> lookups;
    if (!shared_l2_proxy_) {
        return lookups;
    }
    for (const auto& request : requests_) {
        auto* admission = request->AdmissionResourcesPtr();
        if (admission == nullptr) {
            continue;
        }
        const auto state = admission->shared_l2_lookup_state;
        // Admission can refresh a provisional lookup without waiting for its reply.
        using State = fsm::SharedL2LookupState;
        const bool refresh = !provisional && (state == State::kProvisional || state == State::kAskedProvisional);
        if (state != State::kNotAsked && !refresh) {
            continue;
        }
        const std::int32_t max_tokens = cacheablePrefixTokens(*request);
        const std::span<const std::string> hashes =
            request->PromptPrefixHashes(max_tokens / config_.prefix_granularity);
        const PromptPrefix prompt{
            .prefix_hashes = hashes, .tokens = request->TokenSlice(0, max_tokens), .max_tokens = max_tokens};
        // The Device alone: a proxy entry another prompt's lookup holds may
        // be gone by this prompt's admission.
        const std::int32_t device_hit = max_tokens == 0 || config_.disable_prefix_cache
                                            ? 0
                                            : coordinator_.Prober().ProbePromptPrefix(prompt).device_only_hit_tokens;
        admission->cached_prefix_tokens = device_hit;
        if (max_tokens == 0 || device_hit >= max_tokens) {
            // Drop this prompt's provisional hold. The next plan releases
            // the pool ticket once no other request or load needs it.
            admission->shared_l2_hit_blocks.clear();
            admission->shared_l2_kv_tokens = 0;
            admission->shared_l2_hit_prefix_pages = 0;
            // The probe holds no Device pages. Recheck a positive hit at
            // admission in case the current forward displaced it.
            admission->shared_l2_lookup_state = provisional && max_tokens > 0 ? State::kProvisional : State::kSettled;
            continue;
        }
        admission->shared_l2_lookup_state = provisional ? State::kAskedProvisional : State::kAsked;
        lookups.push_back(SharedL2Lookup{.request_id = request->Id(),
                                         .prefix_hashes = {hashes.begin(), hashes.end()},
                                         .tokens = {prompt.tokens.begin(), prompt.tokens.end()},
                                         .max_tokens = max_tokens});
    }
    return lookups;
}

std::vector<SharedL2ProxyBlock> Scheduler::ApplySharedL2Answers(const std::vector<SharedL2Answer>& answers) {
    if (!shared_l2_proxy_) {
        throw std::invalid_argument("shared L2 lookup answers without a configured pool");
    }
    std::vector<SharedL2ProxyBlock> proxy_blocks;
    for (const SharedL2Answer& answer : answers) {
        // A lookup waits in its request's pre-admission state.
        Request* request = findRequest(answer.request_id);
        auto* admission = request != nullptr ? request->AdmissionResourcesPtr() : nullptr;
        if (admission == nullptr ||
            (admission->shared_l2_lookup_state != fsm::SharedL2LookupState::kAsked &&
             admission->shared_l2_lookup_state != fsm::SharedL2LookupState::kAskedProvisional)) {
            throw std::invalid_argument("a shared L2 answer names no lookup that waits for it");
        }
        const std::int32_t tail_tokens = answer.tail ? answer.tail->tail_tokens : 0;
        // The lookup asked up to the prompt's cacheable prefix
        // (StartSharedL2Lookups): neither the hit nor the pool's KV reach
        // lies past it.
        const std::int32_t max_tokens = cacheablePrefixTokens(*request);
        if (answer.num_tokens < 0 || answer.num_tokens > max_tokens || answer.kv_tokens < 0 ||
            answer.kv_tokens > max_tokens || tail_tokens < 0 || tail_tokens >= config_.prefix_granularity ||
            (answer.num_tokens - tail_tokens) % config_.prefix_granularity != 0) {
            throw std::invalid_argument("a shared L2 answer lies outside the prompt it answers");
        }
        const std::int32_t full_pages = (answer.num_tokens - tail_tokens) / config_.prefix_granularity;
        ContentHash tail_prior;
        if (answer.tail && full_pages > 0) {
            tail_prior = ContentHash{request->PromptPrefixHashes()[static_cast<std::size_t>(full_pages - 1)]};
        }
        std::vector<SharedL2ProxyBlock> created =
            shared_l2_proxy_->MirrorAnswer(answer, tail_prior, admission->shared_l2_hit_blocks);
        if (!config_.disable_prefix_cache) {
            admission->cached_prefix_tokens = std::max(admission->cached_prefix_tokens, answer.num_tokens);
        }
        admission->shared_l2_kv_tokens = answer.kv_tokens;
        admission->shared_l2_hit_prefix_pages = full_pages;
        admission->shared_l2_lookup_state =
            admission->shared_l2_lookup_state == fsm::SharedL2LookupState::kAskedProvisional
                ? fsm::SharedL2LookupState::kProvisional
                : fsm::SharedL2LookupState::kSettled;
        proxy_blocks.insert(proxy_blocks.end(), created.begin(), created.end());
    }
    return proxy_blocks;
}

}  // namespace tokenspeed
