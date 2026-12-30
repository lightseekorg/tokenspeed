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

#include "scheduler/peer_target_leases.h"

#include <algorithm>
#include <utility>

#include "utils.h"

namespace tokenspeed {

void PeerTargetLeases::TrackAttempt(std::string request_id, PeerLeaseId lease, std::vector<CacheBlockRef> blocks) {
    _assert(!request_id.empty(), "PeerTargetLeases: request_id must not be empty");
    _assert(!blocks.empty(), "PeerTargetLeases: target lease must hold at least one block");
    _assert(std::ranges::all_of(blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }),
            "PeerTargetLeases: target lease blocks must be non-null");
    _assert(!attempt_by_request_.contains(request_id), "PeerTargetLeases: request already has an active peer attempt");
    _assert(!leases_.contains(lease), "PeerTargetLeases: lease is already tracked");

    leases_.emplace(lease, LeaseEntry{.blocks = std::move(blocks), .state = LeaseState::kInFlight});
    attempt_by_request_.emplace(std::move(request_id), std::move(lease));
}

PeerTargetLeases::FinishResult PeerTargetLeases::FinishAttempt(const std::string& request_id, const PeerLeaseId& lease,
                                                               AttemptDisposition disposition) {
    const auto attempt = attempt_by_request_.find(request_id);
    if (attempt == attempt_by_request_.end() || attempt->second != lease) {
        return FinishResult::kIgnored;
    }
    const auto lease_it = leases_.find(lease);
    _assert(lease_it != leases_.end(), "PeerTargetLeases: active attempt references missing lease");
    LeaseEntry& entry = lease_it->second;
    _assert(entry.state == LeaseState::kInFlight, "PeerTargetLeases: active attempt references frozen lease");

    attempt_by_request_.erase(attempt);
    if (disposition == AttemptDisposition::kFreeze && !entry.blocks.empty()) {
        entry.state = LeaseState::kFrozen;
        ++frozen_targets_;
        ++frozen_landings_;
        return FinishResult::kFrozen;
    }
    leases_.erase(lease_it);
    return FinishResult::kRetired;
}

bool PeerTargetLeases::Retire(const PeerLeaseId& lease) {
    const auto lease_it = leases_.find(lease);
    if (lease_it == leases_.end()) {
        return false;
    }
    LeaseEntry& entry = lease_it->second;
    if (entry.state == LeaseState::kFrozen) {
        _assert(!entry.blocks.empty(), "PeerTargetLeases: frozen lease must hold blocks");
        _assert(frozen_targets_ > 0, "PeerTargetLeases: frozen target counter underflow");
        --frozen_targets_;
        leases_.erase(lease_it);
        return true;
    }
    if (entry.blocks.empty()) {
        return false;
    }
    // Keep the in-flight attempt mapping until FinishAttempt completes the landing.
    entry.blocks.clear();
    return true;
}

PeerTargetLeases::FrozenStats PeerTargetLeases::GetFrozenStats() const noexcept {
    std::size_t frozen_blocks = 0;
    for (const auto& item : leases_) {
        if (item.second.state == LeaseState::kFrozen) {
            frozen_blocks += item.second.blocks.size();
        }
    }
    return FrozenStats{
        .frozen_targets = frozen_targets_,
        .frozen_blocks = frozen_blocks,
        .frozen_landings = frozen_landings_,
    };
}

}  // namespace tokenspeed
