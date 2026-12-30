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
    _assert(!blocks.empty(), "PeerTargetLeases: target lease must hold at least one block");
    _assert(std::ranges::all_of(blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }),
            "PeerTargetLeases: target lease blocks must be non-null");
    _assert(!attempt_by_request_.contains(request_id), "PeerTargetLeases: request already has an active peer attempt");
    _assert(!in_flight_.contains(lease) && !frozen_.contains(lease), "PeerTargetLeases: lease is already tracked");

    in_flight_.emplace(lease, std::move(blocks));
    attempt_by_request_.emplace(std::move(request_id), std::move(lease));
}

PeerTargetLeases::FinishResult PeerTargetLeases::FinishAttempt(const std::string& request_id, const PeerLeaseId& lease,
                                                               AttemptDisposition disposition) {
    const auto attempt = attempt_by_request_.find(request_id);
    if (attempt == attempt_by_request_.end() || attempt->second != lease) {
        return FinishResult::kIgnored;
    }
    const auto in_flight_it = in_flight_.find(lease);
    _assert(in_flight_it != in_flight_.end(), "PeerTargetLeases: active attempt references missing in-flight lease");

    std::vector<CacheBlockRef> blocks = std::move(in_flight_it->second);
    in_flight_.erase(in_flight_it);
    attempt_by_request_.erase(attempt);
    if (disposition == AttemptDisposition::kFreeze && !blocks.empty()) {
        frozen_.emplace(lease, std::move(blocks));
        ++frozen_landings_;
        return FinishResult::kFrozen;
    }
    return FinishResult::kRetired;
}

bool PeerTargetLeases::Retire(const PeerLeaseId& lease) {
    if (const auto frozen_it = frozen_.find(lease); frozen_it != frozen_.end()) {
        frozen_.erase(frozen_it);
        return true;
    }
    const auto in_flight_it = in_flight_.find(lease);
    if (in_flight_it == in_flight_.end() || in_flight_it->second.empty()) {
        return false;
    }
    // Keep the in-flight attempt mapping until FinishAttempt completes the landing.
    in_flight_it->second.clear();
    return true;
}

PeerTargetLeases::FrozenStats PeerTargetLeases::GetFrozenStats() const noexcept {
    std::size_t frozen_blocks = 0;
    for (const auto& [lease, blocks] : frozen_) {
        frozen_blocks += blocks.size();
    }
    return FrozenStats{
        .frozen_targets = frozen_.size(),
        .frozen_blocks = frozen_blocks,
        .frozen_landings = frozen_landings_,
    };
}

}  // namespace tokenspeed
