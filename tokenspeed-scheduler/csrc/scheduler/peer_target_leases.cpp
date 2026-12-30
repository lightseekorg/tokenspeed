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

    const auto [lease_it, lease_inserted] =
        leases_.emplace(lease, LeaseEntry{.blocks = std::move(blocks), .active_request_id = request_id});
    _assert(lease_inserted, "PeerTargetLeases: lease insertion unexpectedly collided");
    try {
        const bool attempt_inserted = attempt_by_request_.emplace(std::move(request_id), std::move(lease)).second;
        _assert(attempt_inserted, "PeerTargetLeases: request insertion unexpectedly collided");
    } catch (...) {
        leases_.erase(lease_it);
        throw;
    }
}

PeerTargetLeases::FinishResult PeerTargetLeases::FinishAttempt(const std::string& request_id, const PeerLeaseId& lease,
                                                               AttemptDisposition disposition) {
    _assert(disposition == AttemptDisposition::kRetire || disposition == AttemptDisposition::kFreeze,
            "PeerTargetLeases: unknown attempt disposition");
    const auto attempt = attempt_by_request_.find(request_id);
    if (attempt == attempt_by_request_.end() || attempt->second != lease) {
        return FinishResult::kIgnored;
    }
    const auto lease_it = leases_.find(lease);
    _assert(lease_it != leases_.end(), "PeerTargetLeases: active attempt references missing lease");
    LeaseEntry& entry = lease_it->second;
    _assert(entry.active_request_id.has_value() && *entry.active_request_id == request_id,
            "PeerTargetLeases: lease active request does not match attempt index");
    _assert(!entry.blocks.empty(), "PeerTargetLeases: lease must hold blocks");

    attempt_by_request_.erase(attempt);
    entry.active_request_id.reset();

    if (disposition == AttemptDisposition::kRetire) {
        leases_.erase(lease_it);
        return FinishResult::kRetired;
    }
    ++frozen_targets_;
    frozen_blocks_ += entry.blocks.size();
    ++frozen_landings_;
    return FinishResult::kFrozen;
}

bool PeerTargetLeases::Retire(const PeerLeaseId& lease) {
    const auto lease_it = leases_.find(lease);
    if (lease_it == leases_.end()) {
        return false;
    }
    const LeaseEntry& entry = lease_it->second;
    if (entry.IsFrozen()) {
        _assert(frozen_targets_ > 0, "PeerTargetLeases: frozen target counter underflow");
        _assert(frozen_blocks_ >= entry.blocks.size(), "PeerTargetLeases: frozen block counter underflow");
        --frozen_targets_;
        frozen_blocks_ -= entry.blocks.size();
    } else {
        const auto attempt = attempt_by_request_.find(*entry.active_request_id);
        _assert(attempt != attempt_by_request_.end() && attempt->second == lease,
                "PeerTargetLeases: active attempt index out of sync with lease table");
        attempt_by_request_.erase(attempt);
    }
    leases_.erase(lease_it);
    return true;
}

bool PeerTargetLeases::IsFrozen(const PeerLeaseId& lease) const noexcept {
    const auto lease_it = leases_.find(lease);
    return lease_it != leases_.end() && lease_it->second.IsFrozen();
}

}  // namespace tokenspeed
