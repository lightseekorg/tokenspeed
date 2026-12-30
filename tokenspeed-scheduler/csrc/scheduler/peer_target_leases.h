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

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/tier/peer.h"

namespace tokenspeed {

// Owns versioned peer target leases: active attempt mapping, Host block holds,
// and frozen-target state until retirement (docs/design/scheduler.md).
class PeerTargetLeases {
public:
    enum class AttemptDisposition {
        kRetire,
        kFreeze,
    };

    enum class FinishResult {
        kIgnored,
        kRetired,
        kFrozen,
    };

    struct FrozenStats {
        std::size_t frozen_targets{0};
        std::size_t frozen_blocks{0};
        std::uint64_t frozen_landings{0};
    };

    PeerTargetLeases() = default;
    PeerTargetLeases(const PeerTargetLeases&) = delete;
    PeerTargetLeases& operator=(const PeerTargetLeases&) = delete;
    PeerTargetLeases(PeerTargetLeases&&) = delete;
    PeerTargetLeases& operator=(PeerTargetLeases&&) = delete;

    void TrackAttempt(std::string request_id, PeerLeaseId lease, std::vector<CacheBlockRef> blocks);

    // Completes a matching in-flight attempt; returns kIgnored if none matches,
    // or kRetired without freezing when Retire already cleared its blocks.
    FinishResult FinishAttempt(const std::string& request_id, const PeerLeaseId& lease, AttemptDisposition disposition);

    // Releases held Host blocks; retains an in-flight attempt until FinishAttempt.
    bool Retire(const PeerLeaseId& lease);

    bool HasFrozenTargets() const noexcept { return frozen_targets_ > 0; }
    FrozenStats GetFrozenStats() const noexcept;

private:
    enum class LeaseState {
        kInFlight,
        kFrozen,
    };

    struct LeaseEntry {
        // Non-empty while frozen; may be cleared early while in flight by Retire.
        std::vector<CacheBlockRef> blocks;
        LeaseState state{LeaseState::kInFlight};
    };

    std::unordered_map<PeerLeaseId, LeaseEntry, PeerLeaseIdHash> leases_;
    std::unordered_map<std::string, PeerLeaseId> attempt_by_request_;
    std::size_t frozen_targets_{0};
    std::uint64_t frozen_landings_{0};
};

}  // namespace tokenspeed
