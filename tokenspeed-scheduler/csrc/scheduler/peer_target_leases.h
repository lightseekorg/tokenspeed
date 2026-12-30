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
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/tier/peer.h"

namespace tokenspeed {

// Owns versioned peer target leases and their Host destination block holds from
// landing start through completion or retirement (docs/design/cache-concepts.md).
// Every tracked lease holds at least one non-null Host block and is either in
// flight (indexed by its active request id) or frozen awaiting retirement.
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

    // Registers an in-flight landing attempt and pins its destination Host
    // blocks under `lease`. Preconditions: non-empty `request_id`, non-empty
    // non-null `blocks`, and neither `request_id` nor `lease` is tracked.
    void TrackAttempt(std::string request_id, PeerLeaseId lease, std::vector<CacheBlockRef> blocks);

    // Completes the active attempt matching `(request_id, lease)`. Returns
    // kIgnored without mutating state when no active attempt matches both ids;
    // otherwise removes the attempt and either retires `lease` (releasing its
    // blocks) or freezes it in place while keeping its blocks pinned.
    FinishResult FinishAttempt(const std::string& request_id, const PeerLeaseId& lease, AttemptDisposition disposition);

    // Releases `lease`, dropping its Host block holds, clearing frozen status
    // if frozen, and removing any active attempt mapping. Idempotent for
    // unknown or already-retired leases. Returns true if `lease` was present.
    bool Retire(const PeerLeaseId& lease);

    bool HasFrozenTargets() const noexcept { return frozen_targets_ > 0; }
    bool CanStartNewLanding() const noexcept { return !HasFrozenTargets(); }
    std::size_t FrozenTargetCount() const noexcept { return frozen_targets_; }
    std::size_t FrozenBlockCount() const noexcept { return frozen_blocks_; }
    std::uint64_t FrozenLandings() const noexcept { return frozen_landings_; }
    FrozenStats GetFrozenStats() const noexcept {
        return FrozenStats{
            .frozen_targets = frozen_targets_,
            .frozen_blocks = frozen_blocks_,
            .frozen_landings = frozen_landings_,
        };
    }

    std::size_t ActiveAttemptCount() const noexcept { return attempt_by_request_.size(); }
    std::size_t HeldLeaseCount() const noexcept { return leases_.size(); }
    bool ContainsLease(const PeerLeaseId& lease) const noexcept { return leases_.contains(lease); }
    bool IsFrozen(const PeerLeaseId& lease) const noexcept;

private:
    struct LeaseEntry {
        std::vector<CacheBlockRef> blocks;
        // Present while the landing attempt is in flight; empty once frozen
        // awaiting explicit retirement.
        std::optional<std::string> active_request_id;

        bool IsFrozen() const noexcept { return !active_request_id.has_value(); }
    };

    std::unordered_map<PeerLeaseId, LeaseEntry, PeerLeaseIdHash> leases_;
    std::unordered_map<std::string, PeerLeaseId> attempt_by_request_;
    std::size_t frozen_targets_{0};
    std::size_t frozen_blocks_{0};
    std::uint64_t frozen_landings_{0};
};

}  // namespace tokenspeed
