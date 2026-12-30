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
#include <unordered_set>

#include "cache/coordinator/cleaning_branch.h"
#include "cache/coordinator/disk_cache.h"
#include "cache/core/cache_types.h"
#include "cache/tier/cleaning_ticket.h"
#include "cache/tier/disk.h"

namespace tokenspeed {

class CacheCoordinator;

// Incremental per-branch transaction builder for one cleaning write operation.
class CleaningTicketBuilder final : public CleaningBranchSink {
public:
    static constexpr std::size_t kMaxPlacementAttempts = 4;
    static constexpr std::size_t kMaxReserveDeclines = 32;

    struct Result {
        std::optional<CleaningTicket> ticket;
        std::uint64_t dropped_cleanings{0};
    };

    CleaningTicketBuilder(CacheCoordinator& coordinator, const DiskConfig& config, std::size_t credits,
                          const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes,
                          const std::unordered_set<std::int32_t>& counted_disk_clean_parents);
    CleaningTicketBuilder(const CleaningTicketBuilder&) = delete;
    CleaningTicketBuilder& operator=(const CleaningTicketBuilder&) = delete;
    CleaningTicketBuilder(CleaningTicketBuilder&&) = delete;
    CleaningTicketBuilder& operator=(CleaningTicketBuilder&&) = delete;

    CleaningFeedStatus FeedBranch(const PlannedCleaningBranch& branch) override;
    bool IsChosen(const CacheKey& key) const override { return chosen_.contains(key); }
    const std::unordered_set<CacheKey, CacheKeyHash>& InFlightWrites() const override { return in_flight_writes_; }

    // Finalizes the transaction, returning the built ticket (when non-empty)
    // and the credit-capped count of skipped dirty keys.
    Result Finish();

private:
    enum class PlaceOutcome : std::uint8_t { kPlacedFull, kPlacedPartial, kNoNewRows, kDeclinedByReserve, kFailed };

    PlaceOutcome tryPlaceBranch(const PlannedCleaningBranch& branch);

    CacheCoordinator& coordinator_;
    const DiskConfig& config_;
    std::size_t credits_{0};
    const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes_;
    const std::unordered_set<std::int32_t>& counted_disk_clean_parents_;
    DiskCache::VictimAvoidPredicate avoid_clean_parent_;
    CleaningTicket ticket_;
    std::unordered_set<CacheKey, CacheKeyHash> chosen_;
    std::unordered_set<CacheKey, CacheKeyHash> pinned_disk_deps_;
    std::unordered_set<CacheKey, CacheKeyHash> skipped_keys_;
    std::size_t failed_attempts_{0};
    std::size_t reserve_declines_{0};
    bool finished_{false};
};

}  // namespace tokenspeed
