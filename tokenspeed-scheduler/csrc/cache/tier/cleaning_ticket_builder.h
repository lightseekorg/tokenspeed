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
#include <functional>
#include <optional>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/cleaning_branch.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/disk.h"

namespace tokenspeed {

class CacheCoordinator;

// Owns the Host sources, Disk destinations, and Disk prerequisite pins of one
// planned Host-to-Disk cleaning write until DiskTransferManager adopts or
// discards it.
struct CleaningTicket {
    struct Branch {
        std::size_t first_row{0};
        std::size_t past_end_row{0};
        // Prerequisites that must be indexed on Disk before publishing this
        // branch's rows: pre-existing Disk deps and intra-ticket shared prefix
        // rows deduplicated into an earlier branch.
        std::vector<CacheKey> required_published_deps;
        // Device-tier prerequisites along the recovery route: history keys must
        // stay cleanable on Device; State keys may stay cleanable on Device or
        // be published on Disk.
        std::vector<CacheKey> required_device_deps;
        // Tail hint that must stay live in BoundaryTree::Tails() through ACK.
        std::optional<ContentHash> required_tail_hash;
        // Pin handles for pre-existing Disk prerequisites through ACK.
        std::vector<CacheBlockRef> disk_dependencies;
    };

    std::vector<CacheKey> keys;
    std::vector<PrefixCacheIndex::CleaningSource> cleaning_sources;
    std::vector<CacheBlockRef> disk_blocks;
    std::vector<Branch> branches;
    std::vector<PrefixCacheIndex::CachedBlockMetadata> metadata;
};

// Incremental per-branch transaction builder for one cleaning write operation.
// Unifies Disk placement, key deduplication, credit accounting, clean-reserve
// protection, and Disk prerequisite pinning across GDS and LRU candidates.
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

    bool FeedBranch(const PlannedCleaningBranch& branch) override;
    bool HasPlaced() const override { return !ticket_.keys.empty(); }
    bool IsChosen(const CacheKey& key) const override { return chosen_.contains(key); }

    std::size_t PlacedBlocks() const noexcept { return ticket_.keys.size(); }
    std::size_t FailedAttempts() const noexcept { return failed_attempts_; }
    std::size_t ReserveDeclines() const noexcept { return reserve_declines_; }

    // Finalizes the transaction, returning the built ticket (when at least one
    // branch was placed) and the bounded count of skipped dirty keys.
    Result Finish();

private:
    enum class PlaceOutcome : std::uint8_t { kPlacedFull, kPlacedPartial, kNoNewRows, kDeclinedByReserve, kFailed };

    bool mayClean(const CacheKey& key) const;
    bool isDirty(const CacheKey& key) const;
    PlaceOutcome tryPlaceBranch(const PlannedCleaningBranch& branch);

    CacheCoordinator& coordinator_;
    const DiskConfig& config_;
    std::size_t credits_{0};
    const std::unordered_set<CacheKey, CacheKeyHash>& in_flight_writes_;
    const std::unordered_set<std::int32_t>& counted_disk_clean_parents_;
    std::function<bool(std::uint32_t, CacheBlockLocation)> avoid_clean_parent_;
    CleaningTicket ticket_;
    std::unordered_set<CacheKey, CacheKeyHash> chosen_;
    std::unordered_set<CacheKey, CacheKeyHash> pinned_disk_deps_;
    std::unordered_set<CacheKey, CacheKeyHash> skipped_keys_;
    std::size_t failed_attempts_{0};
    std::size_t reserve_declines_{0};
    bool finished_{false};
};

}  // namespace tokenspeed
