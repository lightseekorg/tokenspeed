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

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_store.h"

namespace tokenspeed {
struct HostCopyVictim {
    std::uint64_t epoch{0};
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members;
    std::uint8_t slru_tier{0};
    // Deepest logical block first (-logical_block_index) under Host SLRU; 0 under LRU.
    std::int32_t position_rank{0};
};

struct HostKvDuplicateCandidate {
    std::uint32_t group_id{0};
    CacheBlockLocation location;
    std::int32_t boundary_tokens{0};
    // Held Device copies precede unheld ones in the legacy placement order.
    bool device_in_use{false};
};

// Device-backed Host KV, excluding pages a sliding window needs in the Host
// suffix. Shared by segment and block placement; stop when visit returns false.
void VisitHostKvDuplicateCandidates(const CacheStore& store,
                                    const std::function<bool(const HostKvDuplicateCandidate&)>& visit);

// Demand-bounded streaming cursor for Disk-enabled Host block placement:
// yields dead entries, usable Device State copies, Device-backed Host KV
// duplicates, then Disk-clean Host copies in identical order to
// HostCopiesBeforeDirty without materializing the full Host pool.
class HostCopyCursor {
public:
    // `auto_record_taken`: when true, yielding a victim immediately records it
    // as taken for SLRU prefix-closure parent exposure; when false, the caller
    // must call `NotifyTaken` only for victims it actually accepts (preventing
    // skipped multi-block members from prematurely exposing their parent).
    HostCopyCursor(const CacheStore& store, bool disk_clean_only, bool auto_record_taken);
    ~HostCopyCursor();
    HostCopyCursor(const HostCopyCursor&) = delete;
    HostCopyCursor& operator=(const HostCopyCursor&) = delete;
    HostCopyCursor(HostCopyCursor&&) noexcept;
    HostCopyCursor& operator=(HostCopyCursor&&) noexcept;

    std::optional<HostCopyVictim> Next();
    // Marks a Host entry already taken by the caller (e.g., seeded victims) so
    // SLRU prefix-closure tracking exposes newly childless Disk-clean parents.
    void NotifyTaken(std::uint32_t group_id, CacheBlockLocation location);
    // Registers a newly unpinned Host entry so a live cursor can offer it as a
    // Disk-clean victim without rebuilding or re-seeding the planner.
    void NotifyUnpinned(std::uint32_t group_id, CacheBlockLocation location);
    // Enables live pin checks on queued/streamed victims so a live planner can
    // skip Host blocks pinned after cursor creation without rebuilding.
    void EnableLivePinChecks() noexcept;
    std::size_t ScannedDiskCleanCandidates() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Disk-enabled block placement: dead entries, usable Device copies, then
// Disk-clean copies, before the ordinary dirty candidate traversal.
std::vector<HostCopyVictim> HostCopiesBeforeDirty(const CacheStore& store);

// Every removed key, including an implicit State cascade, already has a
// published Disk copy. No new write or capacity promise makes a copy clean.
std::vector<HostCopyVictim> DiskCleanHostCopies(const CacheStore& store);
}  // namespace tokenspeed
