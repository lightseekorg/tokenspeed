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
    std::uint64_t epoch;
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members;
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
    explicit HostCopyCursor(const CacheStore& store, bool disk_clean_only = false);
    ~HostCopyCursor();
    HostCopyCursor(const HostCopyCursor&) = delete;
    HostCopyCursor& operator=(const HostCopyCursor&) = delete;
    HostCopyCursor(HostCopyCursor&&) noexcept;
    HostCopyCursor& operator=(HostCopyCursor&&) noexcept;

    std::optional<HostCopyVictim> Next();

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
