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

#include <unordered_set>

#include "cache/coordinator/cleaning_branch.h"
#include "cache/core/cache_types.h"

namespace tokenspeed {

class CacheStore;
class GdsRankWorker;
struct CheckpointAging;

// Single source of truth for Host/Device cleanability and dirty Host keys.
bool IsHostEntryCleanable(const CacheStore& store, const CacheKey& key);
bool IsDeviceEntryCleanable(const CacheStore& store, const CacheKey& key);
bool IsDirtyHostKey(const CacheStore& store, const CacheKey& key,
                    const std::unordered_set<CacheKey, CacheKeyHash>& excluded_keys);

// Visits dirty Host cleaning branches in the active policy's order (GDS score
// or LRU segment/checkpoint order), feeding each candidate to `sink`.
CleaningScanResult VisitHostCleaningBranches(const CacheStore& store, GdsRankWorker* gds_ranker,
                                             const CleaningCandidateQuery& query, const CheckpointAging& host_aging,
                                             const std::unordered_set<CacheKey, CacheKeyHash>& excluded_keys,
                                             CleaningBranchSink& sink);

}  // namespace tokenspeed
