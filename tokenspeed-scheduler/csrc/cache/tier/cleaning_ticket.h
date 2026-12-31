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
#include <optional>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"

namespace tokenspeed {

// Owns the Host sources, Disk destinations, and Disk prerequisite pins of one
// planned Host-to-Disk cleaning write until DiskTransferManager adopts or drops it.
struct CleaningTicket {
    struct Branch {
        std::size_t first_row{0};
        std::size_t past_end_row{0};
        // Pre-existing Disk deps and earlier-branch shared prefix rows that must
        // be indexed on Disk before publishing this branch's rows.
        std::vector<CacheKey> required_published_deps;
        // Device route deps: history keys must stay cleanable on Device; State
        // keys may stay cleanable on Device or be published on Disk.
        std::vector<CacheKey> required_device_deps;
        // Tail hint that must remain live in BoundaryTree::Tails() through ACK.
        std::optional<ContentHash> required_tail_hash;
        // Pin handles keeping pre-existing Disk prerequisites live through ACK.
        std::vector<CacheBlockRef> disk_dependencies;
    };

    std::vector<CacheKey> keys;
    std::vector<PrefixCacheIndex::CleaningSource> cleaning_sources;
    std::vector<CacheBlockRef> disk_blocks;
    std::vector<Branch> branches;
    std::vector<PrefixCacheIndex::CachedBlockMetadata> metadata;
};

}  // namespace tokenspeed
