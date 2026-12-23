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
#include <unordered_map>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/tier/peer.h"

namespace tokenspeed {

// Rust owns offers, votes and deadlines. Each member's scheduler holds only
// the exact pages it pinned, until the protocol authorizes their release.
class PeerExports {
public:
    explicit PeerExports(const PeerConfig& config) : max_leases_{config.max_leases} {}

    static PeerAnswer AnswerLookup(const CacheCoordinator& coordinator, const cache::PeerLookup& lookup,
                                   bool include_disk);
    bool Pin(CacheCoordinator& coordinator, const cache::PeerLookup& checkpoint, const PeerAnswer& answer);
    void Release(const PeerLeaseId& lease) { tickets_.erase(lease); }

    std::size_t NumLeases() const { return tickets_.size(); }
    std::size_t NumPinnedBlocks() const;
    bool HasDevicePins() const;

private:
    struct Ticket {
        std::vector<CacheBlockRef> blocks;
        bool holds_device{false};
    };
    std::int32_t max_leases_;
    std::unordered_map<PeerLeaseId, Ticket, PeerLeaseIdHash> tickets_;
};

}  // namespace tokenspeed
