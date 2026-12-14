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
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/tier/peer.h"

namespace tokenspeed {

// Only Release runs on the peer thread. The cache owner revokes the span
// before touching its references or returning storage to a pool.
class PeerPinRelease {
public:
    explicit PeerPinRelease(std::span<CacheBlockRef> pins) : pins_(pins) {}
    PeerPinRelease(const PeerPinRelease&) = delete;
    PeerPinRelease& operator=(const PeerPinRelease&) = delete;
    PeerPinRelease(PeerPinRelease&&) = delete;
    PeerPinRelease& operator=(PeerPinRelease&&) = delete;
    bool Release() noexcept;
    void Close() noexcept;
    bool Released() const noexcept { return released_.load(std::memory_order_acquire); }

private:
    std::mutex mutex_;
    std::span<CacheBlockRef> pins_;
    std::atomic<bool> released_{false};
};

// The holder's half of peer prefix sharing. Answers are reads: the
// replica's first member gives them as soon as a message arrives, while the
// scheduler is idle between rounds, from the cache as it stands. What the
// messages change -- a lookup's soft pin, a pin's block references, a
// release's demotion -- every member applies at the head of the next round,
// before anything else, in the order the answers were given, so mirrored
// ranks hold the same leases and the answers held in between: nothing leaves
// the cache outside a plan, and no plan runs between an answer and the head
// that applies it.
//
// A soft pin refreshes the looked-up entries, so they leave last, and keeps
// the prompt; a pin holds the exact pages its answer named, or nothing if
// they changed. A pin that expired leaves a tombstone, so a release that
// follows does not count it as held.
class PeerExports {
public:
    explicit PeerExports(const PeerConfig& config);
    PeerExports(const PeerExports&) = delete;
    PeerExports& operator=(const PeerExports&) = delete;
    PeerExports(PeerExports&&) = delete;
    PeerExports& operator=(PeerExports&&) = delete;

    // The answers.
    static PeerAnswer AnswerLookup(const CacheCoordinator& coordinator, const cache::PeerLookup& lookup,
                                   bool include_disk);
    // Whether the lookup's prompt, up to num_tokens, still resolves to
    // exactly `pages`.
    static bool Matches(const CacheCoordinator& coordinator, const cache::PeerLookup& lookup, std::int32_t num_tokens,
                        std::span<const PeerPage> pages);
    // Whether the lookup's lease can be recorded without overflowing max_leases_.
    bool CanAcceptLookup(const PeerLeaseId& lease, std::size_t pending_new_leases) const;
    // Whether the lease still holds an active soft pin eligible to become hard.
    bool CanPin(const PeerLeaseId& lease) const;
    // Whether the lease's pin holds its pages now.
    bool HasLease(const PeerLeaseId& lease) const { return leases_.contains(lease); }
    bool Held(const PeerLeaseId& lease) const;
    std::shared_ptr<PeerPinRelease> ReleaseHandle(const PeerLeaseId& lease);

    // The changes, applied at the head.
    void Lookup(CacheCoordinator& coordinator, const cache::PeerLookup& lookup, std::int64_t now_us);
    void Pin(CacheCoordinator& coordinator, const cache::PeerPin& pin, std::int64_t now_us,
             const cache::PeerLookup* checkpoint);
    // A release that asks for it, after a pin that held, demotes the pinned
    // prefix's leaf chain (CacheCoordinator::DemoteExportedChain): the
    // reader has its own copy now.
    void Release(CacheCoordinator& coordinator, const cache::PeerRelease& release, std::int64_t now_us);
    // Lets every lease past its deadline go: a soft pin is forgotten, a hard
    // pin's blocks go back and its tombstone stays for one more hard-pin
    // lifetime.
    void Expire(std::int64_t now_us, bool retain_hard);

    std::size_t NumLeases() const;
    std::size_t NumPinnedBlocks() const;
    struct PinSample {
        std::int64_t held_us;
        std::int64_t remaining_us;
        bool expired;
    };
    // Only the reporting owner drains these once per scheduler round.
    std::vector<PinSample> TakePinSamples() {
        observe_pins_ = true;
        return std::exchange(pin_samples_, {});
    }

private:
    enum class Phase { kSoft, kHard, kExpired };
    bool observe_pins_{false};
    std::vector<PinSample> pin_samples_;
    struct Pins {
        std::vector<CacheBlockRef> blocks;
        std::shared_ptr<PeerPinRelease> handle;
        Pins() = default;
        Pins(const Pins&) = delete;
        Pins& operator=(const Pins&) = delete;
        Pins(Pins&&) noexcept = default;
        Pins& operator=(Pins&&) = delete;
        ~Pins() { Close(); }
        void Close() {
            if (handle) handle->Close();
        }
    };
    struct Lease {
        Phase phase{Phase::kSoft};
        std::int64_t pinned_us{0};
        std::int64_t deadline_us{0};
        // The prompt up to the looked-up boundary; a pin probes it again up
        // to the boundary its answer named.
        std::vector<std::string> prefix_hashes;
        std::vector<std::int32_t> tokens;
        std::int32_t num_tokens{0};
        // A hard pin's blocks, their entries' keys and the access epoch the
        // pin dated them with.
        Pins pins;
        std::vector<CacheKey> keys;
        std::uint64_t access_epoch{0};
    };

    std::int32_t max_leases_;
    std::int64_t soft_pin_us_;
    std::int64_t hard_pin_us_;
    std::unordered_map<PeerLeaseId, Lease, PeerLeaseIdHash> leases_;
};

}  // namespace tokenspeed
