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
#include <utility>
#include <variant>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/tier/peer.h"
#include "cache/tier/storage_lease.h"
#include "core/token_container.h"
#include "utils.h"

namespace tokenspeed::fsm {

// A completed read stays charged until admission takes its Host sources or
// the hold expires. The deadline is independent of the I/O deadline.
struct StorageReadyHold {
    StorageLease lease;
    std::int64_t deadline_us;
};

// The in-flight lease lives in Prefetching. Only a partial Disk reservation
// needs a retry count and the watermark at which probing may resume.
class StoragePreparation {
    struct Unprobed {};
    struct DiskRetry {
        std::size_t below_held_blocks;
        std::int32_t attempts;
    };
    struct Done {};
    std::variant<Unprobed, DiskRetry, Done, StorageReadyHold> state_;

public:
    bool Prepared() const { return std::holds_alternative<Done>(state_) || Ready(); }
    bool Blocked(std::size_t held_blocks) const {
        const auto* retry = std::get_if<DiskRetry>(&state_);
        return retry && held_blocks >= retry->below_held_blocks;
    }
    void RetryDisk(std::size_t held_blocks) {
        constexpr std::int32_t kMaxRetries = 4;
        const auto* retry = std::get_if<DiskRetry>(&state_);
        const std::int32_t attempts = retry ? retry->attempts : 0;
        if (attempts == kMaxRetries) {
            Finish();
            return;
        }
        state_ = DiskRetry{held_blocks, attempts + 1};
    }
    void Finish() { state_ = Done{}; }
    void Hold(StorageReadyHold hold) { state_ = std::move(hold); }
    const StorageReadyHold* Ready() const { return std::get_if<StorageReadyHold>(&state_); }
    // A successful peer landing closes local preparation even if Disk has
    // not probed yet or is waiting to retry. Only the peer may hold the base.
    std::optional<StorageReadyHold> TakeReadyAndFinish() {
        auto* ready = std::get_if<StorageReadyHold>(&state_);
        std::optional<StorageReadyHold> result;
        if (ready) result.emplace(std::move(*ready));
        Finish();
        return result;
    }
};

struct PeerHit {
    PeerLeaseId lease;
    std::int32_t num_tokens{0};
    std::vector<std::uint8_t> checkpoint;  // Original holder answer, for an exact re-PIN.
};

// A peer landing extends an optional Disk/L3 prefix. The two leases expire
// together on the peer clock. A repair returns the base to its original clock.
struct PeerReady {
    StorageReadyHold hold;
    std::optional<StorageReadyHold> base;
    enum class Attempt { kInitial, kRepair };
    Attempt attempt;
};

struct PeerLandingOutcome {
    std::int32_t begin_tokens;
    std::int32_t end_tokens;
    bool has_tail;
    enum class Released { kExpired, kCleared, kRepair };
    std::variant<PeerReady, Released> state;

    bool ReleasedBy(Released reason) const {
        const auto* released = std::get_if<Released>(&state);
        return released && *released == reason;
    }
};

class PeerPreparation {
    struct Unprobed {};
    struct WaitingForDisk {
        std::int64_t deadline_us;
    };
    struct Done {};
    std::variant<Unprobed, WaitingForDisk, Done, PeerHit> lookup_;
    // Keep the last successful boundary for miss attribution even while a
    // repair is pending, or after its hold expired or the cache was cleared.
    std::optional<PeerLandingOutcome> landing_;

public:
    bool Prepared() const { return std::holds_alternative<Done>(lookup_) || HasHit(); }
    bool WaitForDisk(std::int64_t now_us, std::int64_t deadline_us) {
        if (std::holds_alternative<Unprobed>(lookup_)) lookup_ = WaitingForDisk{deadline_us};
        const auto* wait = std::get_if<WaitingForDisk>(&lookup_);
        _assert(wait != nullptr, "only a pending peer lookup can wait for Disk");
        return now_us < wait->deadline_us;
    }
    void Finish() { lookup_ = Done{}; }
    void Offer(PeerHit hit) { lookup_ = std::move(hit); }
    bool HasHit() const { return std::holds_alternative<PeerHit>(lookup_); }
    PeerHit TakeHit() {
        auto* offered = std::get_if<PeerHit>(&lookup_);
        _assert(offered != nullptr, "taking a peer hit requires a live offer");
        PeerHit hit = std::move(*offered);
        Finish();
        return hit;
    }
    const std::optional<PeerLandingOutcome>& Landing() const { return landing_; }
    const PeerReady* Ready() const { return landing_ ? std::get_if<PeerReady>(&landing_->state) : nullptr; }
    void Land(std::int32_t begin, std::int32_t end, bool has_tail, StorageReadyHold hold, StoragePreparation& storage) {
        _assert(!Ready(), "a peer landing cannot replace a live Ready hold");
        const auto attempt = landing_ ? PeerReady::Attempt::kRepair : PeerReady::Attempt::kInitial;
        landing_ =
            PeerLandingOutcome{begin, end, has_tail, PeerReady{std::move(hold), storage.TakeReadyAndFinish(), attempt}};
    }
    void Expire() {
        _assert(Ready() != nullptr, "only a live peer Ready hold can expire");
        landing_->state = PeerLandingOutcome::Released::kExpired;
    }
    void Clear() {
        if (landing_) landing_->state = PeerLandingOutcome::Released::kCleared;
    }
    void ReleaseBase() {
        if (landing_) {
            if (auto* ready = std::get_if<PeerReady>(&landing_->state)) ready->base.reset();
        }
    }
    bool CanRepair() const {
        const auto* ready = Ready();
        return ready && ready->attempt == PeerReady::Attempt::kInitial;
    }
    void Retry() {
        _assert(CanRepair(), "only an initial live peer landing can be repaired");
        std::get<PeerReady>(landing_->state).attempt = PeerReady::Attempt::kRepair;
        lookup_ = Unprobed{};
    }
    void StartLookup(StoragePreparation& storage) {
        Finish();
        if (!Ready()) return;
        auto& ready = std::get<PeerReady>(landing_->state);
        if (ready.base) storage.Hold(std::move(*ready.base));
        landing_->state = PeerLandingOutcome::Released::kRepair;
    }
};

// An outstanding refresh pins the previous proxy blocks until its answer
// replaces them. Only the settled answer can supply an admission boundary.
class SharedL2Preparation {
public:
    struct Hit {
        std::vector<CacheBlockRef> blocks;
        std::int32_t kv_tokens{0};
        std::int32_t prefix_pages{0};
    };

private:
    struct Unasked {};
    struct AskingProvisional {};
    struct Provisional {
        Hit hit;
    };
    struct Asking {
        std::vector<CacheBlockRef> pins;
    };
    struct Settled {
        Hit hit;
    };
    std::variant<Unasked, AskingProvisional, Provisional, Asking, Settled> state_;

public:
    bool CanProbe(bool provisional) const {
        return std::holds_alternative<Unasked>(state_) ||
               (!provisional &&
                (std::holds_alternative<AskingProvisional>(state_) || std::holds_alternative<Provisional>(state_)));
    }
    void UseDevice(bool recheck) {
        if (recheck)
            state_ = Provisional{};
        else
            state_ = Settled{};
    }
    void Ask(bool provisional) {
        if (provisional) {
            state_ = AskingProvisional{};
        } else if (auto* previous = std::get_if<Provisional>(&state_)) {
            state_ = Asking{std::move(previous->hit.blocks)};
        } else {
            state_ = Asking{};
        }
    }
    bool AwaitingAnswer() const {
        return std::holds_alternative<AskingProvisional>(state_) || std::holds_alternative<Asking>(state_);
    }
    void Answer(Hit hit) {
        _assert(AwaitingAnswer(), "a shared L2 answer needs a pending lookup");
        if (std::holds_alternative<AskingProvisional>(state_))
            state_ = Provisional{std::move(hit)};
        else
            state_ = Settled{std::move(hit)};
    }
    bool IsSettled() const { return std::holds_alternative<Settled>(state_); }
    const Hit& SettledHit() const {
        const auto* settled = std::get_if<Settled>(&state_);
        _assert(settled != nullptr, "shared L2 admission requires a settled lookup");
        return settled->hit;
    }
};

// Both limits span chunks, including a suspension between two chunks.
struct PrefillPacing {
    std::int32_t deferred_rounds{0};
    std::int32_t rounds_given_way{0};
};

// A deferred P-side destination can be announced before the final result.
enum class DecodeDestination { kUnannounced, kReady };

struct PrefillProgress {
    PrefillPacing pacing;
    DecodeDestination destination{DecodeDestination::kUnannounced};
};

struct AdmissionResources {
    TokenContainer* token_container;
    std::int32_t prefix_granularity;
    PrefillProgress prefill;
    // Reported only if the prompt takes local admission.
    const char* peer_local_reason{nullptr};
    // Last observed hit for load reporting and early-window votes. The
    // first-chunk plan rechecks actual coverage before spending a vote.
    std::int32_t cached_prefix_tokens{0};
    StoragePreparation storage;
    PeerPreparation peer;
    SharedL2Preparation shared_l2;
    // Oldest prompt's bypass count, or eligible prefill rounds spent waiting,
    // according to the scheduler's short-prefill aging policy.
    std::int64_t short_prefill_age{0};
    // Fixed prompt identities for admission retries, never residency. Leaving
    // the pre-admission states releases them together with the storage hold.
    PreparedPrefixKeys prefix_keys;

    // Disk accounting includes a local hold underneath a peer extension.
    const StorageReadyHold* LocalHold() const {
        if (const auto* ready = peer.Ready()) return ready->base ? &*ready->base : nullptr;
        return storage.Ready();
    }
};

}  // namespace tokenspeed::fsm
