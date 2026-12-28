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
#include <vector>

#include "cache/tier/transfer.h"

namespace tokenspeed {

// Holds pinned Host write-backs across decode-only plans up to configured
// plan-age and block-count limits (docs/design/scheduler.md §2).
// Owns only the queued wire operations and hold counters; Device/Host block
// pins stay in TierTransferManager.
class HeldWriteBacks {
public:
    struct FlushContext {
        std::int64_t plan_calls;
        bool has_forward;
        bool has_extends;
        bool capacity_blocked;
        bool has_other_cache_work;
    };

    // Both limits must be 0 (emit every held store on the next plan) or both
    // positive (hold across decode-only plans up to either limit).
    HeldWriteBacks(std::int32_t max_plans, std::int32_t max_blocks);

    HeldWriteBacks(const HeldWriteBacks&) = delete;
    HeldWriteBacks& operator=(const HeldWriteBacks&) = delete;
    HeldWriteBacks(HeldWriteBacks&&) = delete;
    HeldWriteBacks& operator=(HeldWriteBacks&&) = delete;

    bool Empty() const noexcept { return ops_.empty(); }
    std::size_t Size() const noexcept { return ops_.size(); }
    std::size_t HeldBlocks() const noexcept { return held_blocks_; }
    std::optional<std::int64_t> HeldSincePlan() const noexcept { return held_since_plan_; }

    // Queues a pinned Host store for a later plan, stamping the hold's start
    // plan when empty and counting its transfers.
    void Hold(WriteBackOperation store, std::int64_t plan_calls);

    // Absorbs this plan's optional newly pinned store and returns
    // `stream_ordered` alone while the hold stays active, or flushes in 3-stage
    // deterministic order (prior held -> stream-ordered -> newly pinned) when
    // any flush trigger or limit fires.
    std::vector<WriteBackOperation> FlushIfReady(std::vector<WriteBackOperation> stream_ordered,
                                                 std::optional<WriteBackOperation> newly_pinned,
                                                 const FlushContext& context);

private:
    bool shouldEmit(bool has_stream_ordered, const FlushContext& context) const;

    const std::int32_t max_plans_{0};
    const std::int32_t max_blocks_{0};
    std::vector<WriteBackOperation> ops_;
    std::optional<std::int64_t> held_since_plan_{};
    std::size_t held_blocks_{0};
};

}  // namespace tokenspeed
