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

#include "scheduler/held_write_backs.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include "utils.h"

namespace tokenspeed {

HeldWriteBacks::HeldWriteBacks(std::int32_t max_plans, std::int32_t max_blocks)
    : max_plans_{max_plans}, max_blocks_{max_blocks} {
    _assert(max_plans_ >= 0 && max_blocks_ >= 0, "Host store hold limits must not be negative");
    _assert((max_plans_ == 0) == (max_blocks_ == 0), "Host store hold limits must be both 0 or both positive");
}

void HeldWriteBacks::Hold(WriteBackOperation store, std::int64_t plan_calls) {
    _assert(store.source_pinned, "only a pinned Host store may wait for a later plan");
    _assert(plan_calls >= 0, "plan count must not be negative");
    _assert(!held_since_plan_ || plan_calls >= *held_since_plan_,
            "plan count must not go backwards while stores are held");
    if (!held_since_plan_) {
        held_since_plan_ = plan_calls;
    }
    held_blocks_ += store.transfers.size();
    ops_.push_back(std::move(store));
}

std::vector<WriteBackOperation> HeldWriteBacks::FlushIfReady(std::vector<WriteBackOperation> stream_ordered,
                                                             std::optional<WriteBackOperation> newly_pinned,
                                                             const FlushContext& context) {
    _assert(context.plan_calls >= 0, "plan count must not be negative");
    const std::size_t held_before_plan = ops_.size();
    if (newly_pinned) {
        Hold(std::move(*newly_pinned), context.plan_calls);
    }
    if (ops_.empty()) {
        return stream_ordered;
    }
    _assert(held_since_plan_.has_value(), "non-empty held write-backs must record held_since_plan");
    _assert(context.plan_calls >= *held_since_plan_, "plan count must not go backwards while stores are held");
    if (!shouldEmit(!stream_ordered.empty(), context)) {
        return stream_ordered;
    }

    std::vector<WriteBackOperation> emitted;
    if (stream_ordered.empty()) {
        emitted = std::exchange(ops_, {});
    } else {
        // Prior held stores precede this plan's stream-ordered stores and
        // newly pinned stores follow them, matching the unheld plan order.
        emitted.reserve(ops_.size() + stream_ordered.size());
        const auto started_in_plan = ops_.begin() + static_cast<std::ptrdiff_t>(held_before_plan);
        emitted.insert(emitted.end(), std::make_move_iterator(ops_.begin()), std::make_move_iterator(started_in_plan));
        emitted.insert(emitted.end(), std::make_move_iterator(stream_ordered.begin()),
                       std::make_move_iterator(stream_ordered.end()));
        emitted.insert(emitted.end(), std::make_move_iterator(started_in_plan), std::make_move_iterator(ops_.end()));
        ops_.clear();
    }
    held_since_plan_.reset();
    held_blocks_ = 0;
    return emitted;
}

bool HeldWriteBacks::shouldEmit(bool has_stream_ordered, const FlushContext& context) const {
    const bool holds = max_plans_ > 0;
    return !holds || !context.has_forward || context.has_extends || context.capacity_blocked || has_stream_ordered ||
           context.has_other_cache_work || context.plan_calls - *held_since_plan_ >= max_plans_ ||
           held_blocks_ >= static_cast<std::size_t>(max_blocks_);
}

}  // namespace tokenspeed
