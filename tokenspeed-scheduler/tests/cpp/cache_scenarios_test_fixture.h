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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cache/core/cache_types.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/operations/cache.h"
#include "scheduler/operations/progress.h"

namespace tokenspeed::test {

inline CacheGroupConfig MakeGroup(const std::string& id, std::int32_t block_granularity, std::int32_t total_pages,
                                  AttnKind kind, std::int32_t sliding_window_tokens = 0) {
    CacheGroupConfig g;
    g.group_id = id;
    g.block_granularity = kind == AttnKind::kState ? 0 : block_granularity;
    g.total_pages = total_pages;
    g.attn_kind = kind;
    if (sliding_window_tokens > 0) {
        g.sliding_window_tokens = sliding_window_tokens;
    }
    return g;
}

// Drives a request's FSM through a capacity retraction the way the scheduler
// does: image the data slots into `snapshot_pool` (no Host L2 here), take a
// blob slot, and suspend. The store pairs are dropped as the transfer manager
// would after resolving them into the wire op.
inline void RetractForTest(Request& request, CacheCoordinator& coordinator, SnapshotSlotAllocator& slots,
                           std::int64_t epoch) {
    // These FSM-level tests extend tokens without admitting pages for them,
    // so image what the tables actually hold.
    std::int32_t num_tokens = request.NumComputedTokens();
    for (std::int32_t g = 0; g < coordinator.NumGroups(); ++g) {
        const BlockTable& table = request.BlockTablesRef()[static_cast<std::size_t>(g)];
        num_tokens =
            std::min(num_tokens, table.NumBlocks() * coordinator.GroupBlockGranularity(g) - table.AvailableTokens());
    }
    std::optional<CacheCoordinator::ImageTaken> taken =
        coordinator.TakeImage(request.BlockTablesRef(), num_tokens,
                              std::vector<std::vector<ImageSlot>>(static_cast<std::size_t>(coordinator.NumGroups())));
    {
        INFO("the test's snapshot pool must hold the image");
        REQUIRE(taken);
    }
    taken->store_pairs.clear();
    request.Apply(fsm::SnapshotRetractEvent{&coordinator, epoch, request.HasGeneratedOutput(), std::move(taken->image),
                                            /*kv_event_tails=*/{},
                                            std::make_shared<SnapshotSlotIndex>(slots.Allocate()),
                                            /*image_stores=*/{}});
}

// Collect every real (>0) physical page id across all rows of a group.
inline std::vector<std::int32_t> RealPages(const std::vector<std::vector<std::int32_t>>& group) {
    std::vector<std::int32_t> out;
    for (const auto& row : group) {
        for (std::int32_t id : row) {
            if (id > 0) out.push_back(id);
        }
    }
    return out;
}

inline void SendAbort(Scheduler& scheduler, const std::string& id) {
    ExecutionEvent event;
    event.With(forward::Abort{.request_id = id});
    scheduler.Advance(std::move(event));
}

}  // namespace tokenspeed::test
