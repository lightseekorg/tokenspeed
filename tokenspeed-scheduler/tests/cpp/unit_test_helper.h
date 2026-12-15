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
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "scheduler/types.h"

namespace tokenspeed::test {

// The Host store hold caps of a scenario that does not test the hold: where
// the config streams to a local Host L2 under write-through, both 0 (every
// pinned Host store goes out in the plan that started it) unless it set
// either cap itself; elsewhere none, since Validate refuses caps there.
// Reapply after changing the role, the write policy or the Host tier: only
// the 0 and 0 this helper sets are cleared, so caps a test set on a config
// that holds no pinned store still reach Validate and are refused.
inline SchedulerConfig WithNoStoreHold(SchedulerConfig config) {
    if (!config.HoldsPinnedHostStores()) {
        if (config.host_store_hold_max_plans == 0 && config.host_store_hold_max_blocks == 0) {
            config.host_store_hold_max_plans.reset();
            config.host_store_hold_max_blocks.reset();
        }
    } else if (!config.host_store_hold_max_plans && !config.host_store_hold_max_blocks) {
        config.host_store_hold_max_plans = 0;
        config.host_store_hold_max_blocks = 0;
    }
    return config;
}

// Existing scheduling scenarios explicitly choose the same physical packing
// on every tier, and no Host store hold (WithNoStoreHold). Tests for compact
// Host geometry construct their config directly; tests of the hold set its
// caps first.
inline SchedulerConfig WithHostPackingFromDevice(SchedulerConfig config) {
    config.host_group_packing.clear();
    if (config.HasHostCache() || config.HasSnapshotPool()) {
        for (const CacheGroupConfig& group : config.cache_groups) {
            config.host_group_packing.push_back(group.cache_blocks_per_lcm_block);
        }
    }
    return WithNoStoreHold(std::move(config));
}

// Generate a consecutive token sequence for test inputs.
inline std::vector<std::int32_t> MakeTokens(int32_t count, std::int32_t start = 1) {
    std::vector<std::int32_t> tokens(count);
    std::iota(tokens.begin(), tokens.end(), start);
    return tokens;
}

// Generate a token sequence aligned to granularity.
inline std::vector<std::int32_t> MakeAlignedTokens(int32_t num_pages, int32_t granularity, std::int32_t start = 1) {
    return MakeTokens(num_pages * granularity, start);
}

}  // namespace tokenspeed::test
