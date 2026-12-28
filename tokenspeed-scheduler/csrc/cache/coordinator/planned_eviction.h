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

#include <memory>
#include <type_traits>
#include <vector>

#include "cache/coordinator/victim_set.h"

namespace tokenspeed {

// Opaque policy-specific commit payload owned by a PlannedEviction.
// Empty (null, zero heap allocation) on ordinary LRU plans; policy internals
// live in policy-internal headers (such as gds_tiered.h) and are constructed,
// inspected, and destroyed without exposing them through PlannedEviction.
struct EvictionCommit;

class EvictionCommitHandle {
public:
    EvictionCommitHandle() noexcept;
    explicit EvictionCommitHandle(std::unique_ptr<EvictionCommit> commit) noexcept;
    ~EvictionCommitHandle() noexcept;
    EvictionCommitHandle(const EvictionCommitHandle&) = delete;
    EvictionCommitHandle& operator=(const EvictionCommitHandle&) = delete;
    EvictionCommitHandle(EvictionCommitHandle&&) noexcept;
    EvictionCommitHandle& operator=(EvictionCommitHandle&&) noexcept;

    explicit operator bool() const noexcept { return static_cast<bool>(commit_); }
    void Reset() noexcept;
    const EvictionCommit* Get() const noexcept { return commit_.get(); }

private:
    std::unique_ptr<EvictionCommit> commit_;
};

static_assert(sizeof(EvictionCommitHandle) == sizeof(void*),
              "EvictionCommitHandle must remain pointer-sized with zero LRU overhead");

struct PlannedEviction {
    std::vector<VictimSet> victims;
    EvictionCommitHandle commit;

    bool Empty() const noexcept { return victims.empty() && !commit; }
    bool HasCommit() const noexcept { return static_cast<bool>(commit); }
};

static_assert(std::is_nothrow_move_constructible_v<PlannedEviction>);
static_assert(std::is_nothrow_move_assignable_v<PlannedEviction>);
static_assert(!std::is_copy_constructible_v<PlannedEviction>);
static_assert(!std::is_copy_assignable_v<PlannedEviction>);

}  // namespace tokenspeed
