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
#include <variant>

namespace tokenspeed {
namespace cache {
struct WriteBackDone {
    std::uint32_t op_id{};
};

// A prefix load-back landed: every row was copied. Its destinations were
// published at admission (Host-warm hits); the ACK drops the op's pins.
struct LoadBackDone {
    std::uint32_t op_id{};
};

// A retraction image's tail leg (SnapshotStoreOperation) completed its D2H
// copies and the slot-state export.
struct SnapshotDone {
    std::uint32_t op_id{};
};

// A SnapshotRestoreOperation completed every H2D row and the slot-state
// import: the restored request is schedulable again.
struct RestoreDone {
    std::uint32_t op_id{};
};

// Every replica member completed the on-device folds and compaction copies
// covering a plan's peer-withheld pages (ExecutionPlan::state_commit_fence):
// peers may pin those blocks.
struct StateCommitDone {
    std::uint32_t op_id{};
};

};  // namespace cache

using CacheEvent = std::variant<cache::WriteBackDone, cache::LoadBackDone, cache::SnapshotDone, cache::RestoreDone,
                                cache::StateCommitDone>;
}  // namespace tokenspeed
