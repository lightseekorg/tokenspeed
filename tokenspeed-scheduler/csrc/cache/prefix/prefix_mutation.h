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

#include "cache/core/cache_types.h"

namespace tokenspeed {

enum class PrefixMutationKind : std::uint8_t {
    kBoundaryLink,
    kBoundaryErase,
    kEntryRegister,
    kEntryErase,
    kEntryDemote,
    kHostPromise,
    kCheckpointObserve,
    kCheckpointReparent,
    kCheckpointRemove,
    kCheckpointStamp,
    kWatermarkUpdate,
    kCheckpointClear,
};

struct PrefixMutationEvent {
    PrefixMutationKind kind{PrefixMutationKind::kBoundaryLink};
    CacheTier tier{CacheTier::kDevice};
    bool flag{false};      // demoted / reserved / fresh
    CacheKey key{};        // Entry* / HostPromise
    ContentHash hash{};    // Boundary* / Checkpoint*
    ContentHash parent{};  // BoundaryLink / CheckpointObserve / CheckpointReparent
    std::int32_t tokens{0};
    std::int32_t tail_tokens{0};
    std::uint64_t sequence{0};
    double value1{0.0};  // stamp / device_watermark
    double value2{0.0};  // host_stamp / host_watermark
};

// Non-owning, main-thread observer for ordered prefix and checkpoint mutations.
// Producers call Emit() without taking queue locks; implementations stay non-blocking.
class PrefixMutationSink {
public:
    virtual void Emit(PrefixMutationEvent event) noexcept = 0;

protected:
    PrefixMutationSink() = default;
    ~PrefixMutationSink() = default;
    PrefixMutationSink(const PrefixMutationSink&) = delete;
    PrefixMutationSink& operator=(const PrefixMutationSink&) = delete;
};

}  // namespace tokenspeed
