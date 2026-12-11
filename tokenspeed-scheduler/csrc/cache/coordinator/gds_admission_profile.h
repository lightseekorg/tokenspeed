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
#include <optional>
namespace tokenspeed {
class CacheStore;
// Sample the complete coordinator admission, including progress publication,
// planning, commit, allocation, and local temporary cleanup. Logging is outside
// the timed region and uses the existing explicit GDS CPU sampling setting.
class GdsAdmissionProfile {
public:
    explicit GdsAdmissionProfile(const CacheStore& store);
    ~GdsAdmissionProfile();
    GdsAdmissionProfile(const GdsAdmissionProfile&) = delete;
    GdsAdmissionProfile& operator=(const GdsAdmissionProfile&) = delete;

private:
    std::uintptr_t store_{};
    std::uint64_t attempt_{};
    std::optional<std::int64_t> cpu_begin_;
    std::int64_t wall_begin_{};
    bool sampled_{};
};
}  // namespace tokenspeed
