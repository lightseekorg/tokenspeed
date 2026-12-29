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
#include <limits>
#include <numeric>
#include <vector>

#include "cache/core/block_pool.h"
#include "utils.h"

namespace tokenspeed {
// One LCM block is scale units. Every child contributes an exact integer,
// including geometries such as 9/144/1152; only the final score uses double.
class GdsCapacityUnits {
public:
    GdsCapacityUnits(const BlockPool& pool, std::size_t groups) {
        for (std::size_t group = 0; group < groups; ++group) {
            const auto packing = static_cast<std::int64_t>(pool.Packing(static_cast<std::uint32_t>(group)));
            const auto factor = packing / std::gcd(scale_, packing);
            FatalCheck(packing > 0 && scale_ <= std::numeric_limits<std::int64_t>::max() / factor,
                       "GDS capacity packing LCM exceeds integer units");
            scale_ *= factor;
        }
        FatalCheck(
            pool.NumLcmBlocks() == 0 || scale_ <= std::numeric_limits<std::int64_t>::max() / 4 / pool.NumLcmBlocks(),
            "GDS capacity and reservation units exceed int64");
        for (std::size_t group = 0; group < groups; ++group) {
            weights_.push_back(scale_ / pool.Packing(static_cast<std::uint32_t>(group)));
        }
    }
    std::int64_t Weight(std::uint32_t group) const { return weights_.at(group); }
    std::int64_t Scale() const { return scale_; }
    double Blocks(std::int64_t units) const { return static_cast<double>(units) / static_cast<double>(scale_); }

private:
    std::int64_t scale_{1};
    std::vector<std::int64_t> weights_;
};
}  // namespace tokenspeed
