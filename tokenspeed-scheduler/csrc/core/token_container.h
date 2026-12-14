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
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace tokenspeed {

// Design principle:
// only one tokens_ member variable, no more vectors storing tokens, use offsets to determine its meaning
class TokenContainer {
public:
    struct Window {
        std::int32_t begin{0};
        std::int32_t size{0};
        // Tokens before `begin` re-fed as model input on top of the window
        // (bounded replay of replayable cache groups). They are not part of
        // the window's progress: `begin` and `size` alone say which tokens
        // this chunk computes, and TokenSlice ignores the field.
        std::int32_t replay{0};
    };

    explicit TokenContainer(const std::vector<std::int32_t>& new_tokens)
        : tokens_{new_tokens}, num_prefill_tokens_(static_cast<std::int32_t>(new_tokens.size())) {}
    explicit TokenContainer(std::vector<std::int32_t>&& new_tokens) noexcept
        : tokens_{std::move(new_tokens)}, num_prefill_tokens_(static_cast<std::int32_t>(tokens_.size())) {}

    // FSM states hold raw pointers to Request::token_container_, so it must
    // neither copy nor relocate.
    TokenContainer(const TokenContainer&) = delete;
    TokenContainer& operator=(const TokenContainer&) = delete;
    TokenContainer(TokenContainer&&) = delete;
    TokenContainer& operator=(TokenContainer&&) = delete;

    void Extend(std::span<const std::int32_t> new_tokens);
    void Extend(std::initializer_list<std::int32_t> new_tokens) {
        Extend(std::span<const std::int32_t>{new_tokens.begin(), new_tokens.size()});
    }

    std::vector<std::span<const std::int32_t>> FullPrefixPages(std::int32_t prefix_granularity, bool except_last) const;
    // Full prefix pages [first_page, past_end_page), all of them complete.
    std::vector<std::span<const std::int32_t>> PrefixPages(std::int32_t prefix_granularity, std::int32_t first_page,
                                                           std::int32_t past_end_page) const;
    std::int32_t Size() const noexcept { return static_cast<std::int32_t>(tokens_.size()); }
    std::int32_t PrefillSize() const noexcept { return num_prefill_tokens_; }
    std::span<const std::int32_t> TokenSlice(Window window) const noexcept;
    std::int32_t LastToken() const noexcept { return tokens_.back(); }

private:
    std::vector<std::int32_t> tokens_;
    std::int32_t num_prefill_tokens_{};
};

}  // namespace tokenspeed
