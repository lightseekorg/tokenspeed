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

#include "scheduler/capacity_model.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/prefix/prefix_matcher.h"
#include "scheduler/operations/cache.h"
#include "utils.h"

namespace tokenspeed {

namespace {

std::int64_t ceilDiv(std::int64_t value, std::int64_t divisor) {
    _assert(value >= 0 && divisor > 0, "ceilDiv requires non-negative value and positive divisor");
    return CeilDiv(value, divisor);
}

// A State group's steady-state working set: one live block per request.
// A transient input slot is used only when resuming a prefix hit or rotating
// to publish a checkpoint, and degrades to in-place evolution when no spare
// block is available.
constexpr std::int64_t kStateLiveBlocksPerRequest = 1;

}  // namespace

CapacityModel::CapacityModel(const SchedulerConfig& config) : config_{config} {
    config_.ValidateCapacityInputs();
    const std::vector<CacheGroupSpec> specs = MakeSpecsFromConfig(config_);
    groups_.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const std::unique_ptr<PrefixMatcher> matcher = MakePrefixMatcher(specs[i]);
        // The most blocks a sliding window [T - W + 1, T) can intersect: one
        // more than behind a page-aligned T when its first row falls inside a
        // block.
        const std::int64_t window_blocks = specs[i].attn_kind == AttnKind::kSlidingWindow && specs[i].sliding_window > 1
                                               ? (static_cast<std::int64_t>(specs[i].sliding_window) - 1 +
                                                  std::int64_t{2} * (specs[i].block_granularity - 1)) /
                                                     specs[i].block_granularity
                                               : 0;
        groups_.push_back(Group{
            .block_granularity = specs[i].block_granularity,
            .cache_blocks_per_lcm_block = specs[i].cache_blocks_per_lcm_block,
            .prefix_closed = matcher->IsPrefixClosed(),
            .lookback_pages = window_blocks,
        });
    }
}

std::int64_t CapacityModel::decodeWidth() const {
    // The slot the chunk completing a prompt reserves on every role: the
    // first decode/verify window, which the P role's drafter fills before
    // the remote decode ships it.
    return config_.decode_input_tokens;
}

std::int64_t CapacityModel::protectedTokens() const {
    // An overlapped forward protects one additional decode reservation that
    // cannot yet be reclaimed from the request table. The prefill role never
    // decodes locally, so it has no in-flight decode step to protect.
    if (config_.role == Role::kP) {
        return 0;
    }
    return static_cast<std::int64_t>(config_.overlap_schedule_depth) * decodeWidth();
}

std::int64_t CapacityModel::DraftWindowTokens(const SchedulerConfig& config) {
    // P hands off before its drafter writes past the first window.
    if (config.role == Role::kP || config.decode_input_tokens <= 1) {
        return 0;
    }
    return config.decode_input_tokens;
}

std::int64_t CapacityModel::tailHandoverBlocks(std::size_t group_index) const {
    // Blocks a request holds beyond its history while a published tail
    // changes hands, one admission long: a hitter copies the tail's blocks
    // out of the shared entries, which stay pinned as sources until the
    // copies land. A tail holds at most P - 1 tokens; the D role lands the
    // partial block as a fresh page instead of a copy. A sliding group
    // publishes only its lookback behind the boundary.
    if (config_.disable_prefix_cache) {
        return 0;
    }
    const Group& group = groups_[group_index];
    const std::int64_t tail_tokens = static_cast<std::int64_t>(config_.prefix_granularity) - 1;
    const std::int64_t blocks = config_.role == Role::kD ? tail_tokens / group.block_granularity
                                                         : ceilDiv(tail_tokens, group.block_granularity);
    return group.prefix_closed ? blocks : std::min(blocks, group.lookback_pages);
}

std::int64_t CapacityModel::copyInReserveBlocks(std::size_t group_index) const {
    // Blocks a fused request holds beyond its history until its first decode
    // publishes its prompt end and copies the published tail blocks into
    // them -- one per published tail block, each reserved with the block it
    // serves. The first admission can be a hitter's, whose pinned copy
    // sources (tailHandoverBlocks) it holds beside these, so the two charges
    // add up.
    return config_.role == Role::kFused ? tailHandoverBlocks(group_index) : 0;
}

std::vector<std::int64_t> CapacityModel::SingleRequestGroupPages(std::int32_t token_limit) const {
    return singleRequestGroupPages(token_limit, DraftWindowTokens(config_));
}

std::vector<std::int64_t> CapacityModel::singleRequestGroupPages(std::int32_t token_limit,
                                                                 std::int64_t draft_window_tokens) const {
    _assert(token_limit >= 0, "single-request token limit must be non-negative");
    const std::int64_t decode_width = decodeWidth();
    // Include the full final draft block, as in the concurrent bound.
    const std::int64_t protected_tokens = protectedTokens() + (token_limit > 0 ? draft_window_tokens : 0);
    // The largest accepted prompt must still leave the first decode/MTP
    // reservation inside token_limit.
    const std::int64_t max_prompt_tokens =
        std::max<std::int64_t>(static_cast<std::int64_t>(token_limit) - decode_width, 0);
    const std::int64_t chunk_tokens = config_.max_scheduled_tokens;

    std::vector<std::int64_t> group_pages(groups_.size());
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        const CacheGroupConfig& group = config_.cache_groups[i];
        if (group.attn_kind == AttnKind::kState) {
            // One live block on every role; cold start leaves slot 0 null and
            // checkpoint publication degrades to in-place when tight.
            group_pages[i] = token_limit == 0 ? 0 : kStateLiveBlocksPerRequest;
            continue;
        }
        const std::int64_t block_granularity = groups_[i].block_granularity;
        const std::int64_t lookback = groups_[i].lookback_pages;
        const std::int64_t sink_pages = ceilDiv(group.sink_tokens, block_granularity);
        const auto local_prefill_peak = [&] {
            // Across every prompt up to max_prompt_tokens, retain the largest
            // resident window seen by either the first chunk or a later chunk.
            const std::int64_t first_prompt = std::min(max_prompt_tokens, chunk_tokens);
            std::int64_t pages = ceilDiv(first_prompt + decode_width + protected_tokens, block_granularity);
            if (max_prompt_tokens > chunk_tokens) {
                const std::int64_t later_prompt = std::min(max_prompt_tokens - chunk_tokens, chunk_tokens);
                pages = std::max(pages, sink_pages + lookback + ceilDiv(chunk_tokens, block_granularity));
                pages = std::max(pages, sink_pages + lookback +
                                            ceilDiv(later_prompt + decode_width + protected_tokens, block_granularity));
            }
            return pages;
        };
        std::int64_t child_pages = token_limit == 0 ? 0 : tailHandoverBlocks(i) + copyInReserveBlocks(i);
        if (groups_[i].prefix_closed) {
            child_pages += ceilDiv(static_cast<std::int64_t>(token_limit) + protected_tokens, block_granularity);
        } else if (config_.role == Role::kD) {
            const std::int64_t dense_pages =
                ceilDiv(static_cast<std::int64_t>(token_limit) + protected_tokens, block_granularity);
            const std::int64_t window_pages = ceilDiv(static_cast<std::int64_t>(*group.sliding_window_tokens - 1) +
                                                          decode_width + protected_tokens + block_granularity - 1,
                                                      block_granularity);
            // A sliding prefix probe can retain one older lookback island
            // across null holes while the remote prompt tail is restored at
            // absolute slots. Bound both intervals, capped by a dense table.
            child_pages += std::min<std::int64_t>(dense_pages, sink_pages + lookback + window_pages);
        } else {
            child_pages += local_prefill_peak();
        }
        group_pages[i] = child_pages;
    }
    return group_pages;
}

std::vector<std::int64_t> CapacityModel::ConcurrentGroupPages(std::int64_t max_total_tokens,
                                                              std::int32_t max_context_len) const {
    if (max_total_tokens < 0) {
        throw std::invalid_argument("CapacityModel: max_total_tokens must be >= 0");
    }
    if (max_context_len < 0) {
        throw std::invalid_argument("CapacityModel: max_context_len must be >= 0");
    }
    const std::int64_t live_requests = config_.max_resident_requests;
    const std::int64_t decode_width = decodeWidth();
    const std::int64_t protected_tokens = protectedTokens() + DraftWindowTokens(config_);
    const std::int64_t chunk_tokens = config_.max_scheduled_tokens;

    std::vector<std::int64_t> group_pages(groups_.size());
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        const CacheGroupConfig& group = config_.cache_groups[i];
        if (group.attn_kind == AttnKind::kState) {
            // A State group's steady-state working set is one live block per
            // live request, whatever history the request carries.
            group_pages[i] = live_requests * kStateLiveBlocksPerRequest;
            continue;
        }
        const std::int64_t block_granularity = groups_[i].block_granularity;
        const std::int64_t lookback = groups_[i].lookback_pages;
        const std::int64_t sink_pages = ceilDiv(group.sink_tokens, block_granularity);
        // Dense history for every token, plus per request the page its
        // unaligned tail occupies and the protected tokens that may spill
        // past it: ceil((h + protected) / g) <= floor(h / g) + ceil((g - 1 +
        // protected) / g) for any history h, summed over the live requests;
        // plus per request the blocks a tail handover holds for one
        // admission and the copy-in blocks it may hold beside them.
        const std::int64_t dense_pages =
            ceilDiv(max_total_tokens, block_granularity) +
            live_requests * ceilDiv(block_granularity - 1 + protected_tokens, block_granularity);
        const std::int64_t handover_pages = live_requests * (tailHandoverBlocks(i) + copyInReserveBlocks(i));
        if (groups_[i].prefix_closed) {
            group_pages[i] = dense_pages + handover_pages;
        } else {
            // A sliding request retains at most its window (or its whole
            // context when shorter), the next decode input and the protected
            // step, at any page alignment.
            const std::int64_t resident_tokens =
                std::min<std::int64_t>(static_cast<std::int64_t>(*group.sliding_window_tokens) - 1, max_context_len);
            const std::int64_t window_pages =
                ceilDiv(resident_tokens + decode_width + protected_tokens + block_granularity - 1, block_granularity);
            if (config_.role == Role::kD) {
                // The single-request landing bound, once per live request.
                group_pages[i] =
                    std::min(dense_pages, live_requests * (sink_pages + lookback + window_pages)) + handover_pages;
            } else {
                // Every live request's resident window, plus one in-flight
                // prefill chunk behind its lookback before those rows slide.
                group_pages[i] = live_requests * (sink_pages + window_pages) + lookback +
                                 ceilDiv(std::min(chunk_tokens, max_total_tokens), block_granularity) + handover_pages;
            }
        }
    }
    return group_pages;
}

std::int64_t CapacityModel::LcmBlocksNeededFor(std::span<const std::int64_t> group_pages) const {
    _assert(group_pages.size() == groups_.size(), "page demand requires one entry per cache group");
    std::int64_t lcm_blocks = 0;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        _assert(group_pages[i] >= 0, "group page demand must be non-negative");
        if (config_.cache_groups[i].primary_tier != CacheTier::kHost) {
            lcm_blocks += ceilDiv(group_pages[i], groups_[i].cache_blocks_per_lcm_block);
        }
    }
    return lcm_blocks;
}

std::int32_t CapacityModel::MaxRequestTokenLimit(const SchedulerConfig& config) {
    // A request's token positions and the reservations past them are int32,
    // and they run past its token limit L (the prompt plus the generation
    // reserve; the prompt alone on the P role), which the runtime ends its
    // generation within:
    //  * a decode step reserves its verify window past the last computed
    //    token, decode_input_tokens wide (no runtime decode reserve is wider),
    //    and one more window for each overlapped step still in flight, so a
    //    reservation ends by L + (overlap_schedule_depth + 1) *
    //    decode_input_tokens -- on the P role too, whose last chunk reserves
    //    the first window past its prompt;
    //  * rounding such an end up to a block, or past it to the next prefix
    //    page boundary, adds at most prefix_granularity more, as every block
    //    granularity divides prefix_granularity.
    // A limit of INT32_MAX less both keeps every one of them in range.
    const std::int64_t headroom =
        (std::int64_t{config.overlap_schedule_depth} + 1) * config.decode_input_tokens + config.prefix_granularity;
    return static_cast<std::int32_t>(std::max<std::int64_t>(std::numeric_limits<std::int32_t>::max() - headroom, 0));
}

std::int32_t CapacityModel::MaxSingleRequestTokens(std::int64_t usable_lcm_blocks) const {
    return maxSingleRequestTokens(usable_lcm_blocks, DraftWindowTokens(config_));
}

std::int32_t CapacityModel::MaxUnbudgetedRequestTokens(std::int64_t usable_lcm_blocks) const {
    return maxSingleRequestTokens(usable_lcm_blocks, 0);
}

std::int32_t CapacityModel::maxSingleRequestTokens(std::int64_t usable_lcm_blocks,
                                                   std::int64_t draft_window_tokens) const {
    std::int64_t low = 0;
    std::int64_t high = MaxRequestTokenLimit(config_);
    while (low < high) {
        const std::int64_t candidate = low + (high - low + 1) / 2;
        const auto pages = singleRequestGroupPages(static_cast<std::int32_t>(candidate), draft_window_tokens);
        bool host_primary_fits = true;
        if (config_.host_allocator.total_pages > 1 && config_.host_group_packing.size() == groups_.size()) {
            std::int64_t host_parents = 0;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (config_.cache_groups[i].primary_tier == CacheTier::kHost) {
                    host_parents += ceilDiv(pages[i], config_.host_group_packing[i]);
                }
            }
            const std::int64_t usable_host_parents =
                std::max<std::int64_t>(0, config_.host_allocator.NumUsableBlocks() - config_.retraction_parent_reserve);
            host_primary_fits = host_parents <= usable_host_parents;
        } else {
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                const auto& group = config_.cache_groups[i];
                if (group.primary_tier == CacheTier::kHost && group.total_pages > 0) {
                    const std::int64_t usable = group.total_pages - 1;
                    if (pages[i] > usable) {
                        host_primary_fits = false;
                        break;
                    }
                }
            }
        }
        if (host_primary_fits && LcmBlocksNeededFor(pages) <= usable_lcm_blocks) {
            low = candidate;
        } else {
            high = candidate - 1;
        }
    }
    return static_cast<std::int32_t>(low);
}

}  // namespace tokenspeed
