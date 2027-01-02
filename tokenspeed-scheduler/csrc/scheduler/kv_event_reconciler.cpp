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

#include "scheduler/kv_event_reconciler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "scheduler/request.h"
#include "utils.h"

namespace tokenspeed {
namespace {

std::vector<KvEventGroupSpec> buildPublishableGroupSpecs(const CacheCoordinator& coordinator) {
    std::vector<KvEventGroupSpec> specs;
    const auto& groups = coordinator.Store().Groups();
    specs.reserve(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const CacheGroupSpec& group_spec = groups[i].Spec();
        if (group_spec.replayable) {
            continue;
        }
        KvEventSpecKind kind = KvEventSpecKind::kFullAttention;
        std::uint32_t sliding_window = 0;
        switch (group_spec.attn_kind) {
            case AttnKind::kFull:
                kind = KvEventSpecKind::kFullAttention;
                break;
            case AttnKind::kSlidingWindow:
                kind = KvEventSpecKind::kSlidingWindow;
                sliding_window = static_cast<std::uint32_t>(group_spec.sliding_window);
                break;
            case AttnKind::kState:
                kind = KvEventSpecKind::kMamba;
                break;
        }
        specs.push_back(KvEventGroupSpec{
            .group_idx = static_cast<std::uint32_t>(i), .spec_kind = kind, .sliding_window = sliding_window});
    }
    return specs;
}

}  // namespace

KvEventReconciler::KvEventReconciler(CacheCoordinator& coordinator, std::int32_t prefix_granularity, bool enabled,
                                     bool per_group_events)
    : coordinator_{coordinator}, prefix_granularity_{prefix_granularity}, enabled_{enabled} {
    _assert(prefix_granularity_ > 0, "KV event reconciler requires positive prefix granularity");
    if (enabled_) {
        if (per_group_events) {
            std::vector<KvEventGroupSpec> specs = buildPublishableGroupSpecs(coordinator_);
            // Keep plain single full-history layouts on the flat 7/3-slot path
            // with zero per-group tracking or wire overhead.
            const bool plain_single_full = specs.size() == 1 && KvEventSpecKindIsMain(specs.front().spec_kind);
            if (!plain_single_full && !specs.empty()) {
                per_group_active_ = true;
                coordinator_.EnablePerGroupBoundaryTracking();
                per_group_view_.emplace(specs);
                const auto& groups = coordinator_.Store().Groups();
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    const CacheGroupSpec& group_spec = groups[i].Spec();
                    if (group_spec.replayable || group_spec.attn_kind != AttnKind::kSlidingWindow) {
                        continue;
                    }
                    const std::int32_t blocks_per_page =
                        coordinator_.Store().BlocksPerBoundary(static_cast<std::int32_t>(i));
                    if (blocks_per_page <= 1) {
                        continue;
                    }
                    multi_block_swa_group_mask_ |= std::uint64_t{1} << i;
                    multi_block_swa_max_window_ =
                        std::max<std::int64_t>(multi_block_swa_max_window_, group_spec.sliding_window);
                    const std::int32_t sink_blocks = groups[i].Allocator().KeptHeadBlocks();
                    if (sink_blocks > 0) {
                        const std::int32_t sink_pages = (sink_blocks + blocks_per_page - 1) / blocks_per_page;
                        multi_block_swa_max_sink_pages_ = std::max(multi_block_swa_max_sink_pages_, sink_pages);
                    }
                }
            }
        }
        coordinator_.SetCacheMutationSink([this](const CacheKey& key, CacheMutation mutation) {
            _assert(key.namespace_id == kDefaultCacheNamespaceId, "a tracked boundary lies in the default namespace");
            if (mutation == CacheMutation::kLowerTierResidency) {
                onLowerTierResidencyChange(key.content_hash);
                return;
            }
            onBoundaryMutation(key);
        });
    }
}

KvEventReconciler::~KvEventReconciler() {
    if (enabled_) {
        coordinator_.SetCacheMutationSink(nullptr);
    }
}

KvEventBatch KvEventReconciler::DrainBatch(bool disk_routes_enabled) {
    if (!enabled_) {
        return {};
    }
    if (per_group_active_) {
        return drainPerGroupBatch(disk_routes_enabled);
    }
    for (const auto& hash : coordinator_.RefreshBoundaryRoutes(disk_routes_enabled)) {
        if (Boundary* boundary = boundaries_.Find(hash)) {
            markForReconcile(boundary);
        }
    }
    if (boundaries_to_reconcile_.empty()) {
        return {};
    }
    mutations_.clear();
    mutations_.reserve(boundaries_to_reconcile_.size());
    // Sample final residency once per boundary; KvEventPrefixView owns ordering.
    for (Boundary* event_boundary : boundaries_to_reconcile_) {
        event_boundary->needs_reconcile = false;
        const auto descriptor_tokens = event_boundary->stored->token_ids.size();
        const auto tail_tokens = descriptor_tokens < static_cast<std::size_t>(prefix_granularity_)
                                     ? static_cast<std::int32_t>(descriptor_tokens)
                                     : 0;
        const CacheKey boundary_key{.content_hash = event_boundary->content_hash};
        const auto status = coordinator_.BoundaryEventStatusFor(boundary_key, tail_tokens);
        const std::array<bool, kNumKvEventMedia> publishable{status.device_publishable, status.host_publishable,
                                                             status.disk_publishable};
        if (publishable != event_boundary->published) {
            const bool anywhere = status.device_publishable || status.host_publishable || status.disk_publishable;
            mutations_.push_back({.block_hash = event_boundary->stored->block_hash,
                                  .stored = anywhere ? event_boundary->stored : KvEventDescriptorRef{},
                                  .resident = publishable});
        }
        event_boundary->published = publishable;
        if (!status.retains_descriptor) {
            boundaries_.ExtractObject(event_boundary->content_hash, *event_boundary);
            releaseBoundarySlot(event_boundary);
        }
    }
    boundaries_to_reconcile_.clear();
    KvEventBatch batch = prefix_view_.ApplyMutations(mutations_);
    // Release descriptor shared_ptrs so evicted descriptors do not stay alive until the next drain.
    mutations_.clear();
    return batch;
}

KvEventBatch KvEventReconciler::drainPerGroupBatch(bool disk_routes_enabled) {
    if (coordinator_.Store().DiskPool() != nullptr && last_disk_routes_enabled_ != disk_routes_enabled) {
        last_disk_routes_enabled_ = disk_routes_enabled;
        for (Boundary& boundary : boundary_storage_) {
            if (boundary.stored) {
                markForReconcile(&boundary);
            }
        }
    }
    if (boundaries_to_reconcile_.empty()) {
        return {};
    }
    group_mutations_.clear();
    group_mutations_.reserve(boundaries_to_reconcile_.size());
    for (Boundary* event_boundary : boundaries_to_reconcile_) {
        event_boundary->needs_reconcile = false;
        const auto descriptor_tokens = event_boundary->stored->token_ids.size();
        const auto tail_tokens = descriptor_tokens < static_cast<std::size_t>(prefix_granularity_)
                                     ? static_cast<std::int32_t>(descriptor_tokens)
                                     : 0;
        const CacheKey boundary_key{.content_hash = event_boundary->content_hash};
        const auto status = coordinator_.PerGroupBoundaryStatusFor(boundary_key, tail_tokens, event_boundary->depth,
                                                                   disk_routes_enabled);
        if (status.group_resident_bits != event_boundary->published_groups) {
            const std::uint64_t any_bits =
                status.group_resident_bits[0] | status.group_resident_bits[1] | status.group_resident_bits[2];
            group_mutations_.push_back(
                KvEventGroupMutation{.block_hash = event_boundary->stored->block_hash,
                                     .stored = any_bits != 0 ? event_boundary->stored : KvEventDescriptorRef{},
                                     .depth = event_boundary->depth,
                                     .resident_bits = status.group_resident_bits});
        }
        event_boundary->published_groups = status.group_resident_bits;
        if (!status.retains_descriptor) {
            boundaries_.ExtractObject(event_boundary->content_hash, *event_boundary);
            releaseBoundarySlot(event_boundary);
        }
    }
    boundaries_to_reconcile_.clear();
    KvEventBatch batch = per_group_view_->ApplyMutations(group_mutations_);
    group_mutations_.clear();
    return batch;
}

void KvEventReconciler::RegisterPrefixPages(Request& request, std::span<const std::string> prefix_hashes,
                                            std::int32_t first_page, std::int32_t past_end_page) {
    if (!enabled_) {
        return;
    }
    _assert(first_page >= 0 && first_page <= past_end_page &&
                static_cast<std::size_t>(past_end_page) <= prefix_hashes.size(),
            "KV event page range is invalid");
    if (first_page == past_end_page) {
        return;
    }
    const auto begin = static_cast<std::size_t>(first_page);
    const auto end = static_cast<std::size_t>(past_end_page);
    boundaries_.Reserve(boundaries_.size() + (end - begin));

    std::optional<std::uint64_t> prev_hash;
    bool have_prev_hash = (begin == 0);
    if (begin > 0) {
        if (auto cached = request.CachedKvEventBlockHash(begin - 1)) {
            prev_hash = cached;
            have_prev_hash = true;
        } else if (const Boundary* prev_boundary = boundaries_.Find(ContentHash{prefix_hashes[begin - 1]})) {
            FatalCheck(prev_boundary->depth == first_page - 1,
                       "one cache content hash mapped to different KV event blocks");
            prev_hash = prev_boundary->stored->block_hash;
            have_prev_hash = true;
            request.RememberKvEventBlockHash(begin - 1, *prev_hash);
        }
    }

    for (std::size_t i = begin; i < end; ++i) {
        const ContentHash content_hash{prefix_hashes[i]};
        const auto [boundary, inserted] = boundaries_.FindOrInsert(content_hash, [&]() -> Boundary* {
            if (!have_prev_hash) {
                prev_hash = request.KvEventBlockHashes(i).back();
                have_prev_hash = true;
            }
            const std::span<const std::int32_t> tokens =
                request.TokenSlice(static_cast<std::int32_t>(i) * prefix_granularity_, prefix_granularity_);
            const std::uint64_t block_hash = HashKvBlock(tokens, prev_hash);
            auto descriptor = std::make_shared<const KvEventDescriptor>(
                KvEventDescriptor{.block_hash = block_hash,
                                  .parent_block_hash = prev_hash,
                                  .token_ids = std::vector<std::int32_t>(tokens.begin(), tokens.end()),
                                  .block_size = prefix_granularity_});
            const ContentHash parent_hash_key = i > 0 ? ContentHash{prefix_hashes[i - 1]} : ContentHash{};
            return acquireBoundarySlot(content_hash, std::move(descriptor), static_cast<std::int32_t>(i),
                                       i > 0 ? &parent_hash_key : nullptr);
        });
        // Fast path skips FNV-1a rehashing on already-registered boundaries,
        // relying on cache content-hash uniqueness plus depth/parent checks.
        FatalCheck(boundary->depth == static_cast<std::int32_t>(i) &&
                       (!have_prev_hash || boundary->stored->parent_block_hash == prev_hash),
                   "one cache content hash mapped to different KV event blocks");
        prev_hash = boundary->stored->block_hash;
        have_prev_hash = true;
        request.RememberKvEventBlockHash(i, *prev_hash);
        if (inserted) {
            if (!undescribed_lower_tier_.empty()) {
                undescribed_lower_tier_.erase(content_hash);
            }
            // The next drain drops the descriptor if publication never lands.
            markForReconcile(boundary);
            if (multi_block_swa_max_window_ > 0) {
                markMultiBlockSwaAncestorsForReconcile(*boundary);
            }
        }
    }
}

void KvEventReconciler::RegisterUndescribedLowerTierPages(Request& request,
                                                          std::span<const std::string> prefix_hashes) {
    if (!enabled_ || undescribed_lower_tier_.empty() || prefix_hashes.empty()) {
        return;
    }
    std::size_t i = 0;
    while (i < prefix_hashes.size()) {
        if (!undescribed_lower_tier_.contains(ContentHash{prefix_hashes[i]})) {
            ++i;
            continue;
        }
        const std::size_t run_start = i;
        ++i;
        while (i < prefix_hashes.size() && undescribed_lower_tier_.contains(ContentHash{prefix_hashes[i]})) {
            ++i;
        }
        RegisterPrefixPages(request, prefix_hashes, static_cast<std::int32_t>(run_start), static_cast<std::int32_t>(i));
    }
}

void KvEventReconciler::RegisterPublication(Request& request, std::span<const std::string> prefix_hashes,
                                            const CompletedPages& completed) {
    if (!enabled_) {
        return;
    }
    // Pages below the new ones keep their descriptors while the request's own
    // published blocks hold them on the Device -- not after a restore brought
    // the request back on unpublished copies -- so the range starts at the
    // first page the publication registers an entry under.
    const auto num_pages = static_cast<std::int32_t>(prefix_hashes.size());
    const std::int32_t first_page = coordinator_.FirstPublishedPage(completed);
    RegisterPrefixPages(request, prefix_hashes, first_page, num_pages);
    // A sliding group's sink blocks are registered again under the pages
    // that hold them, below the window's.
    RegisterPrefixPages(request, prefix_hashes, 0, std::min(coordinator_.PublishedSinkPages(completed), first_page));
    if (completed.tail) {
        registerTail(request, prefix_hashes, *completed.tail);
    }
}

std::vector<std::int32_t> KvEventReconciler::TailsOf(const RetractionImage& image) const {
    std::vector<std::int32_t> tails;
    if (!enabled_) {
        return tails;
    }
    for (const ImageTable& table : image.tables) {
        for (const ImageSlot& slot : table.slots) {
            if (!slot.InHostCache()) {
                continue;
            }
            // A published slot's boundary is on the Device, so it has its
            // descriptor; one with fewer tokens than a page is a tail's.
            const Boundary* boundary = boundaries_.Find(slot.key.content_hash);
            FatalCheck(boundary != nullptr, "an imaged published slot has no KV event descriptor");
            const auto tail_tokens = static_cast<std::int32_t>(boundary->stored->token_ids.size());
            const std::int32_t boundary_pos = boundary->depth * prefix_granularity_ + tail_tokens;
            if (tail_tokens < prefix_granularity_ && std::ranges::find(tails, boundary_pos) == tails.end()) {
                tails.push_back(boundary_pos);
            }
        }
    }
    return tails;
}

void KvEventReconciler::RegisterRestore(Request& request, std::span<const std::string> prefix_hashes,
                                        std::span<const std::int32_t> tails) {
    if (!enabled_) {
        return;
    }
    RegisterPrefixPages(request, prefix_hashes, 0, static_cast<std::int32_t>(prefix_hashes.size()));
    for (const std::int32_t boundary : tails) {
        const auto full_pages = static_cast<std::size_t>(boundary / prefix_granularity_);
        _assert(full_pages <= prefix_hashes.size(), "an imaged tail lies inside the request's computed pages");
        const std::span<const std::string> pages = prefix_hashes.first(full_pages);
        const std::optional<TailPublication> tail =
            request.TailPublicationAt(boundary, pages.empty() ? std::string{} : pages.back());
        _assert(tail.has_value(), "an imaged tail lies strictly inside a page");
        registerTail(request, pages, *tail);
    }
}

void KvEventReconciler::registerTail(Request& request, std::span<const std::string> prefix_hashes,
                                     const TailPublication& tail) {
    if (!enabled_) {
        return;
    }
    const auto full_pages = static_cast<std::int32_t>(prefix_hashes.size());
    std::optional<std::uint64_t> parent_hash;
    bool have_parent_hash = (full_pages == 0);
    if (full_pages > 0) {
        const auto parent_page = static_cast<std::size_t>(full_pages - 1);
        if (auto cached = request.CachedKvEventBlockHash(parent_page)) {
            parent_hash = cached;
            have_parent_hash = true;
        } else if (const Boundary* prev_boundary = boundaries_.Find(ContentHash{prefix_hashes[parent_page]})) {
            FatalCheck(prev_boundary->depth == full_pages - 1,
                       "one cache content hash mapped to different KV event blocks");
            parent_hash = prev_boundary->stored->block_hash;
            have_parent_hash = true;
            request.RememberKvEventBlockHash(parent_page, *parent_hash);
        }
    }
    const auto [boundary, inserted] = boundaries_.FindOrInsert(tail.hash, [&]() -> Boundary* {
        if (!have_parent_hash) {
            parent_hash = request.KvEventBlockHashes(static_cast<std::size_t>(full_pages)).back();
            have_parent_hash = true;
        }
        const std::span<const std::int32_t> tail_tokens =
            request.TokenSlice(full_pages * prefix_granularity_, tail.tail_tokens);
        const auto hash = HashKvBlock(tail_tokens, parent_hash);
        auto descriptor = std::make_shared<const KvEventDescriptor>(
            KvEventDescriptor{.block_hash = hash,
                              .parent_block_hash = parent_hash,
                              .token_ids = std::vector<std::int32_t>(tail_tokens.begin(), tail_tokens.end()),
                              .block_size = prefix_granularity_});
        const ContentHash parent_hash_key = full_pages > 0 ? ContentHash{prefix_hashes.back()} : ContentHash{};
        return acquireBoundarySlot(tail.hash, std::move(descriptor), full_pages,
                                   full_pages > 0 ? &parent_hash_key : nullptr);
    });
    // Deliberate fast path (skipping FNV-1a rehashing on already-registered
    // tail boundaries): verify chain depth, tail length, and parent block hash
    // rather than recomputing the block hash over tail tokens, relying on cache
    // content-hash uniqueness.
    FatalCheck(boundary->depth == full_pages &&
                   boundary->stored->token_ids.size() == static_cast<std::size_t>(tail.tail_tokens) &&
                   (!have_parent_hash || boundary->stored->parent_block_hash == parent_hash),
               "one cache content hash mapped to different KV event blocks");
    if (inserted) {
        if (!undescribed_lower_tier_.empty()) {
            undescribed_lower_tier_.erase(tail.hash);
        }
        markForReconcile(boundary);
        if (multi_block_swa_max_window_ > 0) {
            markMultiBlockSwaAncestorsForReconcile(*boundary);
        }
    }
}

void KvEventReconciler::onBoundaryMutation(const CacheKey& key) {
    Boundary* boundary = boundaries_.Find(key.content_hash);
    FatalCheck(boundary != nullptr, "cache mutation on a KV event boundary with no token descriptor");
    markForReconcile(boundary);
    if (multi_block_swa_max_window_ > 0 && key.group_id < 64 &&
        (multi_block_swa_group_mask_ & (std::uint64_t{1} << key.group_id)) != 0) {
        markMultiBlockSwaAncestorsForReconcile(*boundary);
    }
}

void KvEventReconciler::onLowerTierResidencyChange(const ContentHash& content_hash) {
    if (Boundary* boundary = boundaries_.Find(content_hash)) {
        markForReconcile(boundary);
        if (multi_block_swa_max_window_ > 0) {
            markMultiBlockSwaAncestorsForReconcile(*boundary);
        }
        return;
    }
    // Host/Disk blocks can arrive without local publication (e.g. L3 read);
    // track them until a prompt supplies tokens or lower-tier residency drops.
    if (coordinator_.HasLowerTierBoundary(content_hash)) {
        undescribed_lower_tier_.insert(content_hash);
    } else {
        undescribed_lower_tier_.erase(content_hash);
    }
}

void KvEventReconciler::markMultiBlockSwaAncestorsForReconcile(const Boundary& mutated) {
    // Re-reconcile ancestors overlapping `mutated`'s sliding window (full pages
    // or tails) via `parent_content_hash`, so this still works after `mutated`
    // has been erased from `BoundaryTree`.
    const std::int64_t mutated_tokens = static_cast<std::int64_t>(mutated.depth) * prefix_granularity_ +
                                        static_cast<std::int64_t>(mutated.stored->token_ids.size());
    const std::int64_t window_start = std::max<std::int64_t>(0, mutated_tokens - multi_block_swa_max_window_ + 1);
    const Boundary* cur = &mutated;
    while (cur->has_parent_content_hash) {
        Boundary* parent = boundaries_.Find(cur->parent_content_hash);
        if (parent == nullptr) {
            break;
        }
        const std::int64_t parent_end_tokens = static_cast<std::int64_t>(parent->depth + 1) * prefix_granularity_;
        if (parent_end_tokens <= window_start) {
            break;
        }
        markForReconcile(parent);
        cur = parent;
    }
    // Re-reconcile live sink-page boundaries (bounded by root count) when
    // `mutated` lies past a sink page's end.
    if (multi_block_swa_max_sink_pages_ > 0 && mutated.depth >= multi_block_swa_max_sink_pages_) {
        for (Boundary* sink : sink_boundaries_) {
            markForReconcile(sink);
        }
    }
}

KvEventReconciler::Boundary* KvEventReconciler::acquireBoundarySlot(const ContentHash& content_hash,
                                                                    KvEventDescriptorRef stored, std::int32_t depth,
                                                                    const ContentHash* parent_content_hash) {
    Boundary* slot = nullptr;
    if (free_boundaries_ != nullptr) {
        slot = free_boundaries_;
        free_boundaries_ = free_boundaries_->next_free;
        *slot = Boundary{};
    } else {
        slot = &boundary_storage_.emplace_back();
    }
    slot->content_hash = content_hash;
    if (parent_content_hash != nullptr) {
        slot->parent_content_hash = *parent_content_hash;
        slot->has_parent_content_hash = true;
    }
    slot->stored = std::move(stored);
    slot->depth = depth;
    if (multi_block_swa_max_sink_pages_ > 0 && depth < multi_block_swa_max_sink_pages_ &&
        slot->stored->token_ids.size() == static_cast<std::size_t>(prefix_granularity_)) {
        slot->sink_slot = sink_boundaries_.size();
        sink_boundaries_.push_back(slot);
    }
    return slot;
}

void KvEventReconciler::releaseBoundarySlot(Boundary* boundary) {
    if (boundary->sink_slot != kNoSinkSlot) {
        const std::size_t idx = boundary->sink_slot;
        Boundary* back = sink_boundaries_.back();
        sink_boundaries_[idx] = back;
        back->sink_slot = idx;
        sink_boundaries_.pop_back();
        boundary->sink_slot = kNoSinkSlot;
    }
    boundary->stored.reset();
    boundary->next_free = free_boundaries_;
    free_boundaries_ = boundary;
}

void KvEventReconciler::markForReconcile(Boundary* boundary) {
    if (!boundary->needs_reconcile) {
        boundary->needs_reconcile = true;
        boundaries_to_reconcile_.push_back(boundary);
    }
}

}  // namespace tokenspeed
