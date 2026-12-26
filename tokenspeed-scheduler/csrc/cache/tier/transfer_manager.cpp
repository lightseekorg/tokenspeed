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

#include "cache/tier/transfer_manager.h"

#include <algorithm>
#include <iterator>
#include <memory_resource>
#include <numeric>
#include <unordered_set>
#include <utility>

#include "cache/coordinator/flat_hash_map.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

TierTransferManager::TierTransferManager(CacheCoordinator& coordinator) : coordinator_{coordinator} {
    const auto num_groups = static_cast<std::size_t>(coordinator_.NumGroups());
    for (WriteBackStats& stats : write_back_stats_) {
        stats.blocks.resize(num_groups);
    }
    prefix_load_stats_.blocks.resize(num_groups);
    restore_load_stats_.blocks.resize(num_groups);
}

std::optional<WriteBackOperation> TierTransferManager::StartPendingStores(StoreSourceGuard guard,
                                                                          HostStoreCause cause) {
    ProfileSpan profile_span{"TierTransferManager::StartPendingStores"};
    _assert(cause == HostStoreCause::kPublication || cause == HostStoreCause::kFinish,
            "only publication and finish drain the pending-store queue");
    // Called every plan and at every finish: skip collecting the in-flight keys when nothing is queued.
    if (!coordinator_.Host().HasPendingStores()) {
        return std::nullopt;
    }
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(cause)];
    // Keys already travelling: every ticket of every in-flight write-back
    // whose ACK publishes it -- an eviction write-back's key may never be
    // published (its segment can be cancelled), so it is stored again.
    // Derived from write_backs_ on demand rather than mirrored in a second
    // container that would have to be kept in step with it. Candidates join
    // the same set so a key queued twice in one round is stored once.
    std::unordered_set<CacheKey, CacheKeyHash> storing_keys;
    for (const auto& [op_id, write_back] : write_backs_) {
        if (!write_back.publishes_at_ack) {
            continue;
        }
        for (const StoreTicket& ticket : write_back.tickets) {
            storing_keys.insert(ticket.key);
        }
    }
    StoreSources sources;
    for (const auto& candidate : coordinator_.Host().TakePendingStores()) {
        if (auto source = acquireStoreSource(candidate.key, stats, storing_keys, /*pinned_sources=*/nullptr)) {
            appendStoreSource(sources, candidate.key, std::move(source));
        }
    }
    auto& [keys, device_block_refs, group_ids, buckets] = sources;
    if (keys.empty()) {
        return std::nullopt;
    }

    HostCache::HostAllocationBatch host_allocation = coordinator_.Host().AcquireHostCopies(group_ids, buckets);
    _assert(host_allocation.blocks.size() == keys.size(), "Host allocation result must stay aligned");
    stats.no_placement += host_allocation.stats.unallocated;

    const bool pin_source = guard == StoreSourceGuard::kPinnedUntilAck;
    std::vector<CacheTransfer> transfers;
    std::vector<StoreTicket> tickets;
    transfers.reserve(host_allocation.stats.allocated);
    tickets.reserve(host_allocation.stats.allocated);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        CacheBlockRef& host_block_ref = host_allocation.blocks[i];
        if (!host_block_ref) {
            continue;
        }
        const GroupAllocator& manager = coordinator_.Allocator(static_cast<std::int32_t>(group_ids[i]));
        _assert(manager.BucketOf(device_block_refs[i]->Location()) == manager.BucketOf(host_block_ref->Location()),
                "Host store pairs blocks of different owners");
        transfers.push_back(CacheTransfer{
            .group_id = group_ids[i],
            .source_page = manager.ResolveCacheBlockId(*device_block_refs[i]),
            .destination_page = manager.ResolveCacheBlockId(*host_block_ref),
            .content_hash = keys[i].content_hash.ToString(),
            .page_offset = keys[i].page_offset,
        });
        // A stream-ordered store resolves the source page id and lets the
        // reference go: the forward thread's stream orders the copy ahead of
        // any later reuse. A pinned store keeps it until the ACK.
        tickets.push_back(StoreTicket{
            std::move(keys[i]),
            pin_source ? std::move(device_block_refs[i]) : CacheBlockRef{},
            std::move(host_block_ref),
        });
        ++stats.blocks[group_ids[i]];
    }

    if (transfers.empty()) {
        return std::nullopt;
    }
    const std::uint32_t op_id = nextOpId();
    const bool inserted =
        write_backs_
            .emplace(op_id, InFlightWriteBack{.guard = guard, .tickets = std::move(tickets), .publishes_at_ack = true})
            .second;
    _assert(inserted, "duplicate store op id");
    ++stats.ops;
    return WriteBackOperation{
        .op_id = op_id,
        .transfers = std::move(transfers),
        .source_pinned = pin_source,
    };
}

CacheBlockRef TierTransferManager::acquireStoreSource(const CacheKey& key, WriteBackStats& stats,
                                                      std::unordered_set<CacheKey, CacheKeyHash>& storing_keys,
                                                      CacheCoordinator::PinnedStoreSources* pinned_sources) const {
    if (coordinator_.Host().ContainsHostCachedBlock(key)) {
        ++stats.host_cached;
        return {};
    }
    if (!storing_keys.insert(key).second) {
        ++stats.in_flight;
        return {};
    }
    // An early write must use the finished request's block. The Device
    // index may point to the same key in a forward that is still running.
    CacheBlockRef source =
        pinned_sources ? std::move(pinned_sources->at(key)) : coordinator_.AcquireDeviceCachedBlock(key);
    if (!source) {
        ++stats.evicted_before_drain;
    }
    return source;
}

void TierTransferManager::appendStoreSource(StoreSources& batch, const CacheKey& key, CacheBlockRef source) const {
    batch.group_ids.push_back(key.group_id);
    batch.buckets.push_back(
        coordinator_.Allocator(static_cast<std::int32_t>(key.group_id)).BucketOf(source->Location()));
    batch.keys.push_back(key);
    batch.device_block_refs.push_back(std::move(source));
}

SharedL2WriteOperation TierTransferManager::startSharedL2Write(StoreSources sources) {
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kPublication)];
    SharedL2WriteOperation write{.op_id = nextOpId(), .keys = sources.keys, .buckets = std::move(sources.buckets)};
    write.device_blocks.reserve(sources.keys.size());
    const auto write_carries_checkpoint = [&write](const ContentHash& hash) {
        return std::ranges::any_of(write.checkpoints, [&](const CheckpointTree::Checkpoint& checkpoint) {
            return (checkpoint.tail ? checkpoint.tail->hash : ContentHash{checkpoint.prefix_hashes.back()}) == hash;
        });
    };
    for (std::size_t i = 0; i < sources.keys.size(); ++i) {
        const CacheKey& key = sources.keys[i];
        write.device_blocks.push_back(coordinator_.Allocator(static_cast<std::int32_t>(key.group_id))
                                          .ResolveCacheBlockId(*sources.device_block_refs[i]));
        ++stats.blocks[key.group_id];
        // A checkpoint rides with its State block, once per
        // write: the owner records it when the block is registered.
        if (!coordinator_.GroupIsState(key.group_id) || write_carries_checkpoint(key.content_hash)) {
            continue;
        }
        if (std::optional<CheckpointTree::Checkpoint> checkpoint =
                coordinator_.Checkpoints().CheckpointOf(key.content_hash)) {
            write.checkpoints.push_back(std::move(*checkpoint));
        }
    }
    shared_l2_writes_.emplace(write.op_id,
                              InFlightSharedL2Write{.keys = std::move(sources.keys),
                                                    .device_block_refs = std::move(sources.device_block_refs)});
    ++stats.ops;
    return write;
}

std::vector<SharedL2WriteOperation> TierTransferManager::StartSharedL2Writes(const SharedL2Config& limits) {
    ProfileSpan profile_span{"TierTransferManager::StartSharedL2Writes"};
    return startSharedL2WriteBatches(limits, /*pinned_sources=*/nullptr);
}

std::vector<SharedL2WriteOperation> TierTransferManager::StartEarlySharedL2Writes(
    const SharedL2Config& limits, CacheCoordinator::PinnedStoreSources pinned_sources) {
    ProfileSpan span("TierTransferManager::StartEarlySharedL2Writes");
    if (pinned_sources.empty()) return {};
    return startSharedL2WriteBatches(limits, &pinned_sources);
}

std::vector<SharedL2WriteOperation> TierTransferManager::startSharedL2WriteBatches(
    const SharedL2Config& limits, CacheCoordinator::PinnedStoreSources* pinned_sources) {
    if (!coordinator_.Host().HasPendingStores() || !HasSharedL2WriteCapacity(limits)) return {};
    const auto max_keys = static_cast<std::size_t>(limits.max_keys_per_write);

    std::unordered_set<CacheKey, CacheKeyHash> storing_keys;
    for (const auto& [op_id, write] : shared_l2_writes_) {
        storing_keys.insert(write.keys.begin(), write.keys.end());
    }
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kPublication)];
    std::vector<SharedL2WriteOperation> writes;
    StoreSources batch;
    const auto append = [&](const CacheKey& key) {
        auto source = acquireStoreSource(key, stats, storing_keys, pinned_sources);
        if (!source) return;
        appendStoreSource(batch, key, std::move(source));
        if (batch.keys.size() == max_keys) {
            writes.push_back(startSharedL2Write(std::move(batch)));
            batch = {};
        }
    };
    auto& host = coordinator_.Host();
    if (pinned_sources) {
        // The finishing request's keys can be scattered throughout the queue.
        host.DrainPendingStoresIf(
            [&](const CacheKey& key) { return HasSharedL2WriteCapacity(limits) && pinned_sources->contains(key); },
            append);
    } else {
        // Ordinary writes only need the front of the queue.
        while (host.HasPendingStores() && HasSharedL2WriteCapacity(limits)) {
            for (const auto& candidate : host.TakePendingStores(max_keys - batch.keys.size())) {
                append(candidate.key);
            }
        }
    }
    if (!batch.keys.empty()) writes.push_back(startSharedL2Write(std::move(batch)));
    return writes;
}

void TierTransferManager::CompleteSharedL2Write(const cache::SharedL2WriteDone& event) {
    // The record goes with its pins: the sources are evictable again.
    if (shared_l2_writes_.erase(event.op_id) != 1) {
        throw std::invalid_argument("completion of an unknown shared L2 write");
    }
}

bool TierTransferManager::HasPinnedStoresInFlight() const {
    return !shared_l2_writes_.empty() || std::ranges::any_of(write_backs_, [](const auto& entry) {
        return entry.second.guard == StoreSourceGuard::kPinnedUntilAck;
    }) || std::ranges::any_of(snapshot_stores_, [](const auto& entry) { return entry.second.source_pinned; });
}

LoadBackOperation TierTransferManager::StartPrefixLoad(std::vector<BlockTransfer> block_transfers) {
    _assert(!block_transfers.empty(), "prefix load requires at least one block transfer");
    for (const BlockTransfer& pair : block_transfers) {
        _assert(coordinator_.Host().IsHostCachedBlock(pair.source->Location()),
                "pinned Host block lost its cache entry before load emission");
    }
    LoadBackOperation op = startLoadBack(std::move(block_transfers));
    ++prefix_load_stats_.ops;
    for (const CacheTransfer& transfer : op.transfers) {
        ++prefix_load_stats_.blocks[transfer.group_id];
    }
    return op;
}

LoadBackOperation TierTransferManager::startLoadBack(std::vector<BlockTransfer> block_transfers) {
    std::vector<CacheTransfer> transfers = resolveTransfers(block_transfers);
    const std::uint32_t op_id = nextOpId();
    const bool inserted = load_backs_.emplace(op_id, std::move(block_transfers)).second;
    _assert(inserted, "duplicate loadback op id");
    return LoadBackOperation{
        .op_id = op_id,
        .transfers = std::move(transfers),
        .telemetry = PrefixLoadTelemetry{.op_generation = (next_op_id_ - 1) >> 32},
    };
}

std::vector<HostPublication> TierTransferManager::CompleteWriteBack(std::uint32_t op_id) {
    // The runtime emits this ACK only after the asynchronous copy completes.
    // Transfer errors terminate the runtime and must never publish cache state.
    auto it = write_backs_.find(op_id);
    if (it == write_backs_.end()) {
        return {};
    }
    if (const auto* host = coordinator_.Store().HostPool(); host && host->HostTails()) {
        const auto& tails = host->HostTails();
        std::vector<std::int32_t> blocks;
        for (const StoreTicket& ticket : it->second.tickets) {
            if (ticket.key.group_id == tails->Config().group)
                blocks.push_back(host->ResolveCacheBlockId(ticket.key.group_id, ticket.host_block_ref->Location()));
        }
        tails->Commit(blocks);
    }
    // An eviction write-back's tickets publish through their segments: they
    // go with the op, and the segments hold the same Host blocks. Erasing the
    // record lands every StoreWait on the op.
    std::vector<StoreTicket> stores =
        it->second.publishes_at_ack ? std::move(it->second.tickets) : std::vector<StoreTicket>{};
    write_backs_.erase(it);
    // Publishing the Host entry also drops the tickets' Device pins (if any)
    // when `stores` goes out of scope: the source is evictable again. When
    // the key already has a canonical Host entry (an L3 prefetch of it landed
    // first), Register re-points the ticket's reference to that entry and the
    // ticket's own block goes unindexed; the returned publication names the
    // canonical block so the images pinned on the ticket's block follow.
    std::vector<HostPublication> published;
    published.reserve(stores.size());
    for (StoreTicket& ticket : stores) {
        coordinator_.Host().CacheHostBlock(ticket.host_block_ref, ticket.key, /*inherited_metadata=*/std::nullopt);
        published.push_back(HostPublication{.key = ticket.key, .block = ticket.host_block_ref});
    }
    // A segment publishes at the last ACK it waits for, in drain order,
    // less the members that became dead meanwhile.
    WriteBackStats& eviction_stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kEviction)];
    auto pending = in_flight_segments_.begin();
    for (auto segment = pending; segment != in_flight_segments_.end(); ++segment) {
        if (!std::ranges::all_of(segment->stores, &StoreWait::Landed)) {
            if (pending != segment) *pending = std::move(*segment);
            ++pending;
            continue;
        }
        const std::size_t num_members = segment->segment.members.size();
        std::vector<HostPublication> settled =
            coordinator_.Host().SettleEvictedSegment(std::move(segment->segment), /*placed_on_host=*/true);
        eviction_stats.cancelled += num_members - settled.size();
        published.insert(published.end(), std::make_move_iterator(settled.begin()),
                         std::make_move_iterator(settled.end()));
    }
    in_flight_segments_.erase(pending, in_flight_segments_.end());
    return published;
}

std::optional<WriteBackOperation> TierTransferManager::StartEvictionStores() {
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator_.TakeEvictedSegments();
    if (segments.empty()) {
        return std::nullopt;
    }
    ProfileSpan profile_span{"TierTransferManager::StartEvictionStores"};
    std::pmr::monotonic_buffer_resource scratch;
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kEviction)];
    // The newest Device access first, recording order among equals: the
    // placement drops whole segments from the back, the oldest first.
    std::ranges::stable_sort(segments, std::ranges::greater{}, &CacheEvictor::EvictedSegment::newest_access_epoch);
    const InFlightHostBlocks in_flight_blocks = inFlightHostBlocks();
    std::vector<std::vector<StoreWait>> stores(segments.size());
    // Per row to place, its member's index in its segment, with the group and
    // bucket of each: the Host copy lives in its Device source's bucket.
    std::vector<std::size_t> member_of_row;
    std::vector<std::uint32_t> group_ids;
    std::vector<std::int32_t> buckets;
    std::vector<HostCache::HostSegmentRows> segment_rows;
    // The row copying each key. A key recorded twice is copied once: the
    // segments recording it were merged (TakeEvictedSegments), and its later
    // members share that row's block.
    FlatHashMap<const CacheKey*, std::size_t> row_of_key{&scratch};
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const std::size_t first_row = member_of_row.size();
        for (std::size_t m = 0; m < segments[s].members.size(); ++m) {
            CacheEvictor::EvictedBlock& member = segments[s].members[m];
            if (member.copy_required) continue;  // destination already reserved by the joint plan
            if (member.host_block) {
                ++stats.host_cached;  // held since the eviction
                continue;
            }
            if (const auto it = in_flight_blocks.find(member.key); it != in_flight_blocks.end()) {
                ++stats.in_flight;
                member.host_block = it->second.block;
                if (std::ranges::find(stores[s], it->second.store.op_id, &StoreWait::op_id) == stores[s].end()) {
                    stores[s].push_back(it->second.store);
                }
                continue;
            }
            if (!row_of_key.TryEmplace(&member.pending.key(), member_of_row.size()).second) {
                continue;  // a key's later member, counted with its segment below
            }
            member_of_row.push_back(m);
            group_ids.push_back(member.key.group_id);
            buckets.push_back(coordinator_.Allocator(static_cast<std::int32_t>(member.key.group_id))
                                  .BucketOf(member.device_location));
        }
        segment_rows.push_back(
            HostCache::HostSegmentRows{.first_row = first_row, .past_end_row = member_of_row.size()});
    }
    HostCache::HostAllocationBatch host_allocation;
    if (!group_ids.empty()) host_allocation = coordinator_.Host().AcquireHostSegments(group_ids, buckets, segment_rows);
    _assert(host_allocation.blocks.size() == member_of_row.size(), "Host allocation result must stay aligned");

    // A stream-ordered store: the Device sources left the index at the
    // eviction and may be granted again in this plan, so no ticket holds
    // them; the runtime orders the copy ahead of the plan's page reuse.
    std::optional<std::uint32_t> op_id;
    // The op's lifetime: segments wait on the op before its record exists,
    // so it is made here and handed to the record below.
    std::shared_ptr<const StoreInFlight> in_flight;
    std::vector<CacheTransfer> transfers;
    std::vector<StoreTicket> tickets;
    transfers.reserve(host_allocation.stats.allocated);
    tickets.reserve(host_allocation.stats.allocated);
    const auto copy = [&](CacheEvictor::EvictedBlock& member, CacheBlockRef destination) {
        const auto& allocator = coordinator_.Allocator(static_cast<std::int32_t>(member.key.group_id));
        FatalCheck(allocator.BucketOf(member.device_location) == allocator.BucketOf(destination->Location()),
                   "reserved Host destination has the source owner");
        if (!op_id) {
            op_id = nextOpId();
            in_flight = std::make_shared<StoreInFlight>();
        }
        transfers.push_back(CacheTransfer{.group_id = member.key.group_id,
                                          .source_page = coordinator_.Store().DevicePool().ResolveCacheBlockId(
                                              member.key.group_id, member.device_location),
                                          .destination_page = allocator.ResolveCacheBlockId(*destination),
                                          .content_hash = member.key.content_hash.ToString(),
                                          .page_offset = member.key.page_offset});
        tickets.push_back(StoreTicket{member.key, CacheBlockRef{}, destination});
        member.host_block = std::move(destination);
        member.copy_required = false;
        ++stats.blocks[member.key.group_id];
        if (member.written_back_before) ++stats.recopied;
    };
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const HostCache::HostSegmentRows& row_range = segment_rows[s];
        // A segment is placed whole or not at all.
        if (row_range.first_row < row_range.past_end_row && !host_allocation.blocks[row_range.first_row]) {
            // Its rows and the later members that would have shared them.
            stats.no_placement += static_cast<std::uint64_t>(std::ranges::count_if(
                segments[s].members, [](const CacheEvictor::EvictedBlock& member) { return !member.host_block; }));
            coordinator_.Host().SettleEvictedSegment(std::move(segments[s]), /*placed_on_host=*/false);
            continue;
        }
        bool emitted = false;
        for (auto& member : segments[s].members) {
            if (!member.copy_required) continue;
            copy(member, std::move(member.host_block));
            emitted = true;
        }
        for (std::size_t row = row_range.first_row; row < row_range.past_end_row; ++row) {
            CacheEvictor::EvictedBlock& member = segments[s].members[member_of_row[row]];
            FatalCheck(bool(host_allocation.blocks[row]), "a Host segment is placed whole");
            copy(member, std::move(host_allocation.blocks[row]));
            emitted = true;
        }
        // A key's later members share the block its row was placed in.
        for (CacheEvictor::EvictedBlock& member : segments[s].members) {
            if (!member.host_block) {
                const std::size_t* row = row_of_key.Find(&member.pending.key());
                _assert(row != nullptr, "a repeated store key has a placement row");
                _assert(*row >= row_range.first_row && *row < row_range.past_end_row,
                        "the segments recording a key are merged into one");
                member.host_block = segments[s].members[member_of_row[*row]].host_block;
                ++stats.in_flight;  // queued twice in this drain
            }
        }
        if (emitted) {
            stores[s].push_back(StoreWait{.op_id = *op_id, .in_flight = in_flight});
        }
        if (stores[s].empty()) {
            // Every member is on the Host already: nothing to wait for.
            const std::size_t num_members = segments[s].members.size();
            stats.cancelled +=
                num_members -
                coordinator_.Host().SettleEvictedSegment(std::move(segments[s]), /*placed_on_host=*/true).size();
            continue;
        }
        in_flight_segments_.push_back(
            InFlightSegment{.segment = std::move(segments[s]), .stores = std::move(stores[s])});
    }
    if (!op_id) {
        return std::nullopt;
    }
    const bool inserted = write_backs_
                              .emplace(*op_id, InFlightWriteBack{.guard = StoreSourceGuard::kStreamOrdered,
                                                                 .tickets = std::move(tickets),
                                                                 .publishes_at_ack = false,
                                                                 .in_flight = std::move(in_flight)})
                              .second;
    _assert(inserted, "duplicate store op id");
    ++stats.ops;
    return WriteBackOperation{
        .op_id = *op_id,
        .transfers = std::move(transfers),
        .source_pinned = false,
    };
}

std::int32_t TierTransferManager::DemoteInFlightEvictions(std::span<const CacheKey> keys) {
    if (in_flight_segments_.empty() || keys.empty()) {
        return 0;
    }
    const std::unordered_set<CacheKey, CacheKeyHash> demoted_keys(keys.begin(), keys.end());
    std::int32_t demoted = 0;
    // Per key, the members holding its Host entry to publish into: the Host
    // held it when the Device entry was evicted, or an earlier store
    // published it since.
    std::unordered_map<CacheKey, std::uint32_t, CacheKeyHash> host_entry_holds;
    for (InFlightSegment& in_flight : in_flight_segments_) {
        for (CacheEvictor::EvictedBlock& member : in_flight.segment.members) {
            if (!demoted_keys.contains(member.key)) {
                continue;
            }
            const bool holds_host_entry =
                member.host_block && member.host_block == coordinator_.Store().AcquireHostCachedBlock(member.key);
            if (holds_host_entry) {
                ++host_entry_holds[member.key];
            }
            if (!member.metadata.demoted) {
                member.metadata.eviction.last_access_epoch = CacheStore::kDemotedAccessEpoch;
                member.metadata.eviction.was_acquired = false;
                member.metadata.demoted = true;
                // One publishing into a Host entry counts with that entry.
                demoted += holds_host_entry ? 0 : 1;
            }
        }
    }
    // The settlement keeps the newer of a member's date and its Host entry's,
    // so the Host entry is dated back here.
    for (const auto& [key, holds] : host_entry_holds) {
        demoted += coordinator_.Host().DemoteHostEntryHeldByWriteBack(key, holds) ? 1 : 0;
    }
    return demoted;
}

void TierTransferManager::CompleteLoadBack(std::uint32_t op_id) {
    // Both ends were pinned for the copy; the destinations were published
    // when the admission claimed the Host hit, so the ACK only lets go.
    load_backs_.erase(op_id);
}

std::vector<std::unordered_set<std::int32_t>> TierTransferManager::LoadBackDestinations() const {
    std::vector<std::unordered_set<std::int32_t>> destinations(static_cast<std::size_t>(coordinator_.NumGroups()));
    for (const auto& [op_id, transfers] : load_backs_) {
        for (const BlockTransfer& transfer : transfers) {
            const GroupAllocator& allocator = coordinator_.Allocator(static_cast<std::int32_t>(transfer.group_id));
            destinations[transfer.group_id].insert(allocator.ResolveCacheBlockId(*transfer.destination));
        }
    }
    return destinations;
}

TierTransferManager::InFlightHostBlocks TierTransferManager::inFlightHostBlocks() const {
    if (write_backs_.empty()) return {};
    InFlightHostBlocks by_key;
    std::size_t tickets = 0;
    for (const auto& [op_id, write_back] : write_backs_) tickets += write_back.tickets.size();
    by_key.reserve(tickets);
    for (const auto& [op_id, write_back] : write_backs_) {
        for (const StoreTicket& ticket : write_back.tickets) {
            // Every drain dedupes against in-flight keys (StartPendingStores
            // skips them, the others borrow their ticket's block), so a key
            // travels on at most one ticket an ACK publishes, beside those of
            // eviction write-backs (which only an eviction drain borrows).
            const InFlightHostBlock carried{.block = ticket.host_block_ref,
                                            .store = StoreWait{.op_id = op_id, .in_flight = write_back.in_flight},
                                            .publishes_at_ack = write_back.publishes_at_ack};
            if (const auto [it, inserted] = by_key.emplace(ticket.key, carried);
                !inserted && carried.publishes_at_ack) {
                it->second = carried;
            }
        }
    }
    return by_key;
}

TierTransferManager::RetractionImageSplit TierTransferManager::SplitRetractionImage(
    std::span<const BlockTable> tables, std::int32_t num_tokens, std::vector<std::vector<ImageSlot>> published) const {
    const std::int32_t num_groups = coordinator_.NumGroups();
    RetractionImageSplit split{.host_slots = std::vector<std::vector<ImageSlot>>(static_cast<std::size_t>(num_groups))};
    // A published slot rides Host L2 as its prefix entry: the existing entry
    // when the key is already Host-cached, the in-flight ticket's block when
    // an earlier store carries it (the image then waits for that store too),
    // else a Host block acquired in the Device block's bucket and copied by
    // the retraction's own write-back -- one row to place.
    if (coordinator_.Store().HasHostL2Tier()) {
        const InFlightHostBlocks in_flight = inFlightHostBlocks();
        // The rows to place by boundary, each content hash numbered in the
        // order the image's slots first name it, the prefix-closed groups'
        // slots first so the shallowest boundary comes first whatever order
        // the groups are declared in; within one, in that group order and slot
        // order.
        struct Row {
            std::uint32_t group_id;
            std::int32_t bucket;
            ImageSlot slot;
        };
        std::unordered_map<ContentHash, std::size_t> boundary_of_hash;
        std::vector<std::vector<Row>> rows_by_boundary;
        std::vector<std::int32_t> group_order(static_cast<std::size_t>(num_groups));
        std::iota(group_order.begin(), group_order.end(), 0);
        std::ranges::stable_partition(group_order,
                                      [&](std::int32_t g) { return coordinator_.GroupMatcher(g).IsPrefixClosed(); });
        for (const std::int32_t g : group_order) {
            if (coordinator_.Store().IsHostPrimary(static_cast<std::size_t>(g))) {
                continue;
            }
            const GroupAllocator& allocator = coordinator_.Allocator(g);
            for (ImageSlot& slot : published[static_cast<std::size_t>(g)]) {
                const auto [boundary, numbered] =
                    boundary_of_hash.try_emplace(slot.key.content_hash, rows_by_boundary.size());
                if (numbered) {
                    rows_by_boundary.emplace_back();
                }
                if (CacheBlockRef cached = coordinator_.Store().AcquireHostCachedBlock(slot.key)) {
                    slot.block = std::move(cached);
                    split.host_slots[static_cast<std::size_t>(g)].push_back(std::move(slot));
                    continue;
                }
                // Only a store whose ACK publishes the key: an eviction
                // write-back's segment may publish it later or never, after
                // the image has counted its L2 leg as landed.
                if (const auto it = in_flight.find(slot.key); it != in_flight.end() && it->second.publishes_at_ack) {
                    if (std::ranges::find(split.host_slot_stores, it->second.store.op_id, &StoreWait::op_id) ==
                        split.host_slot_stores.end()) {
                        split.host_slot_stores.push_back(it->second.store);
                    }
                    slot.block = it->second.block;
                    split.host_slots[static_cast<std::size_t>(g)].push_back(std::move(slot));
                    continue;
                }
                const std::int32_t bucket = allocator.BucketOf(slot.block->Location());
                rows_by_boundary[boundary->second].push_back(
                    Row{.group_id = static_cast<std::uint32_t>(g), .bucket = bucket, .slot = std::move(slot)});
            }
        }
        for (std::vector<Row>& rows : rows_by_boundary) {
            if (rows.empty()) {
                continue;  // the Host serves every slot at this hash already
            }
            split.boundaries.push_back(HostCache::HostSegmentRows{.first_row = split.slots.size(),
                                                                  .past_end_row = split.slots.size() + rows.size()});
            for (Row& row : rows) {
                split.group_ids.push_back(row.group_id);
                split.buckets.push_back(row.bucket);
                split.slots.push_back(std::move(row.slot));
            }
        }
    }

    // What the Host serves with the rows of the first `num_boundaries`
    // boundaries placed, per group: the rest is the snapshot pool's.
    const auto host_served = [&](std::size_t num_boundaries) {
        std::vector<std::vector<ImageSlot>> served = split.host_slots;
        const std::size_t num_rows = num_boundaries == 0 ? 0 : split.boundaries[num_boundaries - 1].past_end_row;
        for (std::size_t row = 0; row < num_rows; ++row) {
            served[split.group_ids[row]].push_back(split.slots[row]);
        }
        return served;
    };
    if (!split.boundaries.empty()) {
        split.num_host_boundaries =
            coordinator_.Host().NumHostBoundariesThatFit(split.group_ids, split.buckets, split.boundaries);
    }
    if (coordinator_.UsesUnifiedHostSnapshotPool()) {
        // Both L2 boundaries and private snapshot tail share one HostPool:
        // verify their joint demand fits in a single pass (every unserved data
        // slot consumes one HostPool block whether it rides L2 or private tail).
        const std::size_t l2_rows =
            split.num_host_boundaries == 0 ? 0 : split.boundaries[split.num_host_boundaries - 1].past_end_row;
        if (!coordinator_.UnifiedHostImageFits(std::span<const std::uint32_t>{split.group_ids}.first(l2_rows),
                                               std::span<const std::int32_t>{split.buckets}.first(l2_rows), tables,
                                               num_tokens, host_served(split.num_host_boundaries))) {
            split.shortfall = ImageShortfall::kSnapshotPool;
        }
    } else if (!coordinator_.SnapshotPoolHolds(tables, num_tokens, host_served(split.boundaries.size()))) {
        split.shortfall = ImageShortfall::kSnapshotPool;
    } else if (!coordinator_.SnapshotPoolHolds(tables, num_tokens, host_served(split.num_host_boundaries))) {
        split.shortfall = ImageShortfall::kHostL2;
    }
    return split;
}

std::optional<TierTransferManager::RetractionStores> TierTransferManager::StartRetractionStores(
    const std::string& request_id, std::int32_t request_pool_index, std::shared_ptr<SnapshotSlotIndex> blob_slot,
    std::span<const BlockTable> tables, std::int32_t num_tokens, RetractionImageSplit split, bool pin_sources) {
    _assert(blob_slot != nullptr && blob_slot->valid(), "a retraction image needs its blob slot");
    _assert(!split.shortfall, "a retraction takes only an image its split holds");
    WriteBackStats& stats = write_back_stats_[static_cast<std::size_t>(HostStoreCause::kRetraction)];
    // The split's Host slots: Host entries, or the blocks of stores in flight.
    for (const std::vector<ImageSlot>& slots : split.host_slots) {
        for (const ImageSlot& slot : slots) {
            if (coordinator_.Host().ContainsHostCachedBlock(slot.key)) {
                ++stats.host_cached;
            } else {
                ++stats.in_flight;
            }
        }
    }
    std::vector<std::vector<ImageSlot>> host_slots = std::move(split.host_slots);
    std::vector<StoreWait> image_stores = std::move(split.host_slot_stores);

    // The L2 leg + tail leg. When unified HostPool backs both L2 boundaries and
    // private snapshot blocks, plan, evict, and acquire both atomically so L2
    // acquisition cannot steal a parent needed by the private tail.
    std::vector<StoreTicket> tickets;
    std::vector<BlockTransfer> host_store_pairs;
    std::optional<CacheCoordinator::ImageTaken> taken;
    if (coordinator_.UsesUnifiedHostSnapshotPool()) {
        const std::size_t num_host_rows =
            split.num_host_boundaries == 0 ? 0 : split.boundaries[split.num_host_boundaries - 1].past_end_row;
        std::optional<CacheCoordinator::UnifiedImageTaken> unified = coordinator_.TakeUnifiedHostImage(
            tables, num_tokens, host_slots, std::span<const std::uint32_t>{split.group_ids}.first(num_host_rows),
            std::span<const std::int32_t>{split.buckets}.first(num_host_rows),
            std::span<const ImageSlot>{split.slots}.first(num_host_rows));
        if (!unified) {
            ++stats.image_refused;
            return std::nullopt;
        }
        host_store_pairs.reserve(num_host_rows);
        tickets.reserve(num_host_rows);
        for (std::size_t i = 0; i < split.slots.size(); ++i) {
            if (i >= num_host_rows) {
                ++stats.snapshot_fallback;
                continue;
            }
            CacheBlockRef& host_block = unified->l2_blocks[i];
            ImageSlot& slot = split.slots[i];
            CacheBlockRef device_block = std::move(slot.block);
            host_store_pairs.push_back(BlockTransfer{
                .group_id = split.group_ids[i],
                .source = device_block,
                .destination = host_block,
                .key = slot.key,
            });
            tickets.push_back(StoreTicket{
                slot.key,
                pin_sources ? std::move(device_block) : CacheBlockRef{},
                std::move(host_block),
            });
        }
        taken = std::move(unified->image);
    } else {
        // Separate Host L2 + SnapshotPool path: the L2 leg takes its rows by
        // plan, then the tail leg takes every other data slot from SnapshotPool.
        if (!split.slots.empty()) {
            const std::size_t num_host_rows =
                split.num_host_boundaries == 0 ? 0 : split.boundaries[split.num_host_boundaries - 1].past_end_row;
            HostCache::HostAllocationBatch host_blocks;
            if (num_host_rows > 0) {
                host_blocks = coordinator_.Host().AcquireHostBoundaries(
                    std::span<const std::uint32_t>{split.group_ids}.first(num_host_rows),
                    std::span<const std::int32_t>{split.buckets}.first(num_host_rows),
                    std::span<const HostCache::HostSegmentRows>{split.boundaries}.first(split.num_host_boundaries));
                _assert(host_blocks.stats.allocated == num_host_rows,
                        "the Host places the rows of the boundaries the split counted");
            }
            host_store_pairs.reserve(num_host_rows);
            tickets.reserve(num_host_rows);
            for (std::size_t i = 0; i < split.slots.size(); ++i) {
                if (i >= num_host_rows || !host_blocks.blocks[i]) {
                    ++stats.snapshot_fallback;
                    continue;  // a boundary past the ones the Host holds: this slot rides the snapshot pool instead
                }
                CacheBlockRef& host_block = host_blocks.blocks[i];
                ImageSlot& slot = split.slots[i];
                CacheBlockRef device_block = slot.block;
                host_store_pairs.push_back(BlockTransfer{
                    .group_id = split.group_ids[i],
                    .source = device_block,
                    .destination = host_block,
                    .key = slot.key,
                });
                // The ticket's Host pin is dropped at the ACK, which publishes the
                // entry; the image's own pin on the same block outlives it. When
                // pin_sources is true, the ticket also pins the Device source
                // until the ACK so the runtime may copy off the forward stream.
                tickets.push_back(StoreTicket{
                    slot.key,
                    pin_sources ? std::move(device_block) : CacheBlockRef{},
                    host_block,
                });
                slot.block = std::move(host_block);
                host_slots[split.group_ids[i]].push_back(std::move(slot));
            }
            for (std::vector<ImageSlot>& slots : host_slots) {
                std::ranges::sort(slots, {}, &ImageSlot::slot_index);
            }
        }

        // The tail leg: every other data slot, in the snapshot pool.
        taken = coordinator_.TakeImage(tables, num_tokens, host_slots);
        if (!taken) {
            ++stats.image_refused;
            return std::nullopt;  // the acquired Host blocks and tickets die here, unused (no plan reaches this)
        }
    }

    RetractionStores stores{.image = std::move(taken->image)};
    if (!tickets.empty()) {
        const std::uint32_t op_id = nextOpId();
        std::vector<CacheTransfer> transfers = resolveTransfers(host_store_pairs);
        for (std::size_t i = 0; i < transfers.size(); ++i) {
            transfers[i].content_hash = host_store_pairs[i].key.content_hash.ToString();
            transfers[i].page_offset = host_store_pairs[i].key.page_offset;
            ++stats.blocks[transfers[i].group_id];
        }
        const StoreSourceGuard guard =
            pin_sources ? StoreSourceGuard::kPinnedUntilAck : StoreSourceGuard::kStreamOrdered;
        const auto [record, inserted] = write_backs_.emplace(
            op_id, InFlightWriteBack{.guard = guard, .tickets = std::move(tickets), .publishes_at_ack = true});
        _assert(inserted, "duplicate store op id");
        image_stores.push_back(StoreWait{.op_id = op_id, .in_flight = record->second.in_flight});
        ++stats.ops;
        stores.host_store = WriteBackOperation{
            .op_id = op_id,
            .transfers = std::move(transfers),
            .source_pinned = pin_sources,
        };
    }
    {
        const std::uint32_t op_id = nextOpId();
        std::vector<CacheBlockRef> sources;
        std::vector<CacheBlockRef> destinations;
        if (pin_sources) {
            sources.reserve(taken->store_pairs.size());
        }
        destinations.reserve(taken->store_pairs.size());
        for (const BlockTransfer& pair : taken->store_pairs) {
            if (pin_sources) {
                sources.push_back(pair.source);
            }
            destinations.push_back(pair.destination);
        }
        stores.snapshot_store = SnapshotStoreOperation{
            .op_id = op_id,
            .request_id = request_id,
            .request_pool_index = request_pool_index,
            .snapshot_slot = blob_slot->slot_,
            .transfers = resolveTransfers(taken->store_pairs),
            .source_pinned = pin_sources,
        };
        const auto [record, inserted] =
            snapshot_stores_.emplace(op_id, InFlightSnapshotStore{.source_pinned = pin_sources,
                                                                  .sources = std::move(sources),
                                                                  .destinations = std::move(destinations),
                                                                  .blob_slot = std::move(blob_slot)});
        _assert(inserted, "duplicate snapshot store op id");
        image_stores.push_back(StoreWait{.op_id = op_id, .in_flight = record->second.in_flight});
    }
    stores.image_stores = std::move(image_stores);
    return stores;
}

void TierTransferManager::AttachPinnedSlotToSnapshotStore(std::uint32_t op_id, ReqPoolIndex slot) {
    const auto it = snapshot_stores_.find(op_id);
    FatalCheck(it != snapshot_stores_.end(), "attaching pinned slot to unknown snapshot store");
    FatalCheck(it->second.source_pinned, "pinned slot attachment requires a source-pinned snapshot store");
    FatalCheck(slot.valid(), "attaching an invalid request pool slot to snapshot store");
    FatalCheck(!it->second.pinned_req_pool_index.valid(), "snapshot store already holds a pinned slot");
    it->second.pinned_req_pool_index = std::move(slot);
}

SnapshotRestoreOperation TierTransferManager::StartSnapshotRestore(
    const std::string& request_id, ReqPoolIndex request_pool_index, DecodeSlotIndex decode_slot,
    std::shared_ptr<SnapshotSlotIndex> blob_slot, std::vector<BlockTransfer> load_pairs,
    std::vector<BlockTransfer> snapshot_pairs, std::uint64_t access_epoch) {
    _assert(request_pool_index.valid(), "a restore imports the slot-state blob into a request-pool row");
    _assert(blob_slot != nullptr && blob_slot->valid(), "a restore imports from the image's blob slot");
    for (const BlockTransfer& pair : load_pairs) {
        _assert(coordinator_.Host().IsHostCachedBlock(pair.source->Location()),
                "a restore's Host L2 row must come from a published Host entry");
    }
    SnapshotRestoreOperation op{
        .op_id = nextOpId(),
        .request_id = request_id,
        .request_pool_index = request_pool_index.slot_,
        .snapshot_slot = blob_slot->slot_,
        .transfers = resolveTransfers(load_pairs),
        .source_tier = std::vector<HostTier>(load_pairs.size(), HostTier::kL2),
        .telemetry =
            RestoreTelemetry{
                .op_generation = (next_op_id_ - 1) >> 32,
                .slot_generation = request_pool_index.generation(),
                .slot_previous_admission_id = request_pool_index.previous_admission_id(),
            },
    };
    // Only the L2 rows are Host L2 traffic; the snapshot-pool rows follow.
    if (!op.transfers.empty()) {
        ++restore_load_stats_.ops;
        for (const CacheTransfer& transfer : op.transfers) {
            ++restore_load_stats_.blocks[transfer.group_id];
        }
    }
    std::vector<CacheTransfer> pool_rows = resolveTransfers(snapshot_pairs);
    op.transfers.insert(op.transfers.end(), std::make_move_iterator(pool_rows.begin()),
                        std::make_move_iterator(pool_rows.end()));
    op.source_tier.insert(op.source_tier.end(), snapshot_pairs.size(), HostTier::kSnapshotPool);
    std::vector<BlockTransfer> transfers = std::move(load_pairs);
    transfers.insert(transfers.end(), std::make_move_iterator(snapshot_pairs.begin()),
                     std::make_move_iterator(snapshot_pairs.end()));
    const bool inserted =
        snapshot_restores_
            .emplace(op.op_id, InFlightSnapshotRestore{.request_id = request_id,
                                                       .transfers = std::move(transfers),
                                                       .blob_slot = std::move(blob_slot),
                                                       .request_pool_index = std::move(request_pool_index),
                                                       .decode_slot = std::move(decode_slot),
                                                       .access_epoch = access_epoch})
            .second;
    _assert(inserted, "duplicate snapshot restore op id");
    return op;
}

void TierTransferManager::CompleteSnapshotStore(std::uint32_t op_id) {
    snapshot_stores_.erase(op_id);
}

std::optional<std::string> TierTransferManager::SnapshotRestoreRequest(std::uint32_t op_id) const {
    const auto it = snapshot_restores_.find(op_id);
    return it == snapshot_restores_.end() ? std::nullopt : std::optional<std::string>{it->second.request_id};
}

TierTransferManager::RestoredSlots TierTransferManager::CompleteSnapshotRestore(std::uint32_t op_id, bool publish) {
    auto it = snapshot_restores_.find(op_id);
    if (it == snapshot_restores_.end()) {
        return RestoredSlots{};
    }
    // The L2-tier rows are the request's own prefix pages, copied back whole:
    // publish them as they were published before the retraction.
    if (publish) {
        for (BlockTransfer& transfer : it->second.transfers) {
            if (transfer.destination && !transfer.key.content_hash.empty()) {
                coordinator_.CacheDeviceBlock(transfer.destination, transfer.key, transfer.logical_block_index,
                                              transfer.boundary_kind, it->second.access_epoch);
            }
        }
    }
    // The row the blob was imported into goes back to the request (or, for a
    // request that is gone, to the allocator); the blob slot's last owner
    // may be this ticket.
    RestoredSlots slots{.request_pool_index = std::move(it->second.request_pool_index),
                        .decode_slot = std::move(it->second.decode_slot)};
    snapshot_restores_.erase(it);
    return slots;
}

std::vector<CacheTransfer> TierTransferManager::resolveTransfers(std::span<const BlockTransfer> block_transfers) const {
    std::vector<CacheTransfer> transfers;
    transfers.reserve(block_transfers.size());
    for (const BlockTransfer& block_transfer : block_transfers) {
        _assert(block_transfer.source && block_transfer.destination,
                "cache transfer requires pinned source and destination blocks");
        const GroupAllocator& manager = coordinator_.Allocator(static_cast<std::int32_t>(block_transfer.group_id));
        // Every tier transfer pairs blocks of equal residue: under page-cyclic
        // sharding the rank that owns one end owns the other.
        _assert(manager.BucketOf(block_transfer.source->Location()) ==
                    manager.BucketOf(block_transfer.destination->Location()),
                "cache transfer pairs blocks of different owners");
        transfers.push_back(CacheTransfer{
            .group_id = block_transfer.group_id,
            .source_page = manager.ResolveCacheBlockId(*block_transfer.source),
            .destination_page = manager.ResolveCacheBlockId(*block_transfer.destination),
            .content_hash = block_transfer.key.content_hash.ToString(),
            .page_offset = block_transfer.key.page_offset,
        });
    }
    return transfers;
}

}  // namespace tokenspeed
