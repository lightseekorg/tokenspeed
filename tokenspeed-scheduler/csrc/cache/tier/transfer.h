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

// Scheduler-to-runtime wire types for transfers between cache tiers.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "cache/tier/disk.h"
#include "cache/tier/shared_l2.h"
#include "cache/tier/storage.h"
#include "utils.h"

namespace tokenspeed {

struct CacheTransfer {
    std::uint32_t group_id{0};
    std::int32_t source_page{-1};
    std::int32_t destination_page{-1};
    std::string content_hash{};
    std::int32_t page_offset{0};

    bool operator==(const CacheTransfer&) const = default;
};

struct CacheTransferHash {
    std::size_t operator()(const CacheTransfer& transfer) const noexcept {
        std::size_t seed = std::hash<std::uint32_t>{}(transfer.group_id);
        const auto combine = [&seed](std::int32_t value) noexcept {
            const std::size_t hash = std::hash<std::int32_t>{}(value);
            seed ^= hash + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        };
        combine(transfer.source_page);
        combine(transfer.destination_page);
        return seed;
    }
};

namespace internal_transfer {

struct CacheTransferPtrHash {
    std::size_t operator()(const CacheTransfer* transfer) const noexcept { return CacheTransferHash{}(*transfer); }
};

struct CacheTransferPtrEqual {
    bool operator()(const CacheTransfer* lhs, const CacheTransfer* rhs) const noexcept { return *lhs == *rhs; }
};

using SeenTransferSet = std::unordered_set<const CacheTransfer*, CacheTransferPtrHash, CacheTransferPtrEqual>;

template <typename Ops>
inline constexpr bool kCanMoveOps = !std::is_const_v<std::remove_reference_t<Ops>> && std::is_rvalue_reference_v<Ops&&>;

template <typename Ops>
std::size_t TotalTransfers(const Ops& ops) noexcept {
    std::size_t total = 0;
    for (const auto& op : ops) {
        total += op.transfers.size();
    }
    return total;
}

}  // namespace internal_transfer

// How a store's Device source is protected while its D2H copy is in flight.
enum class StoreSourceGuard : std::uint8_t {
    // The scheduler pins the Device block until the runtime acknowledges the
    // copy: it stays cached and unevictable, so the runtime may copy it on
    // any stream, off the forward's critical path. Ordinary publication.
    kPinnedUntilAck,
    // The Device block is released -- and may be re-granted -- the moment the
    // store issues; the runtime must order the copy on the forward thread's
    // stream ahead of the plan's page reuse. A retraction's snapshot (the
    // victim's pages are granted away in the same round) and an eviction
    // write-back (the evicted pages fund the admissions and restores of the
    // same plan).
    kStreamOrdered,
};

struct WriteBackOperation {
    std::uint32_t op_id{0};
    std::vector<CacheTransfer> transfers;  // DEVICE→HOST.
    // False is the safe reading: the runtime orders the copy ahead of reuse.
    bool source_pinned{false};
};

// Every op on the wire carries at least one transfer, and no (group, source,
// destination) repeats within one plan: a store skips keys already in flight
// and a load targets freshly acquired pages. The runtime relies on both -- an
// op is acknowledged by its copy's completion event, so an empty op would
// never be acknowledged and its tickets would leak. A violation is a
// scheduler bug and fails here rather than being papered over.
struct WriteBackBatch {
    std::vector<std::uint32_t> op_ids;
    std::vector<std::vector<std::uint32_t>> group_ids;
    std::vector<std::vector<std::int32_t>> src_pages;
    std::vector<std::vector<std::int32_t>> dst_pages;
    std::vector<std::vector<std::string>> content_hashes;
    std::vector<std::vector<std::int32_t>> page_offsets;
    // Per op: whether the scheduler holds the Device sources until the ACK
    // (see StoreSourceGuard). The runtime must order an unpinned op's copy
    // ahead of the plan's page zeroing; a pinned op may ride any stream.
    std::vector<bool> source_pinned;

    explicit WriteBackBatch(const std::vector<WriteBackOperation>& ops) { build(ops); }
    explicit WriteBackBatch(std::vector<WriteBackOperation>&& ops) { build(std::move(ops)); }

    bool operator==(const WriteBackBatch&) const = default;

private:
    template <typename Ops>
    void build(Ops&& ops) {
        internal_transfer::SeenTransferSet seen;
        seen.reserve(internal_transfer::TotalTransfers(ops));
        for (const auto& op : ops) {
            _assert(!op.transfers.empty(), "write-back op carries no transfers");
            for (const auto& transfer : op.transfers) {
                _assert(seen.insert(&transfer).second, "duplicate write-back transfer within one plan");
            }
        }
        const std::size_t num_ops = ops.size();
        op_ids.reserve(num_ops);
        group_ids.reserve(num_ops);
        src_pages.reserve(num_ops);
        dst_pages.reserve(num_ops);
        content_hashes.reserve(num_ops);
        page_offsets.reserve(num_ops);
        source_pinned.reserve(num_ops);
        for (auto& op : ops) {
            const std::size_t n = op.transfers.size();
            std::vector<std::uint32_t> operation_groups;
            std::vector<std::int32_t> operation_sources;
            std::vector<std::int32_t> operation_destinations;
            std::vector<std::string> operation_hashes;
            std::vector<std::int32_t> operation_offsets;
            operation_groups.reserve(n);
            operation_sources.reserve(n);
            operation_destinations.reserve(n);
            operation_hashes.reserve(n);
            operation_offsets.reserve(n);
            for (auto& transfer : op.transfers) {
                operation_groups.push_back(transfer.group_id);
                operation_sources.push_back(transfer.source_page);
                operation_destinations.push_back(transfer.destination_page);
                if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                    operation_hashes.push_back(std::move(transfer.content_hash));
                } else {
                    operation_hashes.push_back(transfer.content_hash);
                }
                operation_offsets.push_back(transfer.page_offset);
            }

            op_ids.push_back(op.op_id);
            group_ids.push_back(std::move(operation_groups));
            src_pages.push_back(std::move(operation_sources));
            dst_pages.push_back(std::move(operation_destinations));
            content_hashes.push_back(std::move(operation_hashes));
            page_offsets.push_back(std::move(operation_offsets));
            source_pinned.push_back(op.source_pinned);
        }
    }
};

struct PrefixLoadTelemetry {
    std::uint64_t admission_id{0};
    std::uint64_t op_generation{0};
    std::int32_t request_pool_index{-1};
    std::uint64_t slot_generation{0};

    bool operator==(const PrefixLoadTelemetry&) const = default;
};

struct LoadBackOperation {
    std::uint32_t op_id{0};
    std::vector<CacheTransfer> transfers;  // HOST→DEVICE.
    std::string request_id;
    PrefixLoadTelemetry telemetry;
};

// Host L2 -> Device. Every source is a published Host entry: nothing a load
// touches can miss, so the op is acknowledged by its copy alone.
struct LoadBackBatch {
    std::vector<std::uint32_t> op_ids;
    std::vector<std::string> request_ids;
    std::vector<PrefixLoadTelemetry> telemetry;
    std::vector<std::vector<std::uint32_t>> group_ids;
    std::vector<std::vector<std::int32_t>> src_pages;
    std::vector<std::vector<std::int32_t>> dst_pages;
    std::vector<std::vector<std::string>> content_hashes;
    std::vector<std::vector<std::int32_t>> page_offsets;

    explicit LoadBackBatch(const std::vector<LoadBackOperation>& ops) { build(ops); }
    explicit LoadBackBatch(std::vector<LoadBackOperation>&& ops) { build(std::move(ops)); }

    bool operator==(const LoadBackBatch&) const = default;

private:
    template <typename Ops>
    void build(Ops&& ops) {
        internal_transfer::SeenTransferSet seen;
        seen.reserve(internal_transfer::TotalTransfers(ops));
        for (const auto& op : ops) {
            _assert(!op.transfers.empty(), "load-back op carries no transfers");
            for (const auto& transfer : op.transfers) {
                _assert(seen.insert(&transfer).second, "duplicate load-back transfer within one plan");
            }
        }
        const std::size_t num_ops = ops.size();
        op_ids.reserve(num_ops);
        request_ids.reserve(num_ops);
        telemetry.reserve(num_ops);
        group_ids.reserve(num_ops);
        src_pages.reserve(num_ops);
        dst_pages.reserve(num_ops);
        content_hashes.reserve(num_ops);
        page_offsets.reserve(num_ops);
        for (auto& op : ops) {
            if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                request_ids.push_back(std::move(op.request_id));
            } else {
                request_ids.push_back(op.request_id);
            }
            telemetry.push_back(op.telemetry);
            const std::size_t n = op.transfers.size();
            std::vector<std::uint32_t> operation_groups;
            std::vector<std::int32_t> operation_sources;
            std::vector<std::int32_t> operation_destinations;
            std::vector<std::string> operation_hashes;
            std::vector<std::int32_t> operation_offsets;
            operation_groups.reserve(n);
            operation_sources.reserve(n);
            operation_destinations.reserve(n);
            operation_hashes.reserve(n);
            operation_offsets.reserve(n);
            for (auto& transfer : op.transfers) {
                operation_groups.push_back(transfer.group_id);
                operation_sources.push_back(transfer.source_page);
                operation_destinations.push_back(transfer.destination_page);
                if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                    operation_hashes.push_back(std::move(transfer.content_hash));
                } else {
                    operation_hashes.push_back(transfer.content_hash);
                }
                operation_offsets.push_back(transfer.page_offset);
            }

            op_ids.push_back(op.op_id);
            group_ids.push_back(std::move(operation_groups));
            src_pages.push_back(std::move(operation_sources));
            dst_pages.push_back(std::move(operation_destinations));
            content_hashes.push_back(std::move(operation_hashes));
            page_offsets.push_back(std::move(operation_offsets));
        }
    }
};

// Which Host buffer a restore row reads: the Host L2 prefix tier or the
// request-private snapshot pool.
enum class HostTier : std::uint8_t { kL2, kSnapshotPool };

// The tail leg of a retraction image, DEVICE -> snapshot pool: the data slots
// that no published prefix entry covers, plus the request's slot-state blob
// (exported from request_pool_index into snapshot_slot of the runtime's blob
// arena). The Device sources are re-granted in the same round, so the runtime
// orders this copy on the forward thread's stream ahead of the plan's page
// reuse, exactly like a stream-ordered write-back; the two ride one fence.
// `transfers` may be empty: the blob row is always there, so the op still
// completes a copy and is acknowledged.
struct SnapshotStoreOperation {
    std::uint32_t op_id{0};
    std::string request_id;
    std::int32_t request_pool_index{-1};
    std::int32_t snapshot_slot{-1};
    std::vector<CacheTransfer> transfers;
};

// Immutable scheduler context for the operation. committed_tokens includes
// the complete prompt and accepted outputs, not client delivery or CP state.
struct RestoreTelemetry {
    std::uint64_t admission_id{0};
    std::uint64_t op_generation{0};
    std::int32_t previous_slot{-1};
    std::uint64_t previous_slot_generation{0};
    std::uint64_t slot_generation{0};
    std::uint64_t slot_previous_admission_id{0};
    std::uint64_t restore_sequence{0};
    std::int32_t committed_tokens{0};
    std::int32_t computed_tokens{0};
    std::int32_t prompt_tokens{0};

    bool operator==(const RestoreTelemetry&) const = default;
};

// The way back, Host -> DEVICE in one op: every imaged slot that was not
// claimed from the Device prefix index, each row naming its source tier, plus
// the slot-state blob imported into the new request_pool_index. An L2 row
// carries its key (content_hash / page_offset) so the ACK republishes the
// destination into the Device prefix index, except the row of the partial
// page the request keeps writing, whose destination stays private (empty
// key); pool rows carry none. Runs after
// the plan's zeroing; nothing in the round's batch reads the destinations,
// so no layerwise tracking is involved.
struct SnapshotRestoreOperation {
    std::uint32_t op_id{0};
    std::string request_id;
    std::int32_t request_pool_index{-1};
    std::int32_t snapshot_slot{-1};
    std::vector<CacheTransfer> transfers;
    std::vector<HostTier> source_tier;  // parallel to transfers
    RestoreTelemetry telemetry;
};

namespace internal_transfer {

// No (group, source, destination) repeats within one plan; an op's row set
// may be empty only when it carries another payload (the slot-state blob).
inline void ValidateUniqueTransfers(SeenTransferSet& seen, const std::vector<CacheTransfer>& transfers,
                                    const char* what) {
    for (const CacheTransfer& transfer : transfers) {
        _assert(seen.insert(&transfer).second, what);
    }
}

inline void AppendTransfers(const std::vector<CacheTransfer>& transfers, std::vector<std::uint32_t>& group_ids,
                            std::vector<std::int32_t>& src_pages, std::vector<std::int32_t>& dst_pages) {
    const std::size_t n = transfers.size();
    group_ids.reserve(n);
    src_pages.reserve(n);
    dst_pages.reserve(n);
    for (const CacheTransfer& transfer : transfers) {
        group_ids.push_back(transfer.group_id);
        src_pages.push_back(transfer.source_page);
        dst_pages.push_back(transfer.destination_page);
    }
}

}  // namespace internal_transfer

struct SnapshotStoreBatch {
    std::vector<std::uint32_t> op_ids;
    std::vector<std::string> request_ids;
    std::vector<std::int32_t> request_pool_indices;
    std::vector<std::int32_t> snapshot_slots;
    std::vector<std::vector<std::uint32_t>> group_ids;
    std::vector<std::vector<std::int32_t>> src_pages;
    std::vector<std::vector<std::int32_t>> dst_pages;

    explicit SnapshotStoreBatch(const std::vector<SnapshotStoreOperation>& ops) { build(ops); }
    explicit SnapshotStoreBatch(std::vector<SnapshotStoreOperation>&& ops) { build(std::move(ops)); }

    bool operator==(const SnapshotStoreBatch&) const = default;

private:
    template <typename Ops>
    void build(Ops&& ops) {
        internal_transfer::SeenTransferSet seen;
        seen.reserve(internal_transfer::TotalTransfers(ops));
        for (const SnapshotStoreOperation& op : ops) {
            _assert(op.request_pool_index >= 0 && op.snapshot_slot >= 0,
                    "snapshot store op must name the victim's request slot and its blob slot");
            internal_transfer::ValidateUniqueTransfers(seen, op.transfers,
                                                       "duplicate snapshot store transfer within one plan");
        }
        const std::size_t num_ops = ops.size();
        op_ids.reserve(num_ops);
        request_ids.reserve(num_ops);
        request_pool_indices.reserve(num_ops);
        snapshot_slots.reserve(num_ops);
        group_ids.reserve(num_ops);
        src_pages.reserve(num_ops);
        dst_pages.reserve(num_ops);
        for (auto& op : ops) {
            std::vector<std::uint32_t> operation_groups;
            std::vector<std::int32_t> operation_sources;
            std::vector<std::int32_t> operation_destinations;
            internal_transfer::AppendTransfers(op.transfers, operation_groups, operation_sources,
                                               operation_destinations);
            op_ids.push_back(op.op_id);
            if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                request_ids.push_back(std::move(op.request_id));
            } else {
                request_ids.push_back(op.request_id);
            }
            request_pool_indices.push_back(op.request_pool_index);
            snapshot_slots.push_back(op.snapshot_slot);
            group_ids.push_back(std::move(operation_groups));
            src_pages.push_back(std::move(operation_sources));
            dst_pages.push_back(std::move(operation_destinations));
        }
    }
};

struct SnapshotRestoreBatch {
    std::vector<RestoreTelemetry> telemetry;
    std::vector<std::uint32_t> op_ids;
    std::vector<std::string> request_ids;
    std::vector<std::int32_t> request_pool_indices;
    std::vector<std::int32_t> snapshot_slots;
    std::vector<std::vector<std::uint32_t>> group_ids;
    std::vector<std::vector<std::int32_t>> src_pages;
    std::vector<std::vector<std::int32_t>> dst_pages;
    std::vector<std::vector<std::string>> content_hashes;
    std::vector<std::vector<std::int32_t>> page_offsets;
    // Per row: HostTier as its integer value (0 = L2, 1 = snapshot pool).
    std::vector<std::vector<std::uint8_t>> source_tiers;

    explicit SnapshotRestoreBatch(const std::vector<SnapshotRestoreOperation>& ops) { build(ops); }
    explicit SnapshotRestoreBatch(std::vector<SnapshotRestoreOperation>&& ops) { build(std::move(ops)); }

    bool operator==(const SnapshotRestoreBatch&) const = default;

private:
    template <typename Ops>
    void build(Ops&& ops) {
        internal_transfer::SeenTransferSet seen;
        seen.reserve(internal_transfer::TotalTransfers(ops));
        for (const SnapshotRestoreOperation& op : ops) {
            _assert(op.request_pool_index >= 0 && op.snapshot_slot >= 0,
                    "snapshot restore op must name the new request slot and its blob slot");
            _assert(op.source_tier.size() == op.transfers.size(), "every restore row names its source tier");
            internal_transfer::ValidateUniqueTransfers(seen, op.transfers,
                                                       "duplicate snapshot restore transfer within one plan");
        }
        const std::size_t num_ops = ops.size();
        telemetry.reserve(num_ops);
        op_ids.reserve(num_ops);
        request_ids.reserve(num_ops);
        request_pool_indices.reserve(num_ops);
        snapshot_slots.reserve(num_ops);
        group_ids.reserve(num_ops);
        src_pages.reserve(num_ops);
        dst_pages.reserve(num_ops);
        content_hashes.reserve(num_ops);
        page_offsets.reserve(num_ops);
        source_tiers.reserve(num_ops);
        for (auto& op : ops) {
            telemetry.push_back(op.telemetry);
            const std::size_t n = op.transfers.size();
            std::vector<std::uint32_t> operation_groups;
            std::vector<std::int32_t> operation_sources;
            std::vector<std::int32_t> operation_destinations;
            std::vector<std::string> operation_hashes;
            std::vector<std::int32_t> operation_offsets;
            std::vector<std::uint8_t> operation_tiers;
            internal_transfer::AppendTransfers(op.transfers, operation_groups, operation_sources,
                                               operation_destinations);
            operation_hashes.reserve(n);
            operation_offsets.reserve(n);
            operation_tiers.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                    operation_hashes.push_back(std::move(op.transfers[i].content_hash));
                } else {
                    operation_hashes.push_back(op.transfers[i].content_hash);
                }
                operation_offsets.push_back(op.transfers[i].page_offset);
                operation_tiers.push_back(static_cast<std::uint8_t>(op.source_tier[i]));
            }
            op_ids.push_back(op.op_id);
            if constexpr (internal_transfer::kCanMoveOps<Ops>) {
                request_ids.push_back(std::move(op.request_id));
            } else {
                request_ids.push_back(op.request_id);
            }
            request_pool_indices.push_back(op.request_pool_index);
            snapshot_slots.push_back(op.snapshot_slot);
            group_ids.push_back(std::move(operation_groups));
            src_pages.push_back(std::move(operation_sources));
            dst_pages.push_back(std::move(operation_destinations));
            content_hashes.push_back(std::move(operation_hashes));
            page_offsets.push_back(std::move(operation_offsets));
            source_tiers.push_back(std::move(operation_tiers));
        }
    }
};

using CacheOperation = std::variant<LoadBackBatch, WriteBackBatch, SnapshotStoreBatch, SnapshotRestoreBatch,
                                    StorageOperation, DiskOperation, SharedL2Operation>;

}  // namespace tokenspeed
