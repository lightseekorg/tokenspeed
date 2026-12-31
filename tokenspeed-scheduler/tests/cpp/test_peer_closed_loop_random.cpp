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

// Dual-scheduler closed-loop random tests for peer prefix sharing
// (docs/design/cache-concepts.md, "Registered peer prefix reads").
//
// Each run drives two real Scheduler instances — a Holder and a Reader — across
// Device, Host, and (optionally) Disk tiers, relaying lookup, pin, landing,
// completion, retirement, clock, abort, retraction, flush, and Holder-restart
// (incarnation bump) events out of order under tight pool pressure.
//
// At every step the harness reconciles independent shadow state against both
// schedulers' physical pools and prefix indices to enforce four peer invariants,
// plus periodic SchedulerInvariantViolations and post-drain ClearedCacheViolations:
//   1. Isolation (NoDmaUseAfterFree): no in-flight or frozen Reader Host target
//      slot is freed, indexed, or reused by any WriteBack, DiskRead, or peer
//      landing before DMA retires (PeerFetchDone for clean completion,
//      PeerTargetRetired for frozen versioned landings).
//   2. Integrity (NoSourceEvictionWhilePinned): no Holder source block (Device,
//      Host, or Disk) pinned by an active peer offer is evicted, relocated,
//      replaced, or cleared before ClosePeerOffer (exact key + CacheBlock
//      generation match, zero ABA).
//   3. Finality (NoPermanentFreeze): frozen targets block new peer reads until
//      every frozen lease retires, after which the Reader resumes peer landings
//      and both schedulers drain within bounded rounds.
//   4. Conservation (ZeroBlockLeak): after drain + ClearCache, every tier pool,
//      tree, request slot, storage lease, peer pin, and frozen target returns
//      to zero on both Holder and Reader.

#include "parameterized_test.h"
#include <ranges>
#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/tier/disk.h"
#include "cache/tier/peer.h"
#include "integration_test_helper.h"
#include "scheduler_invariants_oracle.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kP = 4;
constexpr std::int64_t kLookupTimeoutUs = 400;
constexpr std::int64_t kHostReadyTimeoutUs = 800;
constexpr std::int32_t kInvariantCheckInterval = 20;
constexpr std::int32_t kMaxDrainRounds = 300;
constexpr std::int32_t kMaxRecoveryRounds = 30;

const BlockPool* PoolForTier(const CacheStore& store, CacheTier tier) {
    switch (tier) {
        case CacheTier::kDevice:
            return &store.DevicePool();
        case CacheTier::kHost:
            return store.HostPool();
        case CacheTier::kDisk:
            return store.DiskPool();
    }
    return nullptr;
}

CacheBlockLocation LocationFromBlockId(const BlockPool& pool, std::uint32_t group_id, std::int32_t block_id) {
    if (block_id <= 0) {
        throw std::logic_error("invalid non-positive block id " + std::to_string(block_id));
    }
    const std::int32_t packing = pool.Packing(group_id);
    const std::int32_t zero_based = block_id - 1;
    return CacheBlockLocation{
        .lcm_block_id = 1 + zero_based / packing,
        .slot_index = zero_based % packing,
    };
}

struct PeerOffer {
    std::string request_id;
    cache::PeerLookup checkpoint;
    PeerAnswer answer;
    std::uint64_t holder_incarnation{0};
    std::uint64_t lookup_unfreeze_gen{0};
};

PeerOffer MakePeerOffer(const Scheduler& holder, const PeerLookupRequest& request, std::size_t pending_new_leases,
                        bool include_disk, std::uint64_t holder_incarnation) {
    PeerAnswer answer = holder.AnswerPeerLookup({.lease = request.lease,
                                                 .prefix_hashes = request.prefix_hashes,
                                                 .tokens = request.tokens,
                                                 .max_tokens = request.max_tokens},
                                                pending_new_leases, include_disk);
    const std::int32_t end = answer.num_tokens;
    const auto full_pages = static_cast<std::size_t>(end / kP);
    return PeerOffer{
        .request_id = request.request_id,
        .checkpoint =
            cache::PeerLookup{
                .lease = request.lease,
                .prefix_hashes = {request.prefix_hashes.begin(),
                                  request.prefix_hashes.begin() + static_cast<std::ptrdiff_t>(full_pages)},
                .tokens = {request.tokens.begin(), request.tokens.begin() + static_cast<std::ptrdiff_t>(end)},
                .max_tokens = end,
            },
        .answer = std::move(answer),
        .holder_incarnation = holder_incarnation,
    };
}

struct PeerLoopKnobs {
    Role holder_role{Role::kFused};
    Role reader_role{Role::kFused};
    bool hybrid{false};
    bool gds{false};
    std::optional<bool> write_back;
    bool holder_disk{false};
    bool reader_disk{false};
    bool versioned_shards{true};
    bool async_host_peer{false};
    bool allow_holder_restart{true};
    bool enable_retraction{true};
    std::int32_t kv_shards{1};
    std::int32_t holder_device_pages{14};
    std::int32_t holder_host_pages{14};
    std::int32_t reader_device_pages{16};
    std::int32_t reader_host_pages{18};
    std::int32_t disk_pages{33};
    std::int32_t rounds{140};
};

SchedulerConfig BuildNodeConfig(const std::string& name, Role role, std::uint64_t incarnation, bool hybrid, bool gds,
                                bool write_back, bool enable_disk, bool versioned_shards, bool deferred_decode_state,
                                std::int32_t kv_shards, std::int32_t device_pages, std::int32_t host_pages,
                                std::int32_t disk_pages, std::int32_t force_retraction_interval,
                                bool capacity_retraction) {
    SchedulerConfig cfg{};
    cfg.role = role;
    cfg.prefix_granularity = kP;
    cfg.device_allocator.total_pages = device_pages;
    cfg.host_allocator.total_pages = host_pages;
    cfg.disable_l2_cache = false;
    cfg.host_write_policy =
        write_back ? SchedulerConfig::HostWritePolicy::kWriteBack : SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.max_scheduled_tokens = 24;
    cfg.max_batch_size = 5;
    cfg.max_resident_requests = cfg.max_batch_size;
    cfg.decode_input_tokens = 1;
    cfg.overlap_schedule_depth = role == Role::kP ? 1 : 0;
    cfg.enable_mixed_prefill_decode = role == Role::kFused;
    cfg.prefix_cache_evict_policy = gds ? "gds" : "lru";
    if (gds) {
        cfg.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
    }

    const std::int32_t packing = std::max<std::int32_t>(2, kv_shards);
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = kP,
        .total_pages = (device_pages - 1) * packing + 1,
        .cache_blocks_per_lcm_block = packing,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
        .shard_count = kv_shards,
    });
    if (hybrid) {
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "sliding_attention",
            .block_granularity = kP,
            .total_pages = (device_pages - 1) * 2 + 1,
            .cache_blocks_per_lcm_block = 2,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 2 * kP,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "linear_attention",
            .block_granularity = 0,
            .total_pages = device_pages,
            .attn_kind = AttnKind::kState,
            .transfer_policy = CacheTransferPolicy::LatestSnapshot,
            .deferred_decode_state = deferred_decode_state,
        });
    }

    if (enable_disk) {
        cfg.disk_allocator.total_pages = disk_pages;
        const std::int32_t max_host_blocks = std::min<std::int32_t>(24, (host_pages - 1) * packing);
        cfg.disk_config = DiskConfig{
            .max_operations = 4,
            .max_blocks_per_operation = 24,
            .max_host_blocks = max_host_blocks,
            .max_write_host_blocks = std::max<std::int32_t>(4, max_host_blocks / 2),
            .max_queued_cleanings = 64,
            .min_prefetch_tokens = kP,
            .wait_timeout_us = 1000,
            .ready_timeout_us = 1200,
        };
        if (gds) {
            cfg.prefix_cache_gds_disk_block_costs.assign(cfg.cache_groups.size(), 1.0);
        }
    }

    const std::int64_t landing_budget = std::max<std::int64_t>(8, static_cast<std::int64_t>(host_pages - 1) * packing);
    cfg.peer_config = PeerConfig{
        .name = name,
        .incarnation = incarnation,
        .max_leases = 6,
        .lookup_timeout_us = kLookupTimeoutUs,
        .min_fetch_tokens = kP,
        .landing_tier = PeerLandingTier::kHost,
        .max_host_landing_bytes = landing_budget,
        .host_ready_timeout_us = kHostReadyTimeoutUs,
        .versioned_shards = versioned_shards,
        .host_block_bytes = std::vector<std::int64_t>(cfg.cache_groups.size(), 1),
        .host_rank_count = kv_shards,
    };

    SetTestSnapshotPool(cfg);
    if (role != Role::kP && !capacity_retraction && force_retraction_interval == 0) {
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 0;
    } else if (role != Role::kP && force_retraction_interval != 0) {
        cfg.snapshot_allocator.total_pages = std::max<std::int32_t>(12, device_pages);
        cfg.max_retracted_requests = 2;
        cfg.debug_force_retraction_interval = force_retraction_interval;
    }

    return WithNoStoreHold(WithHostPackingFromDevice(cfg));
}

struct TargetSlot {
    std::uint32_t group_id{0};
    std::int32_t block_id{0};
    CacheBlockLocation location{};
};

bool HostSlotsOverlap(const TargetSlot& a, const TargetSlot& b) {
    if (a.location.lcm_block_id != b.location.lcm_block_id) {
        return false;
    }
    return a.group_id != b.group_id || a.location.slot_index == b.location.slot_index;
}

struct ActiveTarget {
    enum class Stage : std::uint8_t { kPendingPin, kPinnedDma, kReadyToFinish, kFrozen };

    std::string request_id;
    PeerLeaseId lease;
    std::int32_t begin_tokens{0};
    std::int32_t end_tokens{0};
    std::vector<TargetSlot> slots;
    std::optional<PeerOffer> offer;
    Stage stage{Stage::kPendingPin};
    bool pin_succeeded{false};
    bool holder_restarted{false};
    std::uint64_t lookup_unfreeze_gen{0};
    std::int32_t due_round{0};
    std::int32_t retire_due_round{0};
};

struct PinnedSourcePage {
    std::uint32_t group_id{0};
    CacheTier tier{CacheTier::kDevice};
    std::int32_t block_id{0};
    CacheBlockLocation location{};
    CacheKey key{};
    std::uint64_t generation{0};
};

struct ActivePin {
    std::uint64_t holder_incarnation{0};
    PeerLeaseId lease;
    std::vector<PinnedSourcePage> pages;
};

struct NodeDriver {
    enum class AckKind : std::uint8_t {
        kWriteBack,
        kLoad,
        kSnapshot,
        kRestore,
        kDiskWrite,
        kDiskRead,
        kStateCommit,
    };

    struct Ack {
        std::int32_t due{0};
        std::uint64_t op_id{0};
        AckKind kind{AckKind::kWriteBack};
        std::vector<TargetSlot> host_dst_slots;
    };

    struct LiveRequest {
        std::vector<std::int32_t> prompt;
        bool bootstrapped{false};
        bool transferring{false};
        bool finished{false};
        std::int32_t max_new{1};
        std::vector<std::int32_t> out;
    };

    std::string label;
    SchedulerConfig config;
    std::unique_ptr<Scheduler> scheduler;
    bool has_disk{false};
    std::int32_t overlap_depth{0};
    std::int64_t peer_now_us{100};
    std::int64_t storage_now_us{100};
    std::int32_t next_id{0};
    std::int32_t next_token{10000};
    std::map<std::string, LiveRequest> live;
    std::set<std::string> stopping;
    std::deque<ExecutionPlan> pending;
    std::vector<Ack> acks;

    std::uint64_t aborts{0};
    std::uint64_t flushes{0};
    std::uint64_t disk_writes{0};
    std::uint64_t disk_reads{0};
    std::uint64_t state_commits{0};

    NodeDriver(std::string node_label, SchedulerConfig cfg)
        : label(std::move(node_label)),
          config(std::move(cfg)),
          scheduler(std::make_unique<Scheduler>(config)),
          has_disk(config.HasDiskCache()),
          overlap_depth(config.overlap_schedule_depth) {
        SyncInitialClocks();
    }

    void SyncInitialClocks() {
        ExecutionEvent init;
        init.With(cache::PeerTick{.now_us = peer_now_us});
        if (has_disk) {
            init.With(cache::StorageTick{
                .now_us = storage_now_us, .allow_forward = true, .allow_storage = true, .pressure = {0, 0, 0}});
        }
        scheduler->Advance(init);
    }

    void RecreateWithIncarnation(std::uint64_t new_incarnation) {
        config.peer_config->incarnation = new_incarnation;
        scheduler = std::make_unique<Scheduler>(config);
        live.clear();
        stopping.clear();
        pending.clear();
        acks.clear();
        SyncInitialClocks();
    }

    void TickClocks(std::int64_t peer_delta_us, std::int64_t storage_delta_us) {
        peer_now_us += peer_delta_us;
        ExecutionEvent tick;
        tick.With(cache::PeerTick{.now_us = peer_now_us});
        if (has_disk) {
            storage_now_us += storage_delta_us;
            tick.With(cache::StorageTick{
                .now_us = storage_now_us, .allow_forward = true, .allow_storage = true, .pressure = {0, 0, 0}});
        }
        scheduler->Advance(tick);
    }

    std::string SubmitPrompt(std::vector<std::int32_t> tokens, std::int32_t max_new, const std::string& peer_holder) {
        const auto max_prompt =
            static_cast<std::size_t>(std::max<std::int32_t>(1, scheduler->MaxSingleRequestTokens() - max_new - 1));
        if (tokens.size() > max_prompt) {
            tokens.resize(max_prompt);
        }
        const std::string id = label + "_r" + std::to_string(next_id++);
        RequestSpec spec{
            .request_id = id,
            .peer_holder = peer_holder,
            .tokens = tokens,
            .max_new_tokens = max_new,
        };
        live.emplace(id, LiveRequest{.prompt = std::move(tokens), .max_new = max_new});
        scheduler->SubmitRequests({std::move(spec)});
        return id;
    }

    void AssertNoInFlightHostWriteAlias(const TargetSlot& target_slot, std::int32_t round,
                                        std::uint64_t lease_id) const {
        for (const Ack& ack : acks) {
            if (ack.kind != AckKind::kWriteBack && ack.kind != AckKind::kDiskRead) {
                continue;
            }
            for (const TargetSlot& dst : ack.host_dst_slots) {
                if (HostSlotsOverlap(target_slot, dst)) {
                    const char* op_name = ack.kind == AckKind::kWriteBack ? "WriteBackBatch" : "DiskRead";
                    throw std::logic_error(
                        label + " round " + std::to_string(round) + ": Isolation violated — " + op_name + " op " +
                        std::to_string(ack.op_id) + " destination (" + std::to_string(dst.group_id) + ", " +
                        std::to_string(dst.block_id) + ", parent=" + std::to_string(dst.location.lcm_block_id) +
                        ", slot=" + std::to_string(dst.location.slot_index) + ") overlaps active/frozen peer target (" +
                        std::to_string(target_slot.group_id) + ", " + std::to_string(target_slot.block_id) +
                        ", parent=" + std::to_string(target_slot.location.lcm_block_id) + ", slot=" +
                        std::to_string(target_slot.location.slot_index) + ") of lease " + std::to_string(lease_id));
                }
            }
        }
    }

    void RecordPlanAcks(const ExecutionPlan& plan, std::int32_t round, std::mt19937& rng,
                        const std::map<std::uint64_t, ActiveTarget>* active_dma_targets) {
        auto rand_delay = [&](int lo, int hi_exclusive) {
            return std::uniform_int_distribution<int>(lo, hi_exclusive - 1)(rng);
        };
        const BlockPool* host_pool = SchedulerTestAccess::Coordinator(*scheduler).Store().HostPool();
        const auto resolve_host_slot = [&](std::uint32_t group_id, std::int32_t host_block_id) {
            if (host_pool == nullptr) {
                throw std::logic_error(label + " round " + std::to_string(round) +
                                       ": missing Host pool for Host write destination");
            }
            return TargetSlot{
                .group_id = group_id,
                .block_id = host_block_id,
                .location = LocationFromBlockId(*host_pool, group_id, host_block_id),
            };
        };
        const auto assert_no_dma_alias = [&](const TargetSlot& dst, const char* op_name) {
            if (active_dma_targets == nullptr) {
                return;
            }
            for (const auto& [lease_id, target] : *active_dma_targets) {
                for (const TargetSlot& slot : target.slots) {
                    if (HostSlotsOverlap(slot, dst)) {
                        throw std::logic_error(
                            label + " round " + std::to_string(round) + ": Isolation violated — " + op_name +
                            " destination (" + std::to_string(dst.group_id) + ", " + std::to_string(dst.block_id) +
                            ", parent=" + std::to_string(dst.location.lcm_block_id) +
                            ", slot=" + std::to_string(dst.location.slot_index) +
                            ") reused active/frozen peer target (" + std::to_string(slot.group_id) + ", " +
                            std::to_string(slot.block_id) + ", parent=" + std::to_string(slot.location.lcm_block_id) +
                            ", slot=" + std::to_string(slot.location.slot_index) + ") of lease " +
                            std::to_string(lease_id));
                    }
                }
            }
        };

        for (const Operation& operation : plan.Operations()) {
            const auto* cache_op = std::get_if<CacheOperation>(&operation);
            if (cache_op == nullptr) {
                continue;
            }
            if (const auto* wb = std::get_if<WriteBackBatch>(cache_op)) {
                for (std::size_t i = 0; i < wb->op_ids.size(); ++i) {
                    std::vector<TargetSlot> dst_slots;
                    dst_slots.reserve(wb->dst_pages[i].size());
                    for (std::size_t row = 0; row < wb->dst_pages[i].size(); ++row) {
                        const TargetSlot dst = resolve_host_slot(wb->group_ids[i][row], wb->dst_pages[i][row]);
                        assert_no_dma_alias(dst, "WriteBackBatch");
                        dst_slots.push_back(dst);
                    }
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = wb->op_ids[i],
                        .kind = AckKind::kWriteBack,
                        .host_dst_slots = std::move(dst_slots),
                    });
                }
            } else if (const auto* load = std::get_if<LoadBackBatch>(cache_op)) {
                for (const std::uint32_t op_id : load->op_ids) {
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = op_id,
                        .kind = AckKind::kLoad,
                    });
                }
            } else if (const auto* snap = std::get_if<SnapshotStoreBatch>(cache_op)) {
                for (const std::uint32_t op_id : snap->op_ids) {
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = op_id,
                        .kind = AckKind::kSnapshot,
                    });
                }
            } else if (const auto* restore = std::get_if<SnapshotRestoreBatch>(cache_op)) {
                for (const std::uint32_t op_id : restore->op_ids) {
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = op_id,
                        .kind = AckKind::kRestore,
                    });
                }
            } else if (const auto* disk = std::get_if<DiskOperation>(cache_op)) {
                if (disk->kind == DiskOpKind::kRead) {
                    std::vector<TargetSlot> dst_slots;
                    dst_slots.reserve(disk->host_blocks.size());
                    for (std::size_t i = 0; i < disk->host_blocks.size(); ++i) {
                        const TargetSlot dst = resolve_host_slot(disk->group_ids[i], disk->host_blocks[i]);
                        assert_no_dma_alias(dst, "DiskRead");
                        dst_slots.push_back(dst);
                    }
                    ++disk_reads;
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = disk->op_id,
                        .kind = AckKind::kDiskRead,
                        .host_dst_slots = std::move(dst_slots),
                    });
                } else {
                    ++disk_writes;
                    acks.push_back(Ack{
                        .due = round + rand_delay(0, 3),
                        .op_id = disk->op_id,
                        .kind = AckKind::kDiskWrite,
                    });
                }
            }
        }
        if (plan.state_commit_fence.has_value()) {
            ++state_commits;
            acks.push_back(Ack{
                .due = round + rand_delay(0, 3),
                .op_id = *plan.state_commit_fence,
                .kind = AckKind::kStateCommit,
            });
        }
    }

    void HandlePdPeers(const ExecutionPlan* plan, std::mt19937& rng, bool draining) {
        if (config.role == Role::kFused) {
            return;
        }
        auto uniform = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
        ExecutionEvent events;
        bool any = false;
        if (config.role == Role::kP) {
            if (plan != nullptr && plan->remote_decode.has_value()) {
                for (const std::string& id : plan->remote_decode->request_ids) {
                    if (const auto it = live.find(id); it != live.end()) {
                        it->second.transferring = true;
                    }
                }
            }
            for (auto& [id, state] : live) {
                if (!state.bootstrapped && (draining || uniform() < 0.75)) {
                    events.With(pd::BootstrappedEvent{id});
                    state.bootstrapped = true;
                    any = true;
                }
                if (state.transferring && (draining || uniform() < 0.6)) {
                    if (!draining && uniform() < 0.1) {
                        events.With(pd::FailedEvent{id});
                        stopping.insert(id);
                    } else {
                        events.With(pd::SucceededEvent{id});
                    }
                    state.transferring = false;
                    state.finished = true;
                    any = true;
                }
            }
        } else if (config.role == Role::kD) {
            if (plan != nullptr && plan->remote_prefill.has_value()) {
                for (const std::string& id : plan->remote_prefill->request_ids) {
                    if (const auto it = live.find(id); it != live.end()) {
                        it->second.transferring = true;
                    }
                }
            }
            for (auto& [id, state] : live) {
                if (!state.bootstrapped && (draining || uniform() < 0.75)) {
                    events.With(pd::BootstrappedEvent{id});
                    state.bootstrapped = true;
                    any = true;
                }
                if (!state.transferring || (!draining && uniform() >= 0.6)) {
                    continue;
                }
                state.transferring = false;
                any = true;
                if (!draining && uniform() < 0.1) {
                    events.With(pd::FailedEvent{id});
                    stopping.insert(id);
                    state.finished = true;
                    continue;
                }
                const std::int32_t token = ++next_token;
                events.With(pd::RemotePrefillDoneEvent{id, token});
                state.out.push_back(token);
                if (static_cast<std::int32_t>(state.out.size()) >= state.max_new) {
                    events.With(forward::Finish{.request_id = id});
                    state.finished = true;
                }
            }
        }
        for (auto it = stopping.begin(); it != stopping.end();) {
            if (draining || uniform() < 0.6) {
                events.With(pd::TransferStoppedEvent{*it});
                it = stopping.erase(it);
                any = true;
            } else {
                ++it;
            }
        }
        if (any) {
            scheduler->Advance(events);
        }
    }

    void LandForward(const ExecutionPlan& plan, std::mt19937& rng, bool draining) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr || batch->request_ids.empty()) {
            return;
        }
        auto uniform = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
        ExecutionEvent results;
        std::vector<std::string> finishes;
        for (std::size_t i = 0; i < batch->request_ids.size(); ++i) {
            const std::string& id = batch->request_ids[i];
            const bool mid_chunk = i < batch->NumExtends() &&
                                   batch->extend_prefix_lens[i] + batch->input_lengths[i] < batch->prefill_lengths[i];
            if (mid_chunk) {
                results.With(forward::ExtendResult{.request_id = id, .tokens = {}});
                continue;
            }
            const std::int32_t token = ++next_token;
            results.With(forward::ExtendResult{.request_id = id, .tokens = {token}});
            const auto state = live.find(id);
            if (config.role == Role::kP || state == live.end() || state->second.finished) {
                continue;
            }
            state->second.out.push_back(token);
            if (static_cast<std::int32_t>(state->second.out.size()) >= state->second.max_new ||
                (!draining && uniform() < 0.05)) {
                state->second.finished = true;
                finishes.push_back(id);
            } else if (i >= batch->NumExtends()) {
                results.With(
                    forward::UpdateReserveNumTokens{.request_id = id, .reserve_num_tokens_in_next_schedule_event = 1});
            }
        }
        for (const std::string& id : finishes) {
            if (!draining && uniform() < 0.1) {
                results.With(forward::Abort{.request_id = id});
            } else {
                results.With(forward::Finish{.request_id = id});
            }
        }
        scheduler->Advance(results);
    }

    void DrainPendingForwards(std::mt19937& rng, bool all, bool draining) {
        while (!pending.empty() && (all || static_cast<std::int32_t>(pending.size()) > overlap_depth)) {
            LandForward(pending.front(), rng, draining);
            pending.pop_front();
        }
    }

    void Acknowledge(std::int32_t round, std::mt19937& rng, bool everything) {
        std::vector<Ack> due;
        std::erase_if(acks, [&](const Ack& ack) {
            if (!everything && ack.due > round) {
                return false;
            }
            due.push_back(ack);
            return true;
        });
        std::ranges::shuffle(due, rng);
        auto uniform = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
        for (const Ack& ack : due) {
            const bool is_disk = ack.kind == AckKind::kDiskWrite || ack.kind == AckKind::kDiskRead;
            const int deliveries = !is_disk && ack.kind != AckKind::kStateCommit && uniform() < 0.05 ? 2 : 1;
            const bool disk_ok = !is_disk || everything || uniform() >= 0.1;
            for (int d = 0; d < deliveries; ++d) {
                ExecutionEvent event;
                switch (ack.kind) {
                    case AckKind::kWriteBack:
                        event.With(cache::WriteBackDone{.op_id = static_cast<std::uint32_t>(ack.op_id)});
                        break;
                    case AckKind::kLoad:
                        event.With(cache::LoadBackDone{.op_id = static_cast<std::uint32_t>(ack.op_id)});
                        break;
                    case AckKind::kSnapshot:
                        event.With(cache::SnapshotDone{.op_id = static_cast<std::uint32_t>(ack.op_id)});
                        break;
                    case AckKind::kRestore:
                        event.With(cache::RestoreDone{.op_id = static_cast<std::uint32_t>(ack.op_id)});
                        break;
                    case AckKind::kDiskWrite:
                    case AckKind::kDiskRead:
                        event.With(cache::DiskDone{.op_id = ack.op_id, .success = disk_ok});
                        break;
                    case AckKind::kStateCommit:
                        event.With(cache::StateCommitDone{.op_id = static_cast<std::uint32_t>(ack.op_id)});
                        break;
                }
                scheduler->Advance(event);
            }
        }
    }

    void AbortLive(std::string id) {
        const auto it = live.find(id);
        if (it == live.end()) {
            return;
        }
        const bool transfer_open = config.role == Role::kP || it->second.transferring;
        ExecutionEvent abort;
        abort.With(forward::Abort{.request_id = id});
        if (transfer_open) {
            abort.With(pd::FailedEvent{id});
        }
        scheduler->Advance(abort);
        live.erase(it);
        if (transfer_open) {
            stopping.insert(std::move(id));
        }
        ++aborts;
    }

    void Reap(std::vector<std::vector<std::int32_t>>& corpus, std::mt19937& rng) {
        for (auto it = live.begin(); it != live.end();) {
            if (scheduler->RequestTokenSize(it->first) == -1 && (it->second.finished || !it->second.transferring)) {
                if (it->second.finished && it->second.prompt.size() >= static_cast<std::size_t>(kP)) {
                    std::vector<std::int32_t> seq = it->second.prompt;
                    if (it->second.out.size() > 1) {
                        seq.insert(seq.end(), it->second.out.begin(), it->second.out.end() - 1);
                    }
                    if (corpus.size() < 24) {
                        corpus.push_back(std::move(seq));
                    } else {
                        const auto idx = std::uniform_int_distribution<std::size_t>(0, corpus.size() - 1)(rng);
                        corpus[idx] = std::move(seq);
                    }
                }
                it = live.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool IsIdle(const ExecutionPlan& plan) const {
        const ForwardBatch* batch = FindForwardBatch(plan);
        const bool has_cache_op = std::ranges::any_of(
            plan.Operations(), [](const Operation& op) { return std::holds_alternative<CacheOperation>(op); });
        return live.empty() && stopping.empty() && pending.empty() && acks.empty() &&
               (batch == nullptr || batch->request_ids.empty()) && !has_cache_op && !plan.remote_decode.has_value() &&
               !plan.remote_prefill.has_value() && plan.peer_fetches.empty() && !plan.state_commit_fence.has_value() &&
               !scheduler->StoragePending() && !scheduler->HasUnplannedWriteBacks() && scheduler->RetractedSize() == 0;
    }
};

struct PendingLookup {
    PeerLookupRequest request;
    std::uint64_t holder_incarnation{0};
    std::uint64_t issued_unfreeze_gen{0};
    std::int32_t answer_due_round{0};
    bool drop_answer{false};
};

struct PendingAsyncReserve {
    PeerLookupRequest request;
    PeerOffer offer;
    std::int32_t retries_left{4};
};

struct PeerDualLoop {
    std::mt19937 rng;
    PeerLoopKnobs knobs;
    bool write_back{false};
    std::uint64_t holder_incarnation{1};
    NodeDriver holder;
    NodeDriver reader;

    std::int32_t round{0};
    std::vector<std::vector<std::int32_t>> systems;
    std::vector<std::vector<std::int32_t>> holder_corpus;
    std::vector<std::vector<std::int32_t>> reader_corpus;

    std::vector<PendingLookup> pending_lookups;
    std::map<std::uint64_t, PeerOffer> answered_offers;
    std::vector<PendingAsyncReserve> pending_async_reserves;
    std::map<std::uint64_t, ActiveTarget> active_targets;
    std::map<std::uint64_t, ActivePin> active_pins;

    // Exercise counters proving non-vacuous coverage.
    std::uint64_t lookups_issued{0};
    std::uint64_t pin_successes{0};
    std::uint64_t pin_rejections{0};
    std::uint64_t device_pinned_pages{0};
    std::uint64_t host_pinned_pages{0};
    std::uint64_t disk_pinned_pages{0};
    std::uint64_t frozen_events{0};
    std::uint64_t post_unfreeze_recoveries{0};
    std::uint64_t holder_restarts{0};
    std::uint64_t landed_tokens{0};
    std::uint64_t unfreeze_generation{0};
    bool awaiting_post_freeze_recovery{false};

    int Rand(int lo, int hi_exclusive) { return std::uniform_int_distribution<int>(lo, hi_exclusive - 1)(rng); }
    double Uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

    static bool ResolveWriteBack(unsigned seed, const PeerLoopKnobs& knobs) {
        if (knobs.holder_disk || knobs.reader_disk) {
            return true;
        }
        if (knobs.write_back.has_value()) {
            return *knobs.write_back;
        }
        return (seed % 2) == 0;
    }

    PeerDualLoop(unsigned seed, PeerLoopKnobs loop_knobs)
        : rng(seed),
          knobs(std::move(loop_knobs)),
          write_back(ResolveWriteBack(seed, knobs)),
          holder("H", BuildNodeConfig("holder", knobs.holder_role, holder_incarnation, knobs.hybrid, knobs.gds,
                                      write_back, knobs.holder_disk, knobs.versioned_shards,
                                      /*deferred_decode_state=*/knobs.hybrid && ((seed / 2) % 2 == 0), knobs.kv_shards,
                                      knobs.holder_device_pages, knobs.holder_host_pages, knobs.disk_pages,
                                      /*force_retraction_interval=*/
                                      knobs.enable_retraction && ((seed / 4) % 2 == 0) ? 5 : 0,
                                      /*capacity_retraction=*/knobs.enable_retraction && ((seed / 4) % 2 == 1))),
          reader("R", BuildNodeConfig(
                          "reader", knobs.reader_role, /*incarnation=*/11, knobs.hybrid, knobs.gds, write_back,
                          knobs.reader_disk, knobs.versioned_shards,
                          /*deferred_decode_state=*/false, knobs.kv_shards, knobs.reader_device_pages,
                          knobs.reader_host_pages, knobs.disk_pages,
                          /*force_retraction_interval=*/
                          knobs.enable_retraction && knobs.reader_role == Role::kFused && (seed % 3 == 0) ? 6 : 0,
                          /*capacity_retraction=*/knobs.enable_retraction && knobs.reader_role == Role::kFused &&
                              (seed % 3 == 1))) {
        if (knobs.async_host_peer) {
            if (!reader.scheduler->EnableAsyncHostPeer()) {
                throw std::logic_error("failed to enable async host peer on reader");
            }
        }
        for (int i = 0; i < 4; ++i) {
            std::vector<std::int32_t> sys;
            const int len = Rand(2 * kP, 5 * kP + 1);
            for (int j = 0; j < len; ++j) {
                sys.push_back(Rand(2, 200));
            }
            systems.push_back(std::move(sys));
        }
    }

    // Invariant (a) Isolation: every in-flight or frozen peer target slot on
    // Reader stays occupied, bound to its group, and unindexed until DMA retires.
    void VerifyIsolation() const {
        const CacheStore& store = SchedulerTestAccess::Coordinator(*reader.scheduler).Store();
        const BlockPool* host_pool = store.HostPool();
        if (host_pool == nullptr) {
            throw std::logic_error("reader missing Host pool");
        }
        std::set<std::pair<std::uint32_t, std::int32_t>> seen_slots;
        std::size_t expected_frozen_targets = 0;
        std::size_t expected_frozen_blocks = 0;
        for (const auto& [lease_id, target] : active_targets) {
            if (target.stage == ActiveTarget::Stage::kFrozen) {
                ++expected_frozen_targets;
                expected_frozen_blocks += target.slots.size();
            }
            for (const TargetSlot& slot : target.slots) {
                reader.AssertNoInFlightHostWriteAlias(slot, round, lease_id);
                if (!seen_slots.emplace(slot.group_id, slot.block_id).second) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Isolation violated — duplicate active/frozen target slot (" +
                                           std::to_string(slot.group_id) + ", " + std::to_string(slot.block_id) + ")");
                }
                if (!host_pool->IsOccupied(slot.location)) {
                    throw std::logic_error(
                        "round " + std::to_string(round) +
                        ": Isolation violated — peer target slot freed before retirement (lease " +
                        std::to_string(lease_id) + ", rid=" + target.request_id +
                        ", stage=" + std::to_string(static_cast<int>(target.stage)) +
                        ", group=" + std::to_string(slot.group_id) + ", block=" + std::to_string(slot.block_id) +
                        ", landing_reqs=" + std::to_string(reader.scheduler->GetPeerStats().landing_requests) +
                        ", frozen_targets=" + std::to_string(reader.scheduler->GetPeerStats().frozen_targets) + ")");
                }
                if (host_pool->BoundGroup(slot.location.lcm_block_id) != slot.group_id) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Isolation violated — peer target parent rebound (lease " +
                                           std::to_string(lease_id) + ")");
                }
                if (store.Groups()[slot.group_id].Index().Contains(*host_pool, slot.location)) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Isolation violated — active/frozen peer target slot appeared in "
                                           "PrefixCacheIndex before retirement (lease " +
                                           std::to_string(lease_id) + ")");
                }
            }
        }
        const Scheduler::PeerStats stats = reader.scheduler->GetPeerStats();
        if (stats.frozen_targets != expected_frozen_targets || stats.frozen_blocks != expected_frozen_blocks) {
            throw std::logic_error(
                "round " + std::to_string(round) + ": Isolation violated — reader frozen target stats drifted (got " +
                std::to_string(stats.frozen_targets) + "/" + std::to_string(stats.frozen_blocks) + ", expected " +
                std::to_string(expected_frozen_targets) + "/" + std::to_string(expected_frozen_blocks) + ")");
        }
    }

    // Invariant (b) Integrity: every Holder source page (Device, Host, or Disk)
    // pinned by an active offer stays occupied, indexed under its exact key,
    // pinned, and keeps its exact CacheBlock generation (zero ABA) until Close.
    void VerifyIntegrity() const {
        const CacheStore& store = SchedulerTestAccess::Coordinator(*holder.scheduler).Store();
        std::size_t expected_leases = 0;
        std::size_t expected_blocks = 0;
        bool has_device_pin = false;
        for (const auto& [lease_id, pin] : active_pins) {
            if (pin.holder_incarnation != holder_incarnation) {
                continue;
            }
            ++expected_leases;
            expected_blocks += pin.pages.size();
            for (const PinnedSourcePage& page : pin.pages) {
                if (page.tier == CacheTier::kDevice) {
                    has_device_pin = true;
                }
                const BlockPool* pool = PoolForTier(store, page.tier);
                if (pool == nullptr) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Integrity violated — missing pool for pinned tier");
                }
                if (!pool->IsOccupied(page.location) || pool->BoundGroup(page.location.lcm_block_id) != page.group_id) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Integrity violated — pinned Holder source block evicted/unbound (lease " +
                                           std::to_string(lease_id) + ", tier " +
                                           std::to_string(static_cast<int>(page.tier)) + ")");
                }
                const PrefixCacheIndex& index = store.Groups()[page.group_id].Index();
                const std::optional<CacheKey> current_key = index.KeyOf(*pool, page.location);
                if (!current_key || *current_key != page.key) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Integrity violated — pinned Holder source block key changed/evicted "
                                           "(lease " +
                                           std::to_string(lease_id) + ")");
                }
                const CacheBlock* block = index.PeekBlock(*pool, page.key);
                if (block == nullptr || block->Location() != page.location || block->Generation() != page.generation) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Integrity violated — pinned Holder source block generation/location "
                                           "changed (ABA) (lease " +
                                           std::to_string(lease_id) + ")");
                }
                const auto snapshot = index.Inspect(*pool, page.key);
                if (!snapshot || !snapshot->pinned) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Integrity violated — pinned Holder source block no longer marked pinned "
                                           "(lease " +
                                           std::to_string(lease_id) + ")");
                }
            }
        }
        const Scheduler::PeerStats stats = holder.scheduler->GetPeerStats();
        if (stats.leases != expected_leases || stats.pinned_blocks != expected_blocks) {
            throw std::logic_error(
                "round " + std::to_string(round) + ": Integrity violated — Holder PeerStats drifted (got " +
                std::to_string(stats.leases) + "/" + std::to_string(stats.pinned_blocks) + ", expected " +
                std::to_string(expected_leases) + "/" + std::to_string(expected_blocks) + ")");
        }
        if (expected_leases > 0 && holder.scheduler->CanClearCache()) {
            throw std::logic_error("round " + std::to_string(round) +
                                   ": Integrity violated — Holder CanClearCache() returned true while offers pinned");
        }
        if (has_device_pin && holder.scheduler->CanClearL1Cache()) {
            throw std::logic_error("round " + std::to_string(round) +
                                   ": Integrity violated — Holder CanClearL1Cache() returned true while Device pinned");
        }
    }

    void CheckBothOracles() const {
        for (const NodeDriver* node : {&holder, &reader}) {
            const std::vector<std::string> violations = SchedulerInvariantViolations(*node->scheduler);
            for (const std::string& violation : violations) {
                const Scheduler::PeerStats ps = node->scheduler->GetPeerStats();
                throw std::logic_error(node->label + " round " + std::to_string(round) + ": " + violation +
                                       " (landing_reqs=" + std::to_string(ps.landing_requests) +
                                       ", frozen=" + std::to_string(ps.frozen_targets) +
                                       ", looking=" + std::to_string(ps.looking_requests) + ")");
            }
        }
    }

    bool HasFrozenTargets() const {
        return std::ranges::any_of(
            active_targets, [](const auto& entry) { return entry.second.stage == ActiveTarget::Stage::kFrozen; });
    }

    void RegisterStartedFetch(const PeerFetchOperation& fetch, std::optional<PeerOffer> offer) {
        if (HasFrozenTargets()) {
            throw std::logic_error("round " + std::to_string(round) +
                                   ": Finality violated — Reader started peer landing while frozen targets exist");
        }
        const CacheStore& store = SchedulerTestAccess::Coordinator(*reader.scheduler).Store();
        const BlockPool* host_pool = store.HostPool();
        std::vector<TargetSlot> slots;
        slots.reserve(fetch.destinations.size());
        for (const PeerPage& dest : fetch.destinations) {
            if (dest.tier != CacheTier::kHost) {
                throw std::logic_error("round " + std::to_string(round) + ": Reader peer destination is not kHost");
            }
            const TargetSlot slot{
                .group_id = dest.group_id,
                .block_id = dest.block_id,
                .location = LocationFromBlockId(*host_pool, dest.group_id, dest.block_id),
            };
            reader.AssertNoInFlightHostWriteAlias(slot, round, fetch.lease.id);
            slots.push_back(slot);
        }
        const std::uint64_t lookup_unfreeze_gen = offer ? offer->lookup_unfreeze_gen : 0;
        const bool defer_pin = Uniform() < 0.4;
        const auto [_, inserted] =
            active_targets.emplace(fetch.lease.id, ActiveTarget{
                                                       .request_id = fetch.request_id,
                                                       .lease = fetch.lease,
                                                       .begin_tokens = fetch.begin_tokens,
                                                       .end_tokens = fetch.end_tokens,
                                                       .slots = std::move(slots),
                                                       .offer = std::move(offer),
                                                       .stage = ActiveTarget::Stage::kPendingPin,
                                                       .lookup_unfreeze_gen = lookup_unfreeze_gen,
                                                       .due_round = round + (defer_pin ? 1 : 0),
                                                   });
        if (!inserted) {
            throw std::logic_error("round " + std::to_string(round) + ": duplicate active target lease id " +
                                   std::to_string(fetch.lease.id));
        }
        VerifyIsolation();
    }

    void RecordPinnedOffer(const PeerOffer& offer) {
        const CacheStore& store = SchedulerTestAccess::Coordinator(*holder.scheduler).Store();
        ActivePin pin{.holder_incarnation = holder_incarnation, .lease = offer.answer.lease};
        pin.pages.reserve(offer.answer.pages.size());
        for (const PeerPage& page : offer.answer.pages) {
            const BlockPool* pool = PoolForTier(store, page.tier);
            if (pool == nullptr) {
                throw std::logic_error("pinned page references missing tier pool");
            }
            const CacheBlockLocation loc = LocationFromBlockId(*pool, page.group_id, page.block_id);
            const PrefixCacheIndex& index = store.Groups()[page.group_id].Index();
            const std::optional<CacheKey> key = index.KeyOf(*pool, loc);
            if (!key) {
                throw std::logic_error("pinned Holder source block has no index key at pin time");
            }
            const CacheBlock* block = index.PeekBlock(*pool, *key);
            if (block == nullptr || block->Location() != loc) {
                throw std::logic_error("pinned Holder source block missing in PeekBlock at pin time");
            }
            if (page.tier == CacheTier::kDisk && block->Generation() != page.slot_gen) {
                throw std::logic_error("pinned Holder Disk block generation disagrees with PeerPage::slot_gen");
            }
            pin.pages.push_back(PinnedSourcePage{
                .group_id = page.group_id,
                .tier = page.tier,
                .block_id = page.block_id,
                .location = loc,
                .key = *key,
                .generation = block->Generation(),
            });
            switch (page.tier) {
                case CacheTier::kDevice:
                    ++device_pinned_pages;
                    break;
                case CacheTier::kHost:
                    ++host_pinned_pages;
                    break;
                case CacheTier::kDisk:
                    ++disk_pinned_pages;
                    break;
            }
        }
        active_pins.emplace(offer.answer.lease.id, std::move(pin));
        ++pin_successes;
    }

    void CollectReaderLookups(bool draining) {
        const std::vector<PeerLookupRequest> lookups = reader.scheduler->TakePeerLookups();
        if (!lookups.empty() && HasFrozenTargets()) {
            throw std::logic_error("round " + std::to_string(round) +
                                   ": Finality violated — Reader emitted PeerLookupRequest while frozen targets exist");
        }
        const bool protocol_clock = knobs.versioned_shards || knobs.async_host_peer;
        for (const PeerLookupRequest& req : lookups) {
            ++lookups_issued;
            if (draining) {
                ExecutionEvent miss;
                miss.With(cache::PeerLookupAnswered{.lease = req.lease, .num_tokens = 0});
                reader.scheduler->Advance(miss);
                continue;
            }
            const bool drop = !protocol_clock && Uniform() < 0.12;
            pending_lookups.push_back(PendingLookup{
                .request = req,
                .holder_incarnation = holder_incarnation,
                .issued_unfreeze_gen = unfreeze_generation,
                .answer_due_round = round + Rand(0, 3),
                .drop_answer = drop,
            });
        }
    }

    void RelayLookups(bool draining) {
        std::vector<PendingLookup> ready;
        std::erase_if(pending_lookups, [&](const PendingLookup& item) {
            if (!draining && item.answer_due_round > round) {
                return false;
            }
            ready.push_back(item);
            return true;
        });

        for (const PendingLookup& item : ready) {
            if (item.drop_answer && !draining) {
                // Intentionally unanswered on legacy clock so PeerTick expires it.
                continue;
            }
            if (draining || item.holder_incarnation != holder_incarnation) {
                ExecutionEvent miss;
                miss.With(cache::PeerLookupAnswered{.lease = item.request.lease, .num_tokens = 0});
                reader.scheduler->Advance(miss);
                continue;
            }
            PeerOffer offer = MakePeerOffer(*holder.scheduler, item.request, active_pins.size(),
                                            /*include_disk=*/knobs.holder_disk, holder_incarnation);
            offer.lookup_unfreeze_gen = item.issued_unfreeze_gen;
            const bool synthetic_miss = Uniform() < 0.05;
            const std::int32_t answered_tokens = synthetic_miss ? 0 : offer.answer.num_tokens;
            ExecutionEvent answered;
            answered.With(cache::PeerLookupAnswered{.lease = item.request.lease, .num_tokens = answered_tokens});
            reader.scheduler->Advance(answered);
            if (answered_tokens <= 0) {
                continue;
            }
            if (knobs.async_host_peer) {
                pending_async_reserves.push_back(PendingAsyncReserve{
                    .request = item.request,
                    .offer = std::move(offer),
                    .retries_left = 4,
                });
            } else {
                answered_offers.insert_or_assign(item.request.lease.id, std::move(offer));
            }
        }
    }

    void ProcessAsyncReserves(bool draining) {
        if (!knobs.async_host_peer) {
            return;
        }
        std::vector<PendingAsyncReserve> remaining;
        for (PendingAsyncReserve& item : pending_async_reserves) {
            const PeerLeaseId lease = item.request.lease;
            if (HasFrozenTargets()) {
                bool retry = true;
                const auto blocked = reader.scheduler->ReservePeerHost(lease, item.offer.answer.num_tokens, retry);
                if (blocked.has_value()) {
                    throw std::logic_error("round " + std::to_string(round) +
                                           ": Finality violated — ReservePeerHost succeeded while frozen");
                }
                ExecutionEvent miss;
                miss.With(cache::PeerLookupAnswered{.lease = lease, .num_tokens = 0});
                reader.scheduler->Advance(miss);
                continue;
            }
            if (draining || item.offer.holder_incarnation != holder_incarnation) {
                ExecutionEvent miss;
                miss.With(cache::PeerLookupAnswered{.lease = lease, .num_tokens = 0});
                reader.scheduler->Advance(miss);
                continue;
            }
            bool retry = false;
            auto fetch = reader.scheduler->ReservePeerHost(lease, item.offer.answer.num_tokens, retry);
            if (fetch.has_value()) {
                RegisterStartedFetch(*fetch, std::move(item.offer));
                continue;
            }
            if (retry && item.retries_left > 0) {
                --item.retries_left;
                remaining.push_back(std::move(item));
                continue;
            }
            ExecutionEvent miss;
            miss.With(cache::PeerLookupAnswered{.lease = lease, .num_tokens = 0});
            reader.scheduler->Advance(miss);
        }
        pending_async_reserves = std::move(remaining);
    }

    void AdvanceActiveTargets(bool draining) {
        const bool had_frozen = HasFrozenTargets();
        for (auto it = active_targets.begin(); it != active_targets.end();) {
            const std::uint64_t lease_id = it->first;
            ActiveTarget& target = it->second;
            if (target.stage == ActiveTarget::Stage::kPendingPin) {
                if (!draining && target.due_round > round) {
                    ++it;
                    continue;
                }
                const bool can_pin =
                    !draining && target.offer.has_value() && target.offer->holder_incarnation == holder_incarnation &&
                    target.offer->answer.num_tokens == target.end_tokens && !target.offer->answer.pages.empty();
                if (can_pin && holder.scheduler->PinPeerOffer(target.offer->checkpoint, target.offer->answer,
                                                              holder.peer_now_us)) {
                    // Duplicate PIN on the exact same active lease must fail without modifying state.
                    if (holder.scheduler->PinPeerOffer(target.offer->checkpoint, target.offer->answer,
                                                       holder.peer_now_us)) {
                        throw std::logic_error("round " + std::to_string(round) +
                                               ": Integrity violated — duplicate PinPeerOffer succeeded");
                    }
                    RecordPinnedOffer(*target.offer);
                    target.pin_succeeded = true;
                    target.stage = ActiveTarget::Stage::kPinnedDma;
                    target.due_round = round + Rand(0, 3);
                } else {
                    if (can_pin) {
                        ++pin_rejections;
                    }
                    target.pin_succeeded = false;
                    target.stage = ActiveTarget::Stage::kReadyToFinish;
                    target.due_round = round;
                }
            }

            if (target.stage == ActiveTarget::Stage::kPinnedDma) {
                if (!draining && target.due_round > round) {
                    ++it;
                    continue;
                }
                if (const auto pin_it = active_pins.find(lease_id); pin_it != active_pins.end()) {
                    VerifyIntegrity();
                    if (pin_it->second.holder_incarnation == holder_incarnation) {
                        if (!holder.scheduler->ClosePeerOffer(target.lease, holder.peer_now_us)) {
                            throw std::logic_error("Holder ClosePeerOffer returned false");
                        }
                        if (!draining && Uniform() < 0.2) {
                            // Duplicate close must be an idempotent no-op.
                            if (!holder.scheduler->ClosePeerOffer(target.lease, holder.peer_now_us)) {
                                throw std::logic_error("duplicate ClosePeerOffer returned false");
                            }
                        }
                    }
                    active_pins.erase(pin_it);
                }
                target.stage = ActiveTarget::Stage::kReadyToFinish;
            }

            if (target.stage == ActiveTarget::Stage::kReadyToFinish) {
                const bool force_freeze_for_coverage =
                    knobs.versioned_shards && !draining && frozen_events == 0 && round >= knobs.rounds / 3;
                const bool should_freeze =
                    knobs.versioned_shards && !draining &&
                    (force_freeze_for_coverage || (target.holder_restarted && Uniform() < 0.5) || Uniform() < 0.14);
                if (should_freeze) {
                    // Verify malformed completions (wrong lease / non-zero tokens on freeze) are ignored.
                    PeerLeaseId wrong_lease = target.lease;
                    wrong_lease.id += 900000;
                    ExecutionEvent bad_events;
                    bad_events.With(cache::PeerFetchDone{
                        .request_id = target.request_id, .num_tokens = 0, .lease = wrong_lease, .frozen = false});
                    bad_events.With(cache::PeerFetchDone{.request_id = target.request_id,
                                                         .num_tokens = target.end_tokens,
                                                         .lease = target.lease,
                                                         .frozen = true});
                    reader.scheduler->Advance(bad_events);
                    VerifyIsolation();

                    ExecutionEvent freeze;
                    freeze.With(cache::PeerFetchDone{
                        .request_id = target.request_id, .num_tokens = 0, .lease = target.lease, .frozen = true});
                    reader.scheduler->Advance(freeze);
                    target.stage = ActiveTarget::Stage::kFrozen;
                    target.retire_due_round = round + Rand(1, 5);
                    ++frozen_events;
                    ++it;
                    continue;
                }

                const bool succeed =
                    target.pin_succeeded && !target.holder_restarted && (draining || Uniform() >= 0.12);
                const std::int32_t confirmed = succeed ? target.end_tokens : 0;
                const std::uint64_t target_lookup_unfreeze_gen = target.lookup_unfreeze_gen;
                const bool request_alive_before = reader.live.contains(target.request_id) &&
                                                  reader.scheduler->RequestTokenSize(target.request_id) >= 0;
                const Scheduler::PeerStats before_stats = reader.scheduler->GetPeerStats();
                ExecutionEvent done;
                done.With(cache::PeerFetchDone{
                    .request_id = target.request_id, .num_tokens = confirmed, .lease = target.lease, .frozen = false});
                reader.scheduler->Advance(done);
                const Scheduler::PeerStats after_stats = reader.scheduler->GetPeerStats();
                const std::uint64_t delta_landed = after_stats.landed_tokens - before_stats.landed_tokens;
                const bool accepted = succeed && request_alive_before && delta_landed > 0 &&
                                      after_stats.unused_host_landings == before_stats.unused_host_landings &&
                                      after_stats.failed_landings == before_stats.failed_landings &&
                                      after_stats.landing_requests == before_stats.landing_requests;
                it = active_targets.erase(it);
                if (accepted) {
                    landed_tokens += delta_landed;
                    if (awaiting_post_freeze_recovery && !HasFrozenTargets() &&
                        target_lookup_unfreeze_gen == unfreeze_generation) {
                        ++post_unfreeze_recoveries;
                        awaiting_post_freeze_recovery = false;
                    }
                }
                continue;
            }

            if (target.stage == ActiveTarget::Stage::kFrozen) {
                if (!draining && target.retire_due_round > round) {
                    if (Uniform() < 0.35) {
                        // Spurious retirement for an unrelated lease must never unfreeze this target.
                        PeerLeaseId unrelated = target.lease;
                        unrelated.id += 700000;
                        ExecutionEvent bogus;
                        bogus.With(cache::PeerTargetRetired{.lease = unrelated});
                        reader.scheduler->Advance(bogus);
                    }
                    ++it;
                    continue;
                }
                ExecutionEvent retire;
                retire.With(cache::PeerTargetRetired{.lease = target.lease});
                reader.scheduler->Advance(retire);
                if (!draining && Uniform() < 0.25) {
                    // Duplicate retirement must be idempotent.
                    reader.scheduler->Advance(retire);
                }
                it = active_targets.erase(it);
                continue;
            }
            ++it;
        }
        if (had_frozen && !HasFrozenTargets()) {
            const Scheduler::PeerStats stats = reader.scheduler->GetPeerStats();
            if (stats.frozen_targets != 0 || stats.frozen_blocks != 0) {
                throw std::logic_error("round " + std::to_string(round) +
                                       ": Finality violated — Reader retained frozen targets after all retired");
            }
            ++unfreeze_generation;
            awaiting_post_freeze_recovery = true;
        }
    }

    void RestartHolder() {
        VerifyIntegrity();
        CheckBothOracles();

        ++holder_incarnation;
        ++holder_restarts;
        holder.RecreateWithIncarnation(holder_incarnation);

        // Old incarnation's pins died with the old Holder process; sending stale
        // ClosePeerOffer messages to the new Holder must be safe no-ops.
        std::vector<PeerLeaseId> stale_leases;
        for (const auto& [lease_id, pin] : active_pins) {
            stale_leases.push_back(pin.lease);
        }
        active_pins.clear();
        for (const PeerLeaseId& lease : stale_leases) {
            if (!holder.scheduler->ClosePeerOffer(lease, holder.peer_now_us)) {
                throw std::logic_error("restarted Holder rejected stale ClosePeerOffer");
            }
        }
        if (holder.scheduler->GetPeerStats().leases != 0 || holder.scheduler->GetPeerStats().pinned_blocks != 0) {
            throw std::logic_error("restarted Holder reported non-zero leases");
        }
        // Any in-flight target tied to the dead Holder must fail or freeze (0 reused tokens),
        // and an unpinned stale offer cannot pin on the freshly restarted empty Holder.
        for (auto& [lease_id, target] : active_targets) {
            if (target.stage == ActiveTarget::Stage::kPendingPin && target.offer.has_value() &&
                holder.scheduler->PinPeerOffer(target.offer->checkpoint, target.offer->answer, holder.peer_now_us)) {
                throw std::logic_error("restarted Holder accepted stale PinPeerOffer from prior incarnation");
            }
            if (target.stage == ActiveTarget::Stage::kPendingPin || target.stage == ActiveTarget::Stage::kPinnedDma) {
                target.holder_restarted = true;
                target.pin_succeeded = false;
                target.stage = ActiveTarget::Stage::kReadyToFinish;
                target.due_round = round;
            }
        }
    }

    std::vector<std::int32_t> DrawHolderPrompt() {
        std::vector<std::int32_t> prompt;
        const double draw = Uniform();
        if (draw < 0.55) {
            prompt = systems[static_cast<std::size_t>(Rand(0, static_cast<int>(systems.size())))];
            const int extra = Rand(kP, 3 * kP + 1);
            for (int i = 0; i < extra; ++i) {
                prompt.push_back(Rand(201, 600));
            }
        } else if (draw < 0.8 && !holder_corpus.empty()) {
            prompt = holder_corpus[static_cast<std::size_t>(Rand(0, static_cast<int>(holder_corpus.size())))];
            const int extra = Rand(1, 2 * kP + 1);
            for (int i = 0; i < extra; ++i) {
                prompt.push_back(Rand(201, 600));
            }
        } else {
            // Fresh disjoint prompt to drive Device/Host/Disk eviction pressure.
            const int len = Rand(2 * kP, 5 * kP + 1);
            for (int i = 0; i < len; ++i) {
                prompt.push_back(Rand(1000, 9000));
            }
        }
        return prompt;
    }

    std::vector<std::int32_t> DrawReaderPrompt() {
        std::vector<std::int32_t> prompt;
        const double draw = Uniform();
        if (draw < 0.65 && !holder_corpus.empty()) {
            prompt = holder_corpus[static_cast<std::size_t>(Rand(0, static_cast<int>(holder_corpus.size())))];
            const int extra = Rand(1, 2 * kP + 1);
            for (int i = 0; i < extra; ++i) {
                prompt.push_back(Rand(601, 999));
            }
        } else if (draw < 0.85) {
            prompt = systems[static_cast<std::size_t>(Rand(0, static_cast<int>(systems.size())))];
            const int extra = Rand(kP, 3 * kP + 1);
            for (int i = 0; i < extra; ++i) {
                prompt.push_back(Rand(601, 999));
            }
        } else if (!reader_corpus.empty()) {
            prompt = reader_corpus[static_cast<std::size_t>(Rand(0, static_cast<int>(reader_corpus.size())))];
            prompt.push_back(Rand(601, 999));
        } else {
            const int len = Rand(2 * kP, 4 * kP + 1);
            for (int i = 0; i < len; ++i) {
                prompt.push_back(Rand(1000, 9000));
            }
        }
        return prompt;
    }

    void MaybeFlushNode(NodeDriver& node) {
        const double draw = Uniform();
        if (draw >= 0.06) {
            return;
        }
        const bool l1_only = draw < 0.035;
        if (!l1_only && Uniform() < 0.35 && node.scheduler->CanPrepareStorageClear() &&
            !node.scheduler->StorageProgressPending()) {
            node.scheduler->CancelStorageForClear();
        }
        const bool can_clear = l1_only ? node.scheduler->CanClearL1Cache() : node.scheduler->CanClearCache();
        const bool cleared = l1_only ? node.scheduler->ClearL1Cache() : node.scheduler->ClearCache();
        if (can_clear != cleared) {
            throw std::logic_error(node.label + " round " + std::to_string(round) +
                                   ": flush preflight disagreed with Clear call");
        }
        if (cleared) {
            ++node.flushes;
        }
        VerifyIsolation();
        VerifyIntegrity();
        CheckBothOracles();
    }

    void StepHolder(bool draining) {
        holder.TickClocks(/*peer_delta_us=*/draining ? 150 : Rand(50, 200),
                          /*storage_delta_us=*/draining ? 300 : Rand(100, 350));
        holder.HandlePdPeers(nullptr, rng, draining);
        ExecutionPlan plan =
            holder.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
        holder.RecordPlanAcks(plan, round, rng, /*active_dma_targets=*/nullptr);
        holder.HandlePdPeers(&plan, rng, draining);
        holder.pending.push_back(std::move(plan));
        if (!draining && !holder.live.empty() && Uniform() < 0.04) {
            auto it = holder.live.begin();
            std::advance(it, Rand(0, static_cast<int>(holder.live.size())));
            if (!it->second.finished) {
                holder.AbortLive(it->first);
            }
        }
        holder.DrainPendingForwards(rng, /*all=*/draining || Uniform() < 0.25, draining);
        holder.Reap(holder_corpus, rng);
        holder.Acknowledge(round, rng, /*everything=*/draining);
    }

    void StepReader(bool draining) {
        reader.TickClocks(/*peer_delta_us=*/draining ? 150 : Rand(50, 220),
                          /*storage_delta_us=*/draining ? 300 : Rand(100, 350));
        reader.HandlePdPeers(nullptr, rng, draining);

        if (!draining && Uniform() < 0.2) {
            const ExecutionPlan prefetch_plan = reader.scheduler->PreparePrefetch();
            reader.RecordPlanAcks(prefetch_plan, round, rng, &active_targets);
            CollectReaderLookups(/*draining=*/false);
            for (const PeerFetchOperation& fetch : prefetch_plan.peer_fetches) {
                std::optional<PeerOffer> offer;
                if (const auto it = answered_offers.find(fetch.lease.id); it != answered_offers.end()) {
                    offer = std::move(it->second);
                    answered_offers.erase(it);
                }
                RegisterStartedFetch(fetch, std::move(offer));
            }
        }

        ExecutionPlan plan =
            reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
        reader.RecordPlanAcks(plan, round, rng, &active_targets);
        CollectReaderLookups(draining);
        for (const PeerFetchOperation& fetch : plan.peer_fetches) {
            std::optional<PeerOffer> offer;
            if (const auto it = answered_offers.find(fetch.lease.id); it != answered_offers.end()) {
                offer = std::move(it->second);
                answered_offers.erase(it);
            }
            RegisterStartedFetch(fetch, std::move(offer));
        }

        reader.HandlePdPeers(&plan, rng, draining);
        reader.pending.push_back(std::move(plan));
        if (!draining && !reader.live.empty() && Uniform() < 0.06) {
            auto it = reader.live.begin();
            std::advance(it, Rand(0, static_cast<int>(reader.live.size())));
            if (!it->second.finished) {
                reader.AbortLive(it->first);
            }
        }
        reader.DrainPendingForwards(rng, /*all=*/draining || Uniform() < 0.25, draining);
        reader.Reap(reader_corpus, rng);
        reader.Acknowledge(round, rng, /*everything=*/draining);
    }

    // Guarantees Finality (NoPermanentFreeze) is proven actively for the latest
    // freeze episode: after the last frozen target retires, require either
    // verified main-loop evidence (a fresh lookup issued after retirement plus
    // a confirmed, accepted reader landing for that request) or this bounded
    // probe confirming its own fresh lookup and accepted Host landing.
    void VerifyPostFreezeRecovery() {
        if (!knobs.versioned_shards || frozen_events == 0) {
            return;
        }
        if (!HasFrozenTargets() && !awaiting_post_freeze_recovery) {
            return;
        }
        // First retire any still-frozen or in-flight targets cleanly.
        for (int step = 0; step < 20 && !active_targets.empty(); ++step) {
            ++round;
            AdvanceActiveTargets(/*draining=*/true);
            VerifyIsolation();
            VerifyIntegrity();
        }
        if (HasFrozenTargets()) {
            throw std::logic_error("Finality violated — frozen targets did not retire");
        }
        // Clear pending lookups/reserves and drain both Holder and Reader before
        // warming the probe prefix so leftover Host/Disk/batch pressure cannot
        // starve or evict the recovery probe.
        RelayLookups(/*draining=*/true);
        ProcessAsyncReserves(/*draining=*/true);
        answered_offers.clear();
        const auto holder_needs_drain = [&] {
            return !holder.live.empty() || !holder.stopping.empty() || !holder.pending.empty() ||
                   !holder.acks.empty() || holder.scheduler->StoragePending() ||
                   holder.scheduler->HasUnplannedWriteBacks();
        };
        for (int step = 0; step < kMaxDrainRounds && holder_needs_drain(); ++step) {
            ++round;
            StepHolder(/*draining=*/true);
        }
        if (holder_needs_drain()) {
            throw std::logic_error(
                "Finality recovery setup failed: Holder did not drain within " + std::to_string(kMaxDrainRounds) +
                " rounds (live=" + std::to_string(holder.live.size()) +
                ", stopping=" + std::to_string(holder.stopping.size()) +
                ", pending=" + std::to_string(holder.pending.size()) + ", acks=" + std::to_string(holder.acks.size()) +
                ", storage_pending=" + std::to_string(holder.scheduler->StoragePending() ? 1 : 0) +
                ", unplanned_wb=" + std::to_string(holder.scheduler->HasUnplannedWriteBacks() ? 1 : 0) + ")");
        }
        const auto reader_needs_drain = [&] {
            return !reader.live.empty() || !reader.stopping.empty() || !reader.pending.empty() ||
                   !reader.acks.empty() || !pending_lookups.empty() || !pending_async_reserves.empty() ||
                   !active_targets.empty() || reader.scheduler->StoragePending() ||
                   reader.scheduler->HasUnplannedWriteBacks();
        };
        for (int step = 0; step < kMaxDrainRounds && reader_needs_drain(); ++step) {
            ++round;
            RelayLookups(/*draining=*/true);
            ProcessAsyncReserves(/*draining=*/true);
            AdvanceActiveTargets(/*draining=*/true);
            StepReader(/*draining=*/true);
            VerifyIsolation();
            VerifyIntegrity();
        }
        if (reader_needs_drain()) {
            throw std::logic_error(
                "Finality recovery setup failed: Reader did not drain within " + std::to_string(kMaxDrainRounds) +
                " rounds (live=" + std::to_string(reader.live.size()) +
                ", stopping=" + std::to_string(reader.stopping.size()) +
                ", pending=" + std::to_string(reader.pending.size()) + ", acks=" + std::to_string(reader.acks.size()) +
                ", pending_lookups=" + std::to_string(pending_lookups.size()) +
                ", pending_async_reserves=" + std::to_string(pending_async_reserves.size()) +
                ", active_targets=" + std::to_string(active_targets.size()) +
                ", storage_pending=" + std::to_string(reader.scheduler->StoragePending() ? 1 : 0) +
                ", unplanned_wb=" + std::to_string(reader.scheduler->HasUnplannedWriteBacks() ? 1 : 0) + ")");
        }
        answered_offers.clear();
        // Check invariants before ClearCache erases CheckpointTree nodes so any
        // leaked recovery metadata holds are caught on the drained state.
        CheckBothOracles();
        if (!reader.scheduler->CanClearCache() || !reader.scheduler->ClearCache()) {
            throw std::logic_error("Finality recovery setup failed: drained Reader refused ClearCache");
        }
        // Warm a fresh disjoint prefix on Holder (no random aborts or flushes).
        const std::vector<std::int32_t> probe_prefix = MakeAlignedTokens(3, kP, 500000 + round * 20);
        const std::string warm_id = holder.SubmitPrompt(probe_prefix, /*max_new=*/1, /*peer_holder=*/"");
        for (int step = 0; step < 20 && (holder.live.contains(warm_id) || !holder.acks.empty()); ++step) {
            ++round;
            StepHolder(/*draining=*/true);
        }
        if (holder.live.contains(warm_id)) {
            throw std::logic_error("Finality recovery setup failed: Holder warm prompt did not finish");
        }
        holder.Acknowledge(round, rng, /*everything=*/true);

        std::vector<std::int32_t> probe_prompt = probe_prefix;
        probe_prompt.insert(probe_prompt.end(), {99101, 99102});
        const std::vector<std::string> probe_hashes = reader.scheduler->PrefixHashesForTokens(probe_prompt);
        const std::string probe_id = reader.SubmitPrompt(probe_prompt, /*max_new=*/1, /*peer_holder=*/"holder");
        bool probe_lookup_seen = false;
        bool probe_landing_accepted = false;

        for (int step = 0; step < kMaxRecoveryRounds && !probe_landing_accepted; ++step) {
            ++round;
            reader.TickClocks(/*peer_delta_us=*/100, /*storage_delta_us=*/200);
            reader.HandlePdPeers(nullptr, rng, /*draining=*/true);
            ExecutionPlan plan =
                reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            reader.RecordPlanAcks(plan, round, rng, &active_targets);
            const std::vector<PeerLookupRequest> lookups = reader.scheduler->TakePeerLookups();
            if (!lookups.empty() && HasFrozenTargets()) {
                throw std::logic_error("Finality violated — Reader emitted lookup while frozen");
            }
            for (const PeerLookupRequest& req : lookups) {
                ++lookups_issued;
                if (req.request_id != probe_id) {
                    ExecutionEvent miss;
                    miss.With(cache::PeerLookupAnswered{.lease = req.lease, .num_tokens = 0});
                    reader.scheduler->Advance(miss);
                    continue;
                }
                probe_lookup_seen = true;
                PeerOffer offer = MakePeerOffer(*holder.scheduler, req, active_pins.size(),
                                                /*include_disk=*/knobs.holder_disk, holder_incarnation);
                offer.lookup_unfreeze_gen = unfreeze_generation;
                ExecutionEvent ans;
                ans.With(cache::PeerLookupAnswered{.lease = req.lease, .num_tokens = offer.answer.num_tokens});
                reader.scheduler->Advance(ans);
                if (offer.answer.num_tokens > 0) {
                    if (knobs.async_host_peer) {
                        pending_async_reserves.push_back(PendingAsyncReserve{
                            .request = req, .offer = std::move(offer), .retries_left = kMaxRecoveryRounds});
                    } else {
                        answered_offers.insert_or_assign(req.lease.id, std::move(offer));
                    }
                }
            }
            for (const PeerFetchOperation& fetch : plan.peer_fetches) {
                std::optional<PeerOffer> offer;
                if (const auto it = answered_offers.find(fetch.lease.id); it != answered_offers.end()) {
                    offer = std::move(it->second);
                    answered_offers.erase(it);
                }
                RegisterStartedFetch(fetch, std::move(offer));
            }
            reader.HandlePdPeers(&plan, rng, /*draining=*/true);
            reader.pending.push_back(std::move(plan));
            reader.DrainPendingForwards(rng, /*all=*/true, /*draining=*/true);
            reader.Reap(reader_corpus, rng);
            reader.Acknowledge(round, rng, /*everything=*/true);

            ProcessAsyncReserves(/*draining=*/false);

            for (auto it = active_targets.begin(); it != active_targets.end();) {
                const std::uint64_t lease_id = it->first;
                ActiveTarget& target = it->second;
                if (target.stage == ActiveTarget::Stage::kPendingPin) {
                    if (target.offer.has_value() && target.offer->holder_incarnation == holder_incarnation &&
                        holder.scheduler->PinPeerOffer(target.offer->checkpoint, target.offer->answer,
                                                       holder.peer_now_us)) {
                        RecordPinnedOffer(*target.offer);
                        target.pin_succeeded = true;
                        target.stage = ActiveTarget::Stage::kPinnedDma;
                    } else {
                        target.stage = ActiveTarget::Stage::kReadyToFinish;
                    }
                }
                if (target.stage == ActiveTarget::Stage::kPinnedDma) {
                    VerifyIntegrity();
                    if (!holder.scheduler->ClosePeerOffer(target.lease, holder.peer_now_us)) {
                        throw std::logic_error("Holder ClosePeerOffer returned false during recovery probe");
                    }
                    active_pins.erase(lease_id);
                    target.stage = ActiveTarget::Stage::kReadyToFinish;
                }
                if (target.stage == ActiveTarget::Stage::kReadyToFinish) {
                    const std::int32_t confirmed = target.pin_succeeded ? target.end_tokens : 0;
                    const bool request_alive_before = reader.live.contains(target.request_id) &&
                                                      reader.scheduler->RequestTokenSize(target.request_id) >= 0;
                    const Scheduler::PeerStats before_stats = reader.scheduler->GetPeerStats();
                    ExecutionEvent done;
                    done.With(cache::PeerFetchDone{.request_id = target.request_id,
                                                   .num_tokens = confirmed,
                                                   .lease = target.lease,
                                                   .frozen = false});
                    reader.scheduler->Advance(done);
                    const Scheduler::PeerStats after_stats = reader.scheduler->GetPeerStats();
                    const std::uint64_t delta_landed = after_stats.landed_tokens - before_stats.landed_tokens;
                    const bool accepted = target.pin_succeeded && request_alive_before && delta_landed > 0 &&
                                          after_stats.unused_host_landings == before_stats.unused_host_landings &&
                                          after_stats.failed_landings == before_stats.failed_landings &&
                                          after_stats.landing_requests == before_stats.landing_requests;
                    const bool is_probe = target.request_id == probe_id;
                    it = active_targets.erase(it);
                    if (accepted) {
                        landed_tokens += delta_landed;
                        if (is_probe) {
                            const std::int32_t host_hit = SchedulerTestAccess::Coordinator(*reader.scheduler)
                                                              .Prober()
                                                              .ProbePrefix(probe_hashes)
                                                              .host.num_common_tokens;
                            if (delta_landed != static_cast<std::uint64_t>(probe_prefix.size()) ||
                                host_hit < static_cast<std::int32_t>(probe_prefix.size())) {
                                throw std::logic_error(
                                    "Finality violated — recovery probe landing did not publish "
                                    "its expected prefix on Reader");
                            }
                            probe_landing_accepted = true;
                        }
                    }
                    continue;
                }
                ++it;
            }
            VerifyIsolation();
            VerifyIntegrity();
        }
        if (!probe_lookup_seen || !probe_landing_accepted) {
            const Scheduler::PeerStats rpeer = reader.scheduler->GetPeerStats();
            throw std::logic_error(
                "Finality violated — Reader failed to recover peer landings after unfreeze (probe_lookup=" +
                std::to_string(probe_lookup_seen ? 1 : 0) +
                ", probe_landed=" + std::to_string(probe_landing_accepted ? 1 : 0) +
                ", warm_live=" + std::to_string(holder.live.contains(warm_id) ? 1 : 0) + ", R.froz=" +
                std::to_string(rpeer.frozen_targets) + ", R.look=" + std::to_string(rpeer.looking_requests) +
                ", R.land=" + std::to_string(rpeer.landing_requests) + ", R.live=" +
                std::to_string(reader.live.size()) + ", pending_lookups=" + std::to_string(pending_lookups.size()) +
                ", active_targets=" + std::to_string(active_targets.size()) +
                ", pin_rej=" + std::to_string(pin_rejections) + ")");
        }
        ++post_unfreeze_recoveries;
        awaiting_post_freeze_recovery = false;
    }

    // Invariant (d) Conservation: drain both schedulers within bounded steps,
    // verify zero peer/storage/slot leaks, clear both caches, and confirm
    // ClearedCacheViolations is empty on both Holder and Reader.
    void DrainAndVerifyConservation() {
        answered_offers.clear();
        bool drained = false;
        for (int step = 0; step < kMaxDrainRounds; ++step) {
            ++round;
            holder.DrainPendingForwards(rng, /*all=*/true, /*draining=*/true);
            reader.DrainPendingForwards(rng, /*all=*/true, /*draining=*/true);
            holder.Acknowledge(round, rng, /*everything=*/true);
            reader.Acknowledge(round, rng, /*everything=*/true);

            RelayLookups(/*draining=*/true);
            ProcessAsyncReserves(/*draining=*/true);
            AdvanceActiveTargets(/*draining=*/true);
            // Release any remaining Holder pins during drain.
            if (!active_pins.empty()) {
                VerifyIntegrity();
            }
            for (const auto& [lease_id, pin] : active_pins) {
                if (pin.holder_incarnation == holder_incarnation) {
                    holder.scheduler->ClosePeerOffer(pin.lease, holder.peer_now_us);
                }
            }
            active_pins.clear();

            holder.TickClocks(/*peer_delta_us=*/200, /*storage_delta_us=*/400);
            reader.TickClocks(/*peer_delta_us=*/200, /*storage_delta_us=*/400);
            holder.HandlePdPeers(nullptr, rng, /*draining=*/true);
            reader.HandlePdPeers(nullptr, rng, /*draining=*/true);

            const ExecutionPlan holder_plan =
                holder.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            holder.RecordPlanAcks(holder_plan, round, rng, /*active_dma_targets=*/nullptr);
            holder.HandlePdPeers(&holder_plan, rng, /*draining=*/true);

            const ExecutionPlan reader_plan =
                reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            reader.RecordPlanAcks(reader_plan, round, rng, &active_targets);
            CollectReaderLookups(/*draining=*/true);
            for (const PeerFetchOperation& fetch : reader_plan.peer_fetches) {
                RegisterStartedFetch(fetch, std::nullopt);
            }
            reader.HandlePdPeers(&reader_plan, rng, /*draining=*/true);

            holder.Reap(holder_corpus, rng);
            reader.Reap(reader_corpus, rng);

            VerifyIsolation();
            VerifyIntegrity();

            if (holder.IsIdle(holder_plan) && reader.IsIdle(reader_plan) && active_targets.empty() &&
                active_pins.empty() && pending_lookups.empty() && pending_async_reserves.empty() &&
                reader.scheduler->TakePeerLookups().empty()) {
                drained = true;
                break;
            }
            holder.pending.push_back(holder_plan);
            reader.pending.push_back(reader_plan);
        }
        if (!drained) {
            const Scheduler::PeerStats rpeer = reader.scheduler->GetPeerStats();
            std::string pd_ids;
            for (std::int32_t i = 0; i < reader.next_id; ++i) {
                const std::string id = reader.label + "_r" + std::to_string(i);
                if (reader.scheduler->PdTransferPinned(id)) {
                    pd_ids += id + "(inflight=" +
                              std::to_string(SchedulerTestAccess::ResultsInFlight(*reader.scheduler, id)) +
                              ",live=" + std::to_string(reader.live.contains(id) ? 1 : 0) +
                              ",stop=" + std::to_string(reader.stopping.contains(id) ? 1 : 0) +
                              ",toks=" + std::to_string(reader.scheduler->RequestTokenSize(id)) + ") ";
                }
            }
            throw std::logic_error(
                "Finality violated — dual-scheduler loop failed to drain within " + std::to_string(kMaxDrainRounds) +
                " rounds (H live=" + std::to_string(holder.live.size()) +
                " R live=" + std::to_string(reader.live.size()) + " R.stop=" + std::to_string(reader.stopping.size()) +
                " R.pend=" + std::to_string(reader.pending.size()) +
                " R.slots=" + std::to_string(reader.scheduler->AllocatedRequestSlots()) + "/" +
                std::to_string(reader.scheduler->TotalRequestSlots()) +
                " R.active_lcm=" + std::to_string(reader.scheduler->ActiveLcmBlocks()) + " targets=" +
                std::to_string(active_targets.size()) + " R.wait=" + std::to_string(reader.scheduler->WaitingSize()) +
                " R.run=" + std::to_string(reader.scheduler->RunningSize()) +
                " R.boot=" + std::to_string(reader.scheduler->BootstrappingSize()) +
                " R.pd=" + std::to_string(reader.scheduler->PdTransferSize()) + " R.look=" +
                std::to_string(rpeer.looking_requests) + " R.land=" + std::to_string(rpeer.landing_requests) +
                " R.froz=" + std::to_string(rpeer.frozen_targets) +
                " R.stor=" + std::to_string(reader.scheduler->StoragePending() ? 1 : 0) + " pd_ids=[" + pd_ids + "])");
        }

        CheckBothOracles();
        for (NodeDriver* node : {&holder, &reader}) {
            Scheduler& sched = *node->scheduler;
            const Scheduler::PeerStats peer = sched.GetPeerStats();
            if (peer.leases != 0 || peer.pinned_blocks != 0 || peer.looking_requests != 0 ||
                peer.landing_requests != 0 || peer.frozen_targets != 0 || peer.frozen_blocks != 0) {
                throw std::logic_error(node->label + ": Conservation violated — non-zero PeerStats after drain");
            }
            if (sched.HostPoolPinnedBlocks() != 0 || sched.AllocatedRequestSlots() != 0 || sched.StoragePending() ||
                sched.HasUnplannedWriteBacks() || sched.RetractedSize() != 0) {
                throw std::logic_error(node->label + ": Conservation violated — pinned/active resources after drain");
            }
            if (!sched.CanClearCache() || !sched.ClearCache()) {
                throw std::logic_error(node->label + ": Conservation violated — drained scheduler refused ClearCache");
            }
            const std::vector<std::string> clear_violations = ClearedCacheViolations(sched);
            if (!clear_violations.empty()) {
                throw std::logic_error(node->label + ": Conservation violated — " + clear_violations.front());
            }
            if (sched.EmptyLcmBlocks() != sched.TotalLcmBlocks() ||
                sched.HostPoolFreeBlocks() != sched.HostPoolTotalBlocks()) {
                throw std::logic_error(node->label + ": Conservation violated — Device/Host pool leaked blocks");
            }
            if (node->has_disk) {
                const DiskStats disk = sched.GetDiskStats();
                if (disk.disk_blocks != 0 || disk.held_host_blocks != 0 || disk.operations != 0) {
                    throw std::logic_error(node->label + ": Conservation violated — Disk pool leaked blocks/ops");
                }
            }
        }
    }

    void Run() {
        // Seed initial Holder traffic so Reader sees real prefix hits early.
        for (int i = 0; i < 3; ++i) {
            holder.SubmitPrompt(DrawHolderPrompt(), /*max_new=*/Rand(1, 4), /*peer_holder=*/"");
        }
        const std::int32_t restart_round_1 = knobs.rounds / 3;
        const std::int32_t restart_round_2 = (2 * knobs.rounds) / 3;

        for (round = 0; round < knobs.rounds; ++round) {
            if (Uniform() < 0.55 && holder.live.size() < 6) {
                const int count = Rand(1, 3);
                for (int c = 0; c < count; ++c) {
                    holder.SubmitPrompt(DrawHolderPrompt(), /*max_new=*/Rand(1, 4), /*peer_holder=*/"");
                }
            }
            if (round >= 3 && Uniform() < 0.55 && reader.live.size() < 6) {
                const int count = Rand(1, 3);
                for (int c = 0; c < count; ++c) {
                    const std::string hint = Uniform() < 0.85 ? "holder" : "";
                    reader.SubmitPrompt(DrawReaderPrompt(), /*max_new=*/Rand(1, 4), hint);
                }
            }

            StepHolder(/*draining=*/false);
            StepReader(/*draining=*/false);
            RelayLookups(/*draining=*/false);
            ProcessAsyncReserves(/*draining=*/false);
            AdvanceActiveTargets(/*draining=*/false);

            VerifyIsolation();
            VerifyIntegrity();

            if (round % kInvariantCheckInterval == 0) {
                CheckBothOracles();
            }

            // Trigger Holder restarts mid-flight (preferably while pins are active).
            if (knobs.allow_holder_restart && ((round >= restart_round_1 && holder_restarts == 0 &&
                                                (!active_pins.empty() || round >= restart_round_1 + 10)) ||
                                               (round >= restart_round_2 && holder_restarts == 1 &&
                                                (!active_pins.empty() || round >= restart_round_2 + 10)))) {
                RestartHolder();
            }

            MaybeFlushNode(holder);
            MaybeFlushNode(reader);

            // Prune answered offers for requests that have already left Reader.
            std::erase_if(answered_offers,
                          [&](const auto& entry) { return !reader.live.contains(entry.second.request_id); });
        }

        VerifyPostFreezeRecovery();
        DrainAndVerifyConservation();
    }
};

struct PeerDualScenario {
    const char* name{""};
    PeerLoopKnobs knobs{};
    unsigned num_seeds{6};
};

std::vector<PeerDualScenario> CorePeerScenarios() {
    return {
        PeerDualScenario{
            .name = "FusedFullSync",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kFused,
                    .reader_role = Role::kFused,
                    .hybrid = false,
                    .gds = false,
                    .versioned_shards = true,
                    .async_host_peer = false,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 1,
                    .rounds = 130,
                },
            .num_seeds = 8,
        },
        PeerDualScenario{
            .name = "FusedHybridGdsAsyncSharded",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kFused,
                    .reader_role = Role::kFused,
                    .hybrid = true,
                    .gds = true,
                    .versioned_shards = true,
                    .async_host_peer = true,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 2,
                    .holder_device_pages = 16,
                    .holder_host_pages = 16,
                    .reader_device_pages = 18,
                    .reader_host_pages = 20,
                    .rounds = 130,
                },
            .num_seeds = 8,
        },
        PeerDualScenario{
            .name = "DecodeHolderPrefillReader",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kD,
                    .reader_role = Role::kP,
                    .hybrid = true,
                    .gds = false,
                    .versioned_shards = true,
                    .async_host_peer = false,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 1,
                    .holder_device_pages = 16,
                    .holder_host_pages = 16,
                    .reader_device_pages = 18,
                    .reader_host_pages = 20,
                    .rounds = 130,
                },
            .num_seeds = 8,
        },
        PeerDualScenario{
            .name = "LegacyTimeoutUnversioned",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kFused,
                    .reader_role = Role::kFused,
                    .hybrid = true,
                    .gds = false,
                    .versioned_shards = false,
                    .async_host_peer = false,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 1,
                    .rounds = 120,
                },
            .num_seeds = 6,
        },
    };
}

std::vector<PeerDualScenario> DiskPeerScenarios() {
    return {
        PeerDualScenario{
            .name = "FusedDiskLruSync",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kFused,
                    .reader_role = Role::kFused,
                    .hybrid = true,
                    .gds = false,
                    .write_back = true,
                    .holder_disk = true,
                    .reader_disk = true,
                    .versioned_shards = true,
                    .async_host_peer = false,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 1,
                    .holder_device_pages = 11,
                    .holder_host_pages = 11,
                    .reader_device_pages = 14,
                    .reader_host_pages = 14,
                    .disk_pages = 33,
                    .rounds = 160,
                },
            .num_seeds = 6,
        },
        PeerDualScenario{
            .name = "PrefillReaderDiskGdsAsync",
            .knobs =
                PeerLoopKnobs{
                    .holder_role = Role::kFused,
                    .reader_role = Role::kP,
                    .hybrid = true,
                    .gds = true,
                    .write_back = true,
                    .holder_disk = true,
                    .reader_disk = true,
                    .versioned_shards = true,
                    .async_host_peer = true,
                    .allow_holder_restart = true,
                    .enable_retraction = true,
                    .kv_shards = 1,
                    .holder_device_pages = 11,
                    .holder_host_pages = 11,
                    .reader_device_pages = 14,
                    .reader_host_pages = 14,
                    .disk_pages = 33,
                    .rounds = 160,
                },
            .num_seeds = 6,
        },
    };
}

class PeerDualSchedulerClosedLoopTest : public scheduler_test::Fixture,
                                        public scheduler_test::Parameter<std::size_t> {};

const auto kPeerDualSchedulerClosedLoopTestCases =
    scheduler_test::NamedCases<PeerDualSchedulerClosedLoopTest::ParamType>(
        std::views::iota(std::size_t{0}, CorePeerScenarios().size()),
        [](const std::size_t& param) { return CorePeerScenarios()[param].name; });

PARAMETERIZED_TEST_CASE(PeerDualSchedulerClosedLoopTest, UpholdsPeerInvariantsAndDrains, "PeerClosedLoopRandom") {
    const PeerDualScenario scenario = CorePeerScenarios()[GetParam()];
    std::uint64_t lookups = 0;
    std::uint64_t pins = 0;
    std::uint64_t landed = 0;
    std::uint64_t freezes = 0;
    std::uint64_t recoveries = 0;
    std::uint64_t restarts = 0;
    std::uint64_t aborts = 0;
    std::uint64_t flushes = 0;
    for (unsigned seed = 0; seed < scenario.num_seeds; ++seed) {
        PeerDualLoop loop(seed + 100U * static_cast<unsigned>(GetParam()), scenario.knobs);
        INFO(scenario.name << " seed=" << seed << (loop.write_back ? " write-back" : " write-through"));
        REQUIRE_NOTHROW(loop.Run());
        lookups += loop.lookups_issued;
        pins += loop.pin_successes;
        landed += loop.landed_tokens;
        freezes += loop.frozen_events;
        recoveries += loop.post_unfreeze_recoveries;
        restarts += loop.holder_restarts;
        aborts += loop.holder.aborts + loop.reader.aborts;
        flushes += loop.holder.flushes + loop.reader.flushes;
    }
    CHECK(lookups > 0u);
    CHECK(pins > 0u);
    CHECK(landed > 0u);
    CHECK(restarts > 0u);
    CHECK(aborts > 0u);
    CHECK(flushes > 0u);
    if (scenario.knobs.versioned_shards) {
        CHECK(freezes > 0u);
        CHECK(recoveries > 0u);
    }
}

class PeerDiskTierDualClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::size_t> {};

const auto kPeerDiskTierDualClosedLoopTestCases = scheduler_test::NamedCases<PeerDiskTierDualClosedLoopTest::ParamType>(
    std::views::iota(std::size_t{0}, DiskPeerScenarios().size()),
    [](const std::size_t& param) { return DiskPeerScenarios()[param].name; });

PARAMETERIZED_TEST_CASE(PeerDiskTierDualClosedLoopTest, UpholdsMultiTierDiskPeerInvariantsAndDrains,
                        "PeerClosedLoopRandom") {
    const PeerDualScenario scenario = DiskPeerScenarios()[GetParam()];
    std::uint64_t device_pins = 0;
    std::uint64_t host_pins = 0;
    std::uint64_t disk_pins = 0;
    std::uint64_t holder_disk_writes = 0;
    std::uint64_t reader_disk_writes = 0;
    std::uint64_t reader_disk_reads = 0;
    std::uint64_t landed = 0;
    std::uint64_t freezes = 0;
    std::uint64_t recoveries = 0;
    std::uint64_t restarts = 0;
    for (unsigned seed = 0; seed < scenario.num_seeds; ++seed) {
        PeerDualLoop loop(seed + 500U * static_cast<unsigned>(GetParam()), scenario.knobs);
        INFO(scenario.name << " seed=" << seed);
        REQUIRE_NOTHROW(loop.Run());
        device_pins += loop.device_pinned_pages;
        host_pins += loop.host_pinned_pages;
        disk_pins += loop.disk_pinned_pages;
        holder_disk_writes += loop.holder.disk_writes;
        reader_disk_writes += loop.reader.disk_writes;
        reader_disk_reads += loop.reader.disk_reads;
        landed += loop.landed_tokens;
        freezes += loop.frozen_events;
        recoveries += loop.post_unfreeze_recoveries;
        restarts += loop.holder_restarts;
    }
    CHECK(holder_disk_writes > 0u);
    CHECK(reader_disk_writes > 0u);
    CHECK(reader_disk_reads > 0u);
    {
        INFO("Holder must export and pin Device-tier peer pages");
        CHECK(device_pins > 0u);
    }
    {
        INFO("Holder must export and pin Host-tier peer pages");
        CHECK(host_pins > 0u);
    }
    {
        INFO("Holder must export and pin Disk-tier peer pages");
        CHECK(disk_pins > 0u);
    }
    CHECK(landed > 0u);
    CHECK(freezes > 0u);
    CHECK(recoveries > 0u);
    CHECK(restarts > 0u);
}

// Deterministic targeted test for Disk slot_gen ABA protection and Holder
// source integrity under ClearCache / Disk eviction pressure.
TEST_CASE("PeerInvariantsTargetedTest.HolderDiskSlotGenAbaRejectsStalePinAndKeepsPinnedSlotIntact") {
    SchedulerConfig holder_cfg =
        BuildNodeConfig("holder", Role::kFused, /*incarnation=*/1, /*hybrid=*/false, /*gds=*/false,
                        /*write_back=*/true, /*enable_disk=*/true, /*versioned_shards=*/true,
                        /*deferred_decode_state=*/false, /*kv_shards=*/1, /*device_pages=*/9, /*host_pages=*/9,
                        /*disk_pages=*/8, /*force_retraction_interval=*/0, /*capacity_retraction=*/false);
    SchedulerConfig reader_cfg =
        BuildNodeConfig("reader", Role::kFused, /*incarnation=*/2, /*hybrid=*/false, /*gds=*/false,
                        /*write_back=*/true, /*enable_disk=*/false, /*versioned_shards=*/true,
                        /*deferred_decode_state=*/false, /*kv_shards=*/1, /*device_pages=*/12, /*host_pages=*/12,
                        /*disk_pages=*/0, /*force_retraction_interval=*/0, /*capacity_retraction=*/false);
    NodeDriver holder("H", holder_cfg);
    NodeDriver reader("R", reader_cfg);
    std::mt19937 rng(42);
    std::vector<std::vector<std::int32_t>> corpus;

    auto finish_on_holder = [&](const std::vector<std::int32_t>& tokens) {
        const std::string id = holder.SubmitPrompt(tokens, /*max_new=*/1, /*peer_holder=*/"");
        for (int step = 0; step < 12 && holder.live.contains(id); ++step) {
            holder.TickClocks(100, 200);
            ExecutionPlan plan =
                holder.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            holder.RecordPlanAcks(plan, step, rng, nullptr);
            holder.pending.push_back(std::move(plan));
            holder.DrainPendingForwards(rng, /*all=*/true, /*draining=*/true);
            holder.Acknowledge(step, rng, /*everything=*/true);
            holder.Reap(corpus, rng);
        }
        REQUIRE_FALSE(holder.live.contains(id));
    };

    const std::vector<std::int32_t> target_prefix = MakeAlignedTokens(3, kP, 100);
    finish_on_holder(target_prefix);
    // Pressure Device and Host with fresh prompts until Disk cleaning persists all 3 pages of target_prefix.
    const auto target_hashes = holder.scheduler->PrefixHashesForTokens(MakeAlignedTokens(4, kP, 100));
    REQUIRE(target_hashes.size() >= 3u);
    auto target_on_disk = [&] {
        const CacheCoordinator& coord = SchedulerTestAccess::Coordinator(*holder.scheduler);
        for (std::size_t p = 0; p < 3; ++p) {
            if (!coord.Disk().ContainsDiskCachedBlock(
                    CacheKey{.group_id = 0, .content_hash = ContentHash{target_hashes[p]}})) {
                return false;
            }
        }
        return true;
    };
    for (int i = 0; i < 24 && !target_on_disk(); ++i) {
        finish_on_holder(MakeAlignedTokens(3, kP, 1000 + i * 100));
    }
    {
        INFO("target_prefix was not cleaned to Disk");
        REQUIRE(target_on_disk());
    }
    REQUIRE(holder.scheduler->CanClearL1Cache());
    REQUIRE(holder.scheduler->ClearL1Cache());

    // Evict target_prefix from Host if still present so it resides strictly on Disk.
    {
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(*holder.scheduler);
        for (std::size_t p = 0; p < 3; ++p) {
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{target_hashes[p]}};
            if (const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key)) {
                (void)coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru);
            }
        }
    }

    std::vector<std::int32_t> probe_prompt = target_prefix;
    probe_prompt.push_back(9999);
    reader.SubmitPrompt(probe_prompt, /*max_new=*/1, /*peer_holder=*/"holder");
    reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
    const auto lookups = reader.scheduler->TakePeerLookups();
    REQUIRE(lookups.size() == 1u);

    const PeerOffer disk_offer =
        MakePeerOffer(*holder.scheduler, lookups[0], /*pending_new_leases=*/0, /*include_disk=*/true, 1);
    REQUIRE(disk_offer.answer.num_tokens == static_cast<std::int32_t>(target_prefix.size()));
    REQUIRE_FALSE(disk_offer.answer.pages.empty());
    REQUIRE((std::ranges::any_of(disk_offer.answer.pages, [](const PeerPage& page) {
        return page.tier == CacheTier::kDisk && page.slot_gen > 0;
    })));

    // 1. Tampering with slot_gen (ABA mismatch) must cause PinPeerOffer to reject cleanly.
    PeerOffer stale_gen = disk_offer;
    for (PeerPage& page : stale_gen.answer.pages) {
        if (page.tier == CacheTier::kDisk) {
            ++page.slot_gen;
            break;
        }
    }
    CHECK_FALSE(holder.scheduler->PinPeerOffer(stale_gen.checkpoint, stale_gen.answer, holder.peer_now_us));
    CHECK(holder.scheduler->GetPeerStats().leases == 0u);

    // 2. Exact Disk offer pins cleanly, blocks ClearCache, and survives real Disk LRU eviction pressure.
    REQUIRE(holder.scheduler->PinPeerOffer(disk_offer.checkpoint, disk_offer.answer, holder.peer_now_us));
    CHECK(holder.scheduler->GetPeerStats().leases == 1u);
    CHECK_FALSE(holder.scheduler->CanClearCache());
    CHECK_FALSE(holder.scheduler->ClearCache());

    const CacheCoordinator& holder_coord = SchedulerTestAccess::Coordinator(*holder.scheduler);
    const CacheStore& store = holder_coord.Store();
    struct PinnedDiskExpectation {
        std::uint32_t group_id{0};
        CacheBlockLocation location{};
        CacheKey key{};
        std::uint64_t slot_gen{0};
    };
    std::vector<PinnedDiskExpectation> expected_disk_pages;
    for (const PeerPage& page : disk_offer.answer.pages) {
        if (page.tier != CacheTier::kDisk) {
            continue;
        }
        const CacheBlockLocation loc = LocationFromBlockId(*store.DiskPool(), page.group_id, page.block_id);
        const std::optional<CacheKey> key = store.Groups()[page.group_id].Index().KeyOf(*store.DiskPool(), loc);
        REQUIRE(key.has_value());
        REQUIRE(static_cast<std::size_t>(page.slot) < target_hashes.size());
        CHECK(key->content_hash == ContentHash{target_hashes[static_cast<std::size_t>(page.slot)]});
        const CacheBlock* block = store.Groups()[page.group_id].Index().PeekBlock(*store.DiskPool(), *key);
        REQUIRE(block != nullptr);
        REQUIRE(block->Location() == loc);
        REQUIRE(block->Generation() == page.slot_gen);
        expected_disk_pages.push_back(PinnedDiskExpectation{
            .group_id = page.group_id,
            .location = loc,
            .key = *key,
            .slot_gen = page.slot_gen,
        });
    }
    REQUIRE_FALSE(expected_disk_pages.empty());

    const std::uint64_t disk_lru_before = holder_coord.Evictor().DiskEvictions().lru.blocks;
    for (int i = 0; i < 40 && holder_coord.Evictor().DiskEvictions().lru.blocks == disk_lru_before; ++i) {
        finish_on_holder(MakeAlignedTokens(3, kP, 5000 + i * 100));
    }
    {
        INFO("Disk churn while offer is pinned must trigger Disk LRU eviction");
        REQUIRE(holder_coord.Evictor().DiskEvictions().lru.blocks > disk_lru_before);
    }

    for (const PinnedDiskExpectation& expected : expected_disk_pages) {
        REQUIRE(store.DiskPool()->IsOccupied(expected.location));
        CHECK(store.DiskPool()->BoundGroup(expected.location.lcm_block_id) == expected.group_id);
        const PrefixCacheIndex& index = store.Groups()[expected.group_id].Index();
        const std::optional<CacheKey> key = index.KeyOf(*store.DiskPool(), expected.location);
        REQUIRE(key.has_value());
        CHECK(*key == expected.key);
        const CacheBlock* block = index.PeekBlock(*store.DiskPool(), expected.key);
        REQUIRE(block != nullptr);
        CHECK(block->Location() == expected.location);
        CHECK(block->Generation() == expected.slot_gen);
        const auto snapshot = index.Inspect(*store.DiskPool(), expected.key);
        REQUIRE(snapshot.has_value());
        CHECK(snapshot->pinned);
    }
    CHECK(SchedulerInvariantViolations(*holder.scheduler).empty());

    // 3. Releasing the Disk offer restores ClearCache and leaves zero leaks.
    REQUIRE(holder.scheduler->ClosePeerOffer(disk_offer.answer.lease, holder.peer_now_us));
    CHECK(holder.scheduler->GetPeerStats().leases == 0u);
    REQUIRE(holder.scheduler->CanClearCache());
    REQUIRE(holder.scheduler->ClearCache());
    CHECK(ClearedCacheViolations(*holder.scheduler).empty());
    // Stale offer after clear cannot re-pin.
    CHECK_FALSE(holder.scheduler->PinPeerOffer(disk_offer.checkpoint, disk_offer.answer, holder.peer_now_us));
}

// Deterministic targeted test proving frozen target Isolation across ClearCache,
// Abort, PeerTick, spurious retirements, and Host pressure, followed by Finality
// recovery and Conservation on real PeerTargetRetired.
TEST_CASE("PeerInvariantsTargetedTest.FrozenTargetSurvivesClearCacheAbortAndSpuriousRetireUntilRealRetire") {
    SchedulerConfig cfg =
        BuildNodeConfig("reader", Role::kFused, /*incarnation=*/5, /*hybrid=*/true, /*gds=*/false,
                        /*write_back=*/false, /*enable_disk=*/false, /*versioned_shards=*/true,
                        /*deferred_decode_state=*/false, /*kv_shards=*/1, /*device_pages=*/12, /*host_pages=*/12,
                        /*disk_pages=*/0, /*force_retraction_interval=*/0, /*capacity_retraction=*/false);
    NodeDriver reader("R", cfg);
    std::mt19937 rng(7);
    std::vector<std::vector<std::int32_t>> corpus;

    const std::vector<std::int32_t> prompt = MakeAlignedTokens(4, kP, 200);
    const std::string rid = reader.SubmitPrompt(prompt, /*max_new=*/1, /*peer_holder=*/"holder");
    reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
    const auto lookups = reader.scheduler->TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const PeerLeaseId lease = lookups[0].lease;

    ExecutionEvent answered;
    answered.With(cache::PeerLookupAnswered{.lease = lease, .num_tokens = 3 * kP});
    reader.scheduler->Advance(answered);
    const ExecutionPlan land_plan =
        reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
    REQUIRE(land_plan.peer_fetches.size() == 1u);
    const PeerFetchOperation fetch = land_plan.peer_fetches.front();
    REQUIRE_FALSE(fetch.destinations.empty());

    const CacheStore& store = SchedulerTestAccess::Coordinator(*reader.scheduler).Store();
    std::vector<TargetSlot> frozen_slots;
    for (const PeerPage& dest : fetch.destinations) {
        REQUIRE(dest.tier == CacheTier::kHost);
        frozen_slots.push_back(TargetSlot{
            .group_id = dest.group_id,
            .block_id = dest.block_id,
            .location = LocationFromBlockId(*store.HostPool(), dest.group_id, dest.block_id),
        });
    }

    // Freeze the landing and abort the request immediately.
    ExecutionEvent freeze_and_abort;
    freeze_and_abort.With(cache::PeerFetchDone{.request_id = rid, .num_tokens = 0, .lease = lease, .frozen = true});
    freeze_and_abort.With(forward::Abort{.request_id = rid});
    reader.scheduler->Advance(freeze_and_abort);
    reader.live.erase(rid);
    REQUIRE(reader.scheduler->GetPeerStats().frozen_targets == 1u);

    // Advance clocks, deliver spurious retirements, run ClearL1Cache + ClearCache,
    // and pump unrelated Host write-through traffic: frozen slots must stay occupied
    // and never appear in any WriteBackBatch destination or PrefixCacheIndex.
    reader.TickClocks(50'000, 50'000);
    PeerLeaseId wrong = lease;
    ++wrong.id;
    ExecutionEvent bogus;
    bogus.With(cache::PeerTargetRetired{.lease = wrong});
    reader.scheduler->Advance(bogus);
    CHECK(reader.scheduler->GetPeerStats().frozen_targets == 1u);

    REQUIRE(reader.scheduler->CanClearL1Cache());
    REQUIRE(reader.scheduler->ClearL1Cache());
    REQUIRE(reader.scheduler->CanClearCache());
    REQUIRE(reader.scheduler->ClearCache());
    CHECK(SchedulerInvariantViolations(*reader.scheduler).empty());

    for (int i = 0; i < 4; ++i) {
        const std::string local_id =
            reader.SubmitPrompt(MakeAlignedTokens(3, kP, 3000 + i * 50), /*max_new=*/1, /*peer_holder=*/"holder");
        for (int step = 0; step < 8 && reader.live.contains(local_id); ++step) {
            ExecutionPlan plan =
                reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
            {
                INFO("frozen Reader must suppress new lookups");
                CHECK(reader.scheduler->TakePeerLookups().empty());
            }
            CHECK(plan.peer_fetches.empty());
            for (const Operation& op : plan.Operations()) {
                if (const auto* cache_op = std::get_if<CacheOperation>(&op)) {
                    if (const auto* wb = std::get_if<WriteBackBatch>(cache_op)) {
                        for (std::size_t b = 0; b < wb->op_ids.size(); ++b) {
                            for (std::size_t row = 0; row < wb->dst_pages[b].size(); ++row) {
                                const TargetSlot dst{
                                    .group_id = wb->group_ids[b][row],
                                    .block_id = wb->dst_pages[b][row],
                                    .location = LocationFromBlockId(*store.HostPool(), wb->group_ids[b][row],
                                                                    wb->dst_pages[b][row]),
                                };
                                for (const TargetSlot& slot : frozen_slots) {
                                    {
                                        INFO("WriteBackBatch aliased frozen peer target slot");
                                        CHECK_FALSE(HostSlotsOverlap(slot, dst));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            reader.RecordPlanAcks(plan, step, rng, nullptr);
            reader.pending.push_back(std::move(plan));
            reader.DrainPendingForwards(rng, /*all=*/true, /*draining=*/true);
            reader.Acknowledge(step, rng, /*everything=*/true);
            reader.Reap(corpus, rng);
        }
        for (const TargetSlot& slot : frozen_slots) {
            CHECK(store.HostPool()->IsOccupied(slot.location));
            CHECK_FALSE(store.Groups()[slot.group_id].Index().Contains(*store.HostPool(), slot.location));
        }
    }

    // Real retirement releases every frozen block and restores peer lookups.
    ExecutionEvent retire;
    retire.With(cache::PeerTargetRetired{.lease = lease});
    reader.scheduler->Advance(retire);
    CHECK(reader.scheduler->GetPeerStats().frozen_targets == 0u);
    CHECK(reader.scheduler->GetPeerStats().frozen_blocks == 0u);

    REQUIRE(reader.scheduler->CanClearCache());
    REQUIRE(reader.scheduler->ClearCache());
    CHECK(ClearedCacheViolations(*reader.scheduler).empty());

    // Finality: a new peer-hinted request now emits a PeerLookupRequest again.
    reader.SubmitPrompt(MakeAlignedTokens(4, kP, 9000), /*max_new=*/1, /*peer_holder=*/"holder");
    reader.scheduler->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
    CHECK(reader.scheduler->TakePeerLookups().size() == 1u);
}

}  // namespace
}  // namespace tokenspeed::test
