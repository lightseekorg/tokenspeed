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

// Randomized closed loops over the prefill (P), fused and decode (D) roles'
// scheduler with a Host tier, driven as the event loop does: a plan is built
// up to the overlap depth before the results of the plans ahead of it land, a
// live request is now and then aborted midway, and every cache op is
// acknowledged zero to three plans late. On the P role the transfer peer
// bootstraps waiting prompts and acknowledges or fails each hand-off; the
// fused role decodes its own prompts, finishing (now and then aborting) each
// at its token limit or by chance, and an op of a plan that only restores is
// acknowledged two to five plans late. Prompts share system prefixes, repeat
// live ones and continue finished ones (on the fused role with what they
// generated), on pools small enough to evict. Each seed draws its
// configuration: the Host write policy, the history block, in-forward
// checkpoints, the Host and Device sizes and how many KV-parallel shards the
// history group is dealt over (1, 2, 4 or 8; eight blocks per parent at 8);
// on the P role the overlap depth, on the fused role (overlap depth 1) mixed
// batches and retraction: none, for capacity into a snapshot pool, or forced
// every third plan on the oldest decode (3) or prefill (-3), into a pool too
// small for some of the images the knob takes. One P-role test turns the
// in-forward checkpoints on for every seed and drops short prompts' ends
// (drop_short_prompt_end_checkpoints). The P role also draws its decode
// allocation policy, from a stream of its own; under deferred allocation
// the peer allocates destinations at a rate the seed draws, whatever a
// prompt's progress, so computed prompts wait for theirs.
//
// The scheduler must never raise; under write-back no copy pins its Device
// source; every write-back row keeps its two ends in one shard's bucket;
// after every plan no retraction image was refused once planned; and under
// write-back, after every plan, the blocks evicted for the cache (by
// admission, watermark, stranded suffix or restore) equal the sum of the drain's
// outcomes, the dead and demoted entries it dropped included. On the P role
// a plan leaves at most one prefill incomplete, and it runs last, after any
// whole prompts run beside its chunk, prefill_chunk_yield_tokens or not: the
// completing prefills form a prefix of the batch. With KV cache events on,
// every plan's drain removes only blocks the feed stored and stores none
// twice, alike on mirrored ranks. Once everything is acknowledged, no Host
// entry is pinned and nothing is in flight.
//
// Every few plans, and after a flush that arrives between plans, the cache
// bookkeeping is recounted from scratch (scheduler_invariants_oracle.h). On
// the D role the prefill peer lands or fails each admitted prompt. Once
// drained, a clear leaves every pool and tree empty.
//
// The demotion runs turn superseded checkpoint demotion on, with the
// in-forward checkpoints it requires (so the dead prompt ends and finishes
// they skip as well), and draw conversations: most prompts are the next turn
// of a finished one, which renders its last tokens anew, so a turn resumes at
// the in-forward checkpoint the turn before wrote and chains of them form.
//
// The random runs acknowledge op by op, out of order and now and then twice.
// The mirrored runs drive two schedulers of one seed, as two ranks of a
// replica, with a heap block sized by the seed allocated between their
// constructions: each rank draws when an op lands on it, the op is
// acknowledged once both hold it, and the round's ACKs arrive in one batch in
// (op id, kind) order, as the runtime delivers the ACKs it intersected over
// the replica. The two must build equal plans, round after round.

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
#include <tuple>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "integration_test_helper.h"
#include "scheduler_invariants_oracle.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kP = 8;
constexpr std::int32_t kRounds = 300;
constexpr std::int32_t kInvariantCheckRounds = 25;

// What a run changes in its seed's draws. The defaults change nothing: every
// draw is still made, so a seed keeps its random stream.
struct LoopKnobs {
    // SchedulerConfig::demote_superseded_state_checkpoints.
    bool demote{false};
    std::string eviction_policy{"lru"};
    // Replace the drawn write policy (true: write-back) and in-forward
    // checkpoints when set.
    std::optional<bool> write_back;
    std::optional<bool> in_forward;
    // A prompt draw below repeat_below repeats a live prompt; then one below
    // continue_below continues a finished prompt, with new user tokens always
    // under extend_always, otherwise half the time (or as the next turn of a
    // conversation, below). Any other draw is a system prompt with new user
    // tokens.
    double repeat_below{0.15};
    double continue_below{0.45};
    bool extend_always{false};
    // A continued prompt is the next turn of a conversation: the finished
    // prompt (without what it generated) with its last one to four tokens
    // rendered anew, then new user tokens; no later prompt continues the same
    // one.
    bool conversations{false};
    // Multiplies the drawn Device size.
    std::int32_t device_pages_factor{1};
    // A chunk budget in place of 48 tokens (0: none).
    std::int32_t chunk_budget{0};
    // SchedulerConfig::prefill_chunk_yield_tokens (0: off; the P role only).
    std::int32_t yield_tokens{0};
    // SchedulerConfig::enable_short_prefill_first: new prompts are admitted
    // by rank, and so is what fills the budget a chunk leaves.
    bool short_prefill_first{false};
    // Leave out the State groups and the sliding window: no junction cut and
    // no final-window rule then shapes a chunk.
    bool full_attention_only{false};
    // SchedulerConfig::enable_kv_cache_events, the feed drained and checked
    // after every plan.
    bool kv_events{false};
    // Restricted State groups of this checkpoint grain (0: unrestricted),
    // with in-forward checkpoints and no sliding window.
    std::int32_t state_grain{0};
    // P role only: SchedulerConfig::drop_short_prompt_end_checkpoints, with
    // the in-forward checkpoints on whatever in_forward says.
    bool drop_short_prompt_ends{false};
    std::optional<double> eviction_watermark;
    std::optional<double> eviction_fraction;
    // Local Disk pool pages (0: off); requires write_back.
    std::int32_t disk_pages{0};
    // Abort victims in the same step a plan emits SnapshotStoreBatch or
    // SnapshotRestoreBatch (before SnapshotDone/RestoreDone lands).
    bool abort_retracting{false};
    std::optional<std::int32_t> force_retraction_interval;
    std::optional<std::int32_t> device_pages_override;
    // Leave out the State groups and keep the sliding window on every seed.
    bool history_and_window_only{false};
    // Multiplies the drawn token limit of every request.
    std::int32_t max_new_factor{1};
    // An L3 store behind the Host: it keeps what the PUTs bring, and a GET
    // misses an object now and then.
    bool l3{false};
    // Mirrored ranks under Host SLRU: before every call the second one forgets
    // what its write-through drains remember of the Host prefixes they walked,
    // so it walks them in full. The two must still plan and evict alike.
    bool plain_host_walks{false};
};

struct ClosedLoop {
    std::mt19937 rng;
    Role role;
    bool mirrored;
    LoopKnobs knobs;
    bool write_back{false};
    std::int32_t overlap_depth{0};
    std::int32_t kv_shards{1};
    // The fused role's draws: mixed batches, and retraction -- none, for
    // capacity, or forced every third plan on the oldest decode (knob 3) or
    // prefill (knob -3).
    bool mixed{false};
    bool capacity_retraction{false};
    std::int32_t force_retraction_interval{0};
    // The P role's draws: deferred decode allocation, and the chance a
    // round allocates an admitted prompt's destination.
    bool deferred{false};
    double grant_probability{0.7};
    // The fused role's Host store hold under write-through
    // (SchedulerConfig::host_store_hold_max_plans): 0 and 0 is no hold.
    std::int32_t hold_plans{0};
    std::int32_t hold_blocks{0};
    // Mirrored: allocated between the two schedulers' constructions, so the
    // second one's allocations are not the first one's at a fixed offset.
    std::vector<std::uint8_t> heap_perturbation;
    // One per rank: every event goes to each, and each builds every plan.
    std::vector<std::unique_ptr<Scheduler>> schedulers;
    std::int32_t round{0};
    // Its own stream, so a seed keeps its other draws.
    std::mt19937 clear_rng;
    std::uint64_t flushes{0};

    std::vector<std::vector<std::int32_t>> systems;
    struct Live {
        std::vector<std::int32_t> prompt;
        bool bootstrapped{false};
        // Deferred decode allocation: the destination is allocated, and
        // the prompt's final result landed.
        bool granted{false};
        bool computed{false};
        bool transferring{false};
        bool finished{false};
        // The fused role's generation: its token limit and what landed.
        std::int32_t max_new{0};
        std::vector<std::int32_t> out;
    };
    std::map<std::string, Live> live;
    // Ended (aborted or failed) while their transfer may still touch their
    // pages: the peer reports each transfer stopped some rounds later.
    std::set<std::string> stopping;
    std::vector<std::vector<std::int32_t>> done;
    std::deque<ExecutionPlan> pending;
    // An unacknowledged cache op: the round its ACK is due, and its kind.
    enum class Kind : std::uint8_t { kWriteBack, kLoad, kSnapshot, kRestore, kDiskWrite, kDiskRead, kStorage };
    struct Ack {
        std::int32_t due;
        std::uint32_t op_id;
        Kind kind;
    };
    std::vector<Ack> acks;
    std::int64_t storage_now_us{1000};
    std::vector<std::string> just_retracted;
    std::uint64_t disk_writes{0};
    std::uint64_t disk_reads{0};
    // The L3 store: its operations in flight, the objects it holds, and how
    // many blocks its GETs brought.
    std::map<std::uint32_t, StorageOperation> storage_operations;
    std::unordered_set<CacheKey, CacheKeyHash> l3_objects;
    std::uint64_t l3_read_blocks{0};
    // By rank: the boundaries the write-through drains visited.
    std::array<std::uint64_t, 2> host_walk_visits{};
    std::uint64_t retraction_aborts{0};
    std::int32_t next_id{0};
    std::int32_t next_token{5000};

    std::uint64_t aborts{0};
    std::uint64_t handoffs{0};
    // Deferred decode allocation: plans after which a computed prompt
    // waited for its destination, and the waiting prompts that got theirs.
    std::uint64_t waiting_plans{0};
    std::uint64_t waiting_grants{0};
    // Plans that only decode and write back what they evict, and the
    // eviction write-back ops so far.
    std::uint64_t decode_only_write_backs{0};
    std::uint64_t eviction_ops{0};
    // The P role's plans with an incomplete prefill that whole prompts ran
    // beside (filling the budget its chunk left or, with
    // prefill_chunk_yield_tokens, given way to), how many of those chunks
    // ended on a page (with restricted State groups, a segment), and the
    // prompts they carried.
    std::uint64_t yielding_chunks{0};
    std::uint64_t yielding_chunks_on_page{0};
    std::uint64_t carried_prompts{0};
    // The P role's requests a plan left incomplete: each later chunk of
    // theirs is a resident's.
    std::set<std::string> prefilling;
    // With KV cache events: per rank, the blocks the feed reports stored,
    // and how many stored events the first rank's feed carried.
    // Per rank, the (medium, block) pairs its KV event feed has out.
    std::vector<std::set<std::pair<KvEventMedium, std::uint64_t>>> kv_stored_blocks;
    std::uint64_t kv_stored_events{0};

    int Rand(int lo, int hi_exclusive) { return std::uniform_int_distribution<int>(lo, hi_exclusive - 1)(rng); }
    double Uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
    // A request's place in submission order: ids are "r" and a counter.
    static int Serial(const std::string& id) { return std::stoi(id.substr(1)); }

    // Drains every rank's KV event feed after a plan, per medium: a removal
    // names a block the feed stored, no block is stored twice without a
    // removal between, a Device block's parent is out on the Device and a
    // Host block's on either medium, and mirrored ranks report the same
    // events.
    void DrainKvEvents() {
        if (!knobs.kv_events) {
            return;
        }
        kv_stored_blocks.resize(schedulers.size());
        std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>> first_feed;
        for (std::size_t rank = 0; rank < schedulers.size(); ++rank) {
            std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>> feed;
            auto& out = kv_stored_blocks[rank];
            const auto is_out = [&](KvEventMedium medium, std::uint64_t hash) { return out.contains({medium, hash}); };
            for (const KvCacheEvent& event : schedulers[rank]->DrainKvEvents()) {
                if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
                    for (const std::uint64_t hash : removed->block_hashes) {
                        if (out.erase({removed->medium, hash}) == 0) {
                            throw std::logic_error("round " + std::to_string(round) +
                                                   ": a KV event removes a block never stored");
                        }
                        feed.emplace_back(false, removed->medium, hash);
                    }
                    continue;
                }
                const auto& stored = std::get<KvBlockStoredEvent>(event);
                if (const auto parent = stored.parent_block_hash) {
                    const bool closed =
                        stored.medium == KvEventMedium::kDevice
                            ? is_out(KvEventMedium::kDevice, *parent)
                            : is_out(KvEventMedium::kDevice, *parent) || is_out(KvEventMedium::kHost, *parent);
                    if (!closed) {
                        throw std::logic_error(
                            "round " + std::to_string(round) + ": a KV event stores a " +
                            (stored.medium == KvEventMedium::kDevice ? "Device" : "Host") +
                            " block whose parent is not out (on the Device: " +
                            (is_out(KvEventMedium::kDevice, *parent) ? "yes" : "no") +
                            ", on the Host: " + (is_out(KvEventMedium::kHost, *parent) ? "yes" : "no") + ")");
                    }
                }
                for (const std::uint64_t hash : stored.block_hashes) {
                    if (!out.insert({stored.medium, hash}).second) {
                        throw std::logic_error("round " + std::to_string(round) + ": a KV event stores a block twice");
                    }
                    feed.emplace_back(true, stored.medium, hash);
                }
                kv_stored_events += rank == 0 ? 1 : 0;
            }
            if (rank == 0) {
                first_feed = std::move(feed);
            } else if (feed != first_feed) {
                throw std::logic_error("round " + std::to_string(round) + ": mirrored ranks' KV event feeds differ");
            }
        }
    }

    ClosedLoop(unsigned seed, Role loop_role, bool mirrored_ranks, LoopKnobs loop_knobs)
        : rng(seed), role(loop_role), mirrored(mirrored_ranks), knobs(std::move(loop_knobs)), clear_rng(seed + 3) {
        // value_or's argument is evaluated either way: the draw is made.
        write_back = knobs.write_back.value_or(Rand(0, 2) == 0);
        if (role != Role::kP) {
            overlap_depth = 1;
            mixed = role == Role::kFused && Rand(0, 2) == 0;
            const int retraction = Rand(0, 4);
            capacity_retraction = retraction == 1;
            const std::int32_t forced_prefill_interval = role == Role::kD ? 3 : -3;
            force_retraction_interval = std::vector<std::int32_t>{0, 0, 3, forced_prefill_interval}[retraction];
            if (knobs.force_retraction_interval.has_value()) {
                capacity_retraction = false;
                force_retraction_interval = *knobs.force_retraction_interval;
            }
        } else {
            overlap_depth = Rand(0, 2);
            // From a stream of its own, so the seed keeps its other draws.
            std::mt19937 policy_rng(seed + 1);
            deferred = role == Role::kP && std::uniform_int_distribution<int>(0, 1)(policy_rng) == 1;
            grant_probability =
                std::vector<double>{0.05, 0.2, 0.7}[std::uniform_int_distribution<std::size_t>(0, 2)(policy_rng)];
        }
        if (role == Role::kFused && !write_back) {
            // From a stream of its own, so the seed keeps its other draws:
            // half the write-through seeds hold pinned Host stores back.
            std::mt19937 hold_rng(seed + 2);
            if (std::uniform_int_distribution<int>(0, 1)(hold_rng) == 1) {
                hold_plans = std::vector<std::int32_t>{1, 2, 4, 8,
                                                       32}[std::uniform_int_distribution<std::size_t>(0, 4)(hold_rng)];
                hold_blocks =
                    std::vector<std::int32_t>{1, 4, 16, 64}[std::uniform_int_distribution<std::size_t>(0, 3)(hold_rng)];
            }
        }
        const std::int32_t history_block = Rand(0, 2) == 0 ? kP : kP / 2;
        // Restricted State groups require in-forward checkpoints.
        const bool in_forward = knobs.in_forward.value_or(Rand(0, 2) == 0) || knobs.state_grain > 1;
        const std::int32_t host_pages = std::vector<std::int32_t>{9, 17, 33}[Rand(0, 3)];
        kv_shards = std::vector<std::int32_t>{1, 2, 4, 8}[Rand(0, 4)];
        const std::int32_t device_pages = knobs.device_pages_override.value_or(
            std::vector<std::int32_t>{24, 40, 64}[Rand(0, 3)] * knobs.device_pages_factor);
        // A parent holds at least one history block per shard.
        const std::int32_t packing = std::max(4, kv_shards);
        SchedulerConfig cfg{};
        cfg.role = role;
        cfg.prefix_cache_evict_policy = knobs.eviction_policy;
        cfg.kv_cache_proactive_eviction_watermark = knobs.eviction_watermark;
        cfg.kv_cache_proactive_eviction_fraction = knobs.eviction_fraction;
        if (knobs.eviction_policy == "gds") cfg.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
        if (role == Role::kP) {
            cfg.decode_allocation_policy = deferred ? SchedulerConfig::DecodeAllocationPolicy::kDeferred
                                                    : SchedulerConfig::DecodeAllocationPolicy::kEarly;
        }
        cfg.prefix_granularity = kP;
        cfg.device_allocator.total_pages = device_pages;
        cfg.host_allocator.total_pages = host_pages;
        cfg.disable_l2_cache = false;
        cfg.host_write_policy =
            write_back ? SchedulerConfig::HostWritePolicy::kWriteBack : SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = knobs.chunk_budget > 0 ? knobs.chunk_budget : 48;
        cfg.max_batch_size = 6;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_kv_cache_events = knobs.kv_events;
        cfg.decode_input_tokens = 1;
        cfg.overlap_schedule_depth = overlap_depth;
        cfg.enable_mixed_prefill_decode = mixed;
        cfg.state_checkpoint_in_forward = in_forward || knobs.drop_short_prompt_ends;
        cfg.drop_short_prompt_end_checkpoints = knobs.drop_short_prompt_ends;
        cfg.demote_superseded_state_checkpoints = knobs.demote;
        cfg.prefill_chunk_yield_tokens = knobs.yield_tokens;
        cfg.enable_short_prefill_first = knobs.short_prefill_first;
        cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "full_attention",
                                                    .block_granularity = history_block,
                                                    .total_pages = (device_pages - 1) * packing + 1,
                                                    .cache_blocks_per_lcm_block = packing,
                                                    .attn_kind = AttnKind::kFull,
                                                    .transfer_policy = CacheTransferPolicy::FullSuffix,
                                                    .shard_count = kv_shards});
        for (const std::string group_id : {"linear_attention_0", "linear_attention_1"}) {
            if (knobs.full_attention_only || knobs.history_and_window_only) {
                break;
            }
            cfg.cache_groups.push_back(CacheGroupConfig{.group_id = group_id,
                                                        .block_granularity = 0,
                                                        .total_pages = device_pages,
                                                        .attn_kind = AttnKind::kState,
                                                        .transfer_policy = CacheTransferPolicy::LatestSnapshot,
                                                        .checkpoint_granularity = std::max(1, knobs.state_grain)});
        }
        // Keep the existing random stream while covering ordinary and
        // replayable windows under both policies and mirrored rank plans.
        if ((seed % 3 == 0 && !knobs.full_attention_only && knobs.state_grain <= 1) || knobs.history_and_window_only) {
            cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "sliding",
                                                        .block_granularity = history_block,
                                                        .total_pages = (device_pages - 1) * 2 + 1,
                                                        .cache_blocks_per_lcm_block = 2,
                                                        .attn_kind = AttnKind::kSlidingWindow,
                                                        .sliding_window_tokens = 12,
                                                        .replayable = seed % 5 == 0 && !knobs.history_and_window_only,
                                                        .transfer_policy = CacheTransferPolicy::FullSuffix});
        }
        SetTestSnapshotPool(cfg);
        if (role != Role::kP && !capacity_retraction && force_retraction_interval == 0) {
            cfg.snapshot_allocator.total_pages = 1;
            cfg.max_retracted_requests = 0;
        } else if (role != Role::kP && force_retraction_interval != 0) {
            // Too small for some of the images the knob takes: those are
            // refused by their plan.
            cfg.snapshot_allocator.total_pages = 17;
            cfg.max_retracted_requests = 2;
            cfg.debug_force_retraction_interval = force_retraction_interval;
        }
        if (hold_plans > 0) {
            cfg.host_store_hold_max_plans = hold_plans;
            cfg.host_store_hold_max_blocks = hold_blocks;
        }
        if (knobs.disk_pages > 0) {
            cfg.disk_allocator.total_pages = knobs.disk_pages;
            const std::int32_t max_host_blocks = std::min<std::int32_t>(32, (host_pages - 1) * packing);
            cfg.disk_config = DiskConfig{
                .max_operations = 4,
                .max_blocks_per_operation = 32,
                .max_host_blocks = max_host_blocks,
                .max_write_host_blocks = max_host_blocks,
                .max_queued_cleanings = 64,
                .min_prefetch_tokens = 1,
                .wait_timeout_us = 1000,
                .ready_timeout_us = 1000,
            };
        }
        if (knobs.l3) {
            cfg.enable_l3_storage = true;
            cfg.storage_config = StorageConfig{
                .max_operations = 8,
                .max_keys_per_operation = 64,
                .max_host_blocks = std::min<std::int32_t>(32, (host_pages - 1) * packing),
                .metadata_entries = 256,
                .max_prefetch_tokens = 256,
                .min_prefetch_tokens = 1,
                .wait_timeout_us = 2000,
                .ready_timeout_us = 2000,
                .pressure_high = {8, 1048576, 1000},
                .pressure_low = {4, 524288, 500},
            };
        }
        schedulers.push_back(std::make_unique<Scheduler>(WithHostPackingFromDevice(cfg)));
        if (mirrored) {
            heap_perturbation.resize(256 * (seed + 1));
            schedulers.push_back(std::make_unique<Scheduler>(WithHostPackingFromDevice(cfg)));
        }
        for (int i = 0; i < 3; ++i) {
            std::vector<std::int32_t> system;
            const int length = Rand(3, 40);
            for (int j = 0; j < length; ++j) {
                system.push_back(Rand(2, 500));
            }
            systems.push_back(std::move(system));
        }
    }

    void ForgetHostWalks() {
        if (knobs.plain_host_walks) {
            CacheCoordinatorTestAccess::ForgetHostClosedWalks(SchedulerTestAccess::Coordinator(*schedulers[1]));
        }
    }

    void Advance(const ExecutionEvent& event) {
        ForgetHostWalks();
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            scheduler->Advance(event);
        }
    }

    // Every Host entry of a rank, in the index's order.
    std::vector<std::pair<CacheKey, CacheBlockLocation>> HostEntries(std::size_t rank) const {
        std::vector<std::pair<CacheKey, CacheBlockLocation>> entries;
        const CacheStore& store = SchedulerTestAccess::Coordinator(std::as_const(*schedulers[rank])).Store();
        for (const CacheGroup& group : store.Groups()) {
            group.Index().ForEachEntry(*store.HostPool(),
                                       [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& block) {
                                           entries.emplace_back(key, block.location);
                                       });
        }
        return entries;
    }

    cache::StorageDone CompleteStorage(std::uint32_t op_id) {
        const StorageOperation operation = storage_operations.at(op_id);
        storage_operations.erase(op_id);
        cache::StorageDone done{.op_id = op_id, .success = {}, .retired = true, .object_failures = {}};
        if (const auto* query = std::get_if<StorageQueryOperation>(&operation)) {
            for (const CacheKey& key : query->keys) {
                done.success.push_back(l3_objects.contains(key) ? 1 : 0);
                done.object_failures.push_back(0);
            }
        } else if (const auto* put = std::get_if<StoragePutOperation>(&operation)) {
            l3_objects.insert(put->keys.begin(), put->keys.end());
            done.success.assign(put->keys.size(), 1);
            done.object_failures.assign(put->keys.size(), 0);
        } else {
            for (std::size_t i = 0; i < std::get<StorageGetOperation>(operation).keys.size(); ++i) {
                const bool found = Uniform() >= 0.05;
                l3_read_blocks += found ? 1 : 0;
                done.success.push_back(found ? 1 : 0);
                done.object_failures.push_back(found ? 0 : 1);
            }
        }
        return done;
    }

    void TickStorage() {
        if (knobs.disk_pages <= 0 && !knobs.l3) {
            return;
        }
        storage_now_us += 250;
        ExecutionEvent tick;
        tick.With(cache::StorageTick{.now_us = storage_now_us,
                                     .allow_forward = true,
                                     .allow_storage = true,
                                     .pressure = StoragePressure{0, 0, 0}});
        Advance(tick);
    }

    void CheckInvariants() const {
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            const std::vector<std::string> violations = SchedulerInvariantViolations(*scheduler);
            if (!violations.empty()) {
                throw std::logic_error("round " + std::to_string(round) + ": " + violations.front());
            }
        }
    }

    // A flush (Device only, or Device and Host) can arrive between any two
    // plans with requests in flight. Its preflight must predict whether it
    // runs, alike on mirrored ranks.
    void MaybeFlush() {
        const double draw = std::uniform_real_distribution<double>(0.0, 1.0)(clear_rng);
        if (draw >= 0.04) {
            return;
        }
        const bool device_only = draw < 0.02;
        std::optional<bool> first_cleared;
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            const bool clearable = device_only ? scheduler->CanClearL1Cache() : scheduler->CanClearCache();
            const bool cleared = device_only ? scheduler->ClearL1Cache() : scheduler->ClearCache();
            if (clearable != cleared) {
                throw std::logic_error("round " + std::to_string(round) + ": the flush preflight mispredicted");
            }
            if (first_cleared && *first_cleared != cleared) {
                throw std::logic_error("round " + std::to_string(round) + ": mirrored ranks flushed apart");
            }
            first_cleared = cleared;
        }
        flushes += *first_cleared ? 1 : 0;
        DrainKvEvents();
        CheckInvariants();
    }

    // Once drained, a clear must leave every pool and tree empty.
    void ClearDrainedCache() {
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            if (!scheduler->CanClearCache() || !scheduler->ClearCache()) {
                throw std::logic_error("a drained scheduler refused to clear its cache");
            }
        }
        DrainKvEvents();
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            const std::vector<std::string> violations = ClearedCacheViolations(*scheduler);
            if (!violations.empty()) {
                throw std::logic_error("after the final clear: " + violations.front());
            }
        }
    }

    void Submit(int count) {
        std::vector<RequestSpec> specs;
        for (int c = 0; c < count; ++c) {
            std::vector<std::int32_t> user;
            const int length = Rand(1, 30);
            for (int j = 0; j < length; ++j) {
                user.push_back(Rand(2, 500));
            }
            const double draw = Uniform();
            std::vector<std::int32_t> tokens;
            if (draw < knobs.repeat_below && !live.empty()) {
                auto it = live.begin();
                std::advance(it, Rand(0, static_cast<int>(live.size())));
                tokens = it->second.prompt;
            } else if (draw < knobs.continue_below && !done.empty()) {
                const auto continued = static_cast<std::size_t>(Rand(0, static_cast<int>(done.size())));
                tokens = done[continued];
                if (knobs.conversations) {
                    done.erase(done.begin() + static_cast<std::ptrdiff_t>(continued));
                    tokens.resize(tokens.size() - std::min(tokens.size(), static_cast<std::size_t>(Rand(1, 5))));
                    tokens.insert(tokens.end(), user.begin(), user.end());
                } else if (knobs.extend_always || Uniform() < 0.5) {
                    tokens.insert(tokens.end(), user.begin(), user.end());
                }
            } else {
                tokens = systems[static_cast<std::size_t>(Rand(0, 3))];
                tokens.insert(tokens.end(), user.begin(), user.end());
            }
            const std::int32_t max_new = Rand(1, 10) * knobs.max_new_factor;
            // Room for the output beside the prompt.
            const auto max_prompt_tokens =
                static_cast<std::size_t>(std::max(1, schedulers[0]->MaxSingleRequestTokens() - max_new - 1));
            tokens.resize(std::min(tokens.size(), max_prompt_tokens));
            const std::string id = "r" + std::to_string(next_id++);
            specs.push_back(RequestSpec{.request_id = id, .tokens = tokens, .max_new_tokens = max_new});
            live[id] = Live{.prompt = tokens, .max_new = max_new};
        }
        for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
            scheduler->SubmitRequests(specs);
        }
    }

    // One result per planned row: an intermediate chunk an empty one, the
    // final chunk or a decode the sampled token. On the fused role a request
    // finishes on the landed token that reaches its limit, or by chance, while
    // the next decode may already be out; one finish in ten is an abort.
    void Land(const ExecutionPlan& plan) {
        ExecutionEvent results;
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr || batch->request_ids.empty()) {
            return;
        }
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
            if (state != live.end()) {
                state->second.computed = true;
            }
            if (role == Role::kP || state == live.end() || state->second.finished) {
                continue;  // a finished request's delayed row
            }
            state->second.out.push_back(token);
            if (static_cast<std::int32_t>(state->second.out.size()) >= state->second.max_new || Uniform() < 0.03) {
                state->second.finished = true;
                finishes.push_back(id);
            } else if (i >= batch->NumExtends()) {
                results.With(
                    forward::UpdateReserveNumTokens{.request_id = id, .reserve_num_tokens_in_next_schedule_event = 1});
            }
        }
        for (const std::string& id : finishes) {
            if (Uniform() < 0.1) {
                results.With(forward::Abort{.request_id = id});
            } else {
                results.With(forward::Finish{.request_id = id});
            }
        }
        Advance(results);
    }

    void DrainStopping(ExecutionEvent& events, bool& any) {
        for (auto it = stopping.begin(); it != stopping.end();) {
            if (Uniform() < 0.5) {
                events.With(pd::TransferStoppedEvent{*it});
                it = stopping.erase(it);
                any = true;
            } else {
                ++it;
            }
        }
    }

    void AbortLive(const std::string& id) {
        const auto it = live.find(id);
        const bool transfer_open = role == Role::kP || (it != live.end() && it->second.transferring);
        ExecutionEvent abort;
        abort.With(forward::Abort{.request_id = id});
        if (transfer_open) {
            abort.With(pd::FailedEvent{id});
        }
        Advance(abort);
        if (it != live.end()) {
            live.erase(it);
        }
        if (transfer_open) {
            stopping.insert(id);
        }
        ++aborts;
    }

    // The transfer peer: bootstraps waiting prompts, and acknowledges (or
    // fails) the hand-offs it was given. Under deferred decode allocation
    // it also allocates the admitted prompts' destinations, computed or not.
    void Peer(const ExecutionPlan* plan) {
        ExecutionEvent events;
        bool any = false;
        if (plan != nullptr && plan->remote_decode.has_value()) {
            for (const std::string& id : plan->remote_decode->request_ids) {
                if (deferred && !live[id].granted) {
                    throw std::logic_error("round " + std::to_string(round) + ": " + id +
                                           " sent its KV without a destination");
                }
                live[id].transferring = true;
                ++handoffs;
            }
        }
        for (auto& [id, state] : live) {
            if (!state.bootstrapped && Uniform() < 0.7) {
                events.With(pd::BootstrappedEvent{id});
                state.bootstrapped = true;
                any = true;
            }
            if (deferred && state.bootstrapped && !state.granted && !state.finished && Uniform() < grant_probability) {
                events.With(pd::DestinationReadyEvent{id});
                waiting_grants += state.computed ? 1 : 0;
                state.granted = true;
                any = true;
            }
            if (state.transferring && Uniform() < 0.5) {
                if (Uniform() < 0.1) {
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
        DrainStopping(events, any);
        if (any) {
            Advance(events);
        }
    }

    void PrefillPeer(const ExecutionPlan* plan) {
        ExecutionEvent events;
        bool any = false;
        if (plan != nullptr && plan->remote_prefill.has_value()) {
            for (const std::string& id : plan->remote_prefill->request_ids) {
                live[id].transferring = true;
            }
        }
        for (auto& [id, state] : live) {
            if (!state.bootstrapped && Uniform() < 0.7) {
                events.With(pd::BootstrappedEvent{id});
                state.bootstrapped = true;
                any = true;
            }
            if (!state.transferring || Uniform() >= 0.5) {
                continue;
            }
            state.transferring = false;
            any = true;
            if (Uniform() < 0.1) {
                events.With(pd::FailedEvent{id});
                stopping.insert(id);
                state.finished = true;
                continue;
            }
            const std::int32_t token = ++next_token;
            events.With(pd::RemotePrefillDoneEvent{id, token});
            state.out.push_back(token);
            ++handoffs;
            if (static_cast<std::int32_t>(state.out.size()) >= state.max_new) {
                events.With(forward::Finish{.request_id = id});
                state.finished = true;
            }
        }
        DrainStopping(events, any);
        if (any) {
            Advance(events);
        }
    }

    void Peers(const ExecutionPlan* plan) {
        if (role == Role::kP) {
            Peer(plan);
        } else if (role == Role::kD) {
            PrefillPeer(plan);
        }
    }

    // Each rank builds the round's plan; the plan's cache ops are checked and
    // their ACKs scheduled.
    ExecutionPlan NextPlan() {
        ForgetHostWalks();
        ExecutionPlan plan = schedulers[0]->NextExecutionPlan(
            Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
        for (std::size_t rank = 1; rank < schedulers.size(); ++rank) {
            if (!(schedulers[rank]->NextExecutionPlan(
                      Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false}) == plan)) {
                throw std::logic_error("the mirrored schedulers planned apart at round " + std::to_string(round));
            }
        }
        if (knobs.plain_host_walks) {
            if (HostEntries(0) != HostEntries(1)) {
                throw std::logic_error("round " + std::to_string(round) +
                                       ": the Host holds other blocks when every prefix is walked in full");
            }
            for (std::size_t rank = 0; rank < schedulers.size(); ++rank) {
                host_walk_visits[rank] += TierTransferManagerTestAccess::LastPendingStoreBoundaryVisits(
                    SchedulerTestAccess::TierTransfers(*schedulers[rank]));
            }
        }
        DrainKvEvents();
        if (round % kInvariantCheckRounds == 0) {
            CheckInvariants();
        }
        if (role == Role::kP) {
            // The prompts waiting for their destination are exactly the
            // computed live ones without one; none under early allocation.
            const auto waiting = static_cast<std::size_t>(std::ranges::count_if(live, [this](const auto& entry) {
                return deferred && entry.second.computed && !entry.second.granted && !entry.second.finished;
            }));
            for (const std::unique_ptr<Scheduler>& scheduler : schedulers) {
                if (scheduler->AwaitingDestinationSize() != waiting) {
                    throw std::logic_error("round " + std::to_string(round) + ": " +
                                           std::to_string(scheduler->AwaitingDestinationSize()) +
                                           " prompts wait for their destination, not " + std::to_string(waiting));
                }
            }
            waiting_plans += waiting > 0 ? 1 : 0;
            // Deferred: a computed prompt that has its destination goes
            // out with this plan. Its remote decode takes no block, so it
            // never waits for one.
            for (const auto& [id, state] : live) {
                if (deferred && state.computed && state.granted && !state.transferring && !state.finished &&
                    !(plan.remote_decode.has_value() && std::ranges::count(plan.remote_decode->request_ids, id) > 0)) {
                    throw std::logic_error("round " + std::to_string(round) + ": " + id +
                                           " has its destination and its KV was not sent");
                }
            }
        }
        std::vector<std::pair<std::uint32_t, Kind>> ops;
        just_retracted.clear();
        bool restores = false;
        for (const Operation& operation : plan.Operations()) {
            const auto* cache_operation = std::get_if<CacheOperation>(&operation);
            if (cache_operation == nullptr) {
                continue;
            }
            if (const auto* store = std::get_if<WriteBackBatch>(cache_operation)) {
                for (std::size_t op = 0; op < store->op_ids.size(); ++op) {
                    {
                        INFO("round " << round << ": a write-back pinned a Device source");
                        CHECK_FALSE((write_back && store->source_pinned[op]));
                    }
                    for (std::size_t row = 0; row < store->src_pages[op].size(); ++row) {
                        // A page's bucket is (page id - 1) % shard_count; the
                        // history group is group 0, the State groups unsharded.
                        const std::int32_t shards = store->group_ids[op][row] == 0 ? kv_shards : 1;
                        {
                            INFO("round " << round << ": a copy crosses buckets");
                            CHECK((store->src_pages[op][row] - 1) % shards == (store->dst_pages[op][row] - 1) % shards);
                        }
                    }
                    ops.emplace_back(store->op_ids[op], Kind::kWriteBack);
                }
            } else if (const auto* load = std::get_if<LoadBackBatch>(cache_operation)) {
                for (const std::uint32_t op_id : load->op_ids) {
                    ops.emplace_back(op_id, Kind::kLoad);
                }
            } else if (const auto* snapshot = std::get_if<SnapshotStoreBatch>(cache_operation)) {
                for (const std::uint32_t op_id : snapshot->op_ids) {
                    ops.emplace_back(op_id, Kind::kSnapshot);
                }
                if (knobs.abort_retracting) {
                    just_retracted.insert(just_retracted.end(), snapshot->request_ids.begin(),
                                          snapshot->request_ids.end());
                }
            } else if (const auto* restore = std::get_if<SnapshotRestoreBatch>(cache_operation)) {
                for (const std::uint32_t op_id : restore->op_ids) {
                    ops.emplace_back(op_id, Kind::kRestore);
                }
                if (knobs.abort_retracting) {
                    just_retracted.insert(just_retracted.end(), restore->request_ids.begin(),
                                          restore->request_ids.end());
                }
                restores = true;
            } else if (const auto* disk = std::get_if<DiskOperation>(cache_operation)) {
                if (disk->kind == DiskOpKind::kWrite) {
                    ops.emplace_back(disk->op_id, Kind::kDiskWrite);
                    ++disk_writes;
                } else {
                    ops.emplace_back(disk->op_id, Kind::kDiskRead);
                    ++disk_reads;
                }
            } else if (const auto* storage = std::get_if<StorageOperation>(cache_operation)) {
                // A cancel completes nothing: the operation it names still does.
                if (!std::holds_alternative<StorageCancelOperation>(*storage)) {
                    const auto op_id =
                        static_cast<std::uint32_t>(std::visit([](const auto& op) { return op.op_id; }, *storage));
                    storage_operations.emplace(op_id, *storage);
                    ops.emplace_back(op_id, Kind::kStorage);
                }
            }
        }
        const ForwardBatch* batch = FindForwardBatch(plan);
        const bool runs_forward = batch != nullptr && !batch->request_ids.empty();
        if (role == Role::kP && runs_forward) {
            // At most one prefill is left incomplete, the head of line, and
            // it runs last: the completing prefills form a prefix of the
            // batch, whole prompts run beside its chunk included.
            std::optional<std::size_t> incomplete;
            for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                if (batch->extend_prefix_lens[i] + batch->input_lengths[i] < batch->prefill_lengths[i]) {
                    if (incomplete) {
                        throw std::logic_error("round " + std::to_string(round) +
                                               ": two prefills were left incomplete");
                    }
                    incomplete = i;
                }
            }
            if (!CompletingPrefillsFormAPrefix(*batch)) {
                throw std::logic_error("round " + std::to_string(round) +
                                       ": a completing prefill runs after the incomplete one");
            }
            if (incomplete) {
                // The prompts its chunk carried: first chunks admitted after
                // it -- beside a resident's chunk, which otherwise admits
                // nothing behind it, every one; beside a new prompt's, those
                // submitted after it.
                const std::string& holder = batch->request_ids[*incomplete];
                const bool resident = prefilling.contains(holder);
                std::uint64_t carried = 0;
                for (std::size_t i = 0; i < *incomplete; ++i) {
                    const std::string& id = batch->request_ids[i];
                    carried += !prefilling.contains(id) && (resident || Serial(id) > Serial(holder)) ? 1 : 0;
                }
                if (carried > 0) {
                    ++yielding_chunks;
                    carried_prompts += carried;
                    // A page, or a restricted State group's whole segment.
                    const std::int32_t end = batch->extend_prefix_lens[*incomplete] + batch->input_lengths[*incomplete];
                    if (end % std::max(kP, knobs.state_grain) == 0) {
                        ++yielding_chunks_on_page;
                    }
                }
            }
            for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                if (incomplete && i == *incomplete) {
                    prefilling.insert(batch->request_ids[i]);
                } else {
                    prefilling.erase(batch->request_ids[i]);
                }
            }
        }
        // An op of a plan that only restores lands two to five plans late:
        // no forward fences it.
        const int earliest = restores && !runs_forward ? 2 : 0;
        const int latest = restores && !runs_forward ? 6 : 4;
        for (const auto& [op_id, kind] : ops) {
            // Mirrored: each rank draws when the op lands on it, the ACK
            // waits for the later.
            const int landing =
                mirrored ? std::max(Rand(earliest, latest), Rand(earliest, latest)) : Rand(earliest, latest);
            acks.push_back(Ack{.due = round + landing, .op_id = op_id, .kind = kind});
        }
        const HostCacheStats stats = schedulers[0]->GetHostCacheStats();
        if (stats.retraction_stores.image_refused != 0) {
            throw std::logic_error("round " + std::to_string(round) + ": a planned retraction image was refused");
        }
        if (write_back) {
            // The blocks evicted for the cache (by admission, watermark, stranded suffix
            // or restore, including reusable released inputs) add up to the drain's outcomes: a Host entry
            // already, carried by a store in flight, without Host room,
            // copied, or dropped as dead or as demoted; recopied and
            // cancelled blocks are among the copied ones. The counts are
            // cumulative, so the first round they differ ends the run.
            const TierTransferManager::WriteBackStats& eviction = stats.eviction_stores;
            std::uint64_t outcomes = eviction.host_cached + eviction.in_flight + eviction.no_placement +
                                     stats.dead_entries_not_written_back + stats.demoted_entries_not_written_back;
            for (const std::uint64_t blocks : eviction.blocks) {
                outcomes += blocks;
            }
            const std::uint64_t evicted =
                stats.device_evictions.admission.blocks + stats.device_evictions.watermark.blocks +
                stats.device_evictions.stranded_suffix.blocks + stats.device_evictions.restore.blocks +
                stats.device_evictions.request_reclaim_for_write_back;
            // Joint GDS can copy dependencies whose Device copies remain.
            // Every pre-reserved destination must produce exactly one copy;
            // physical removals therefore have a separate counter.
            if (knobs.eviction_policy == "gds") {
                const auto copies = std::accumulate(eviction.blocks.begin(), eviction.blocks.end(), std::uint64_t{0});
                if (copies != stats.gds_evictions.host_copies_reserved)
                    throw std::logic_error("reserved GDS copies differ from the drained transfers");
            }
            if (knobs.eviction_policy != "gds" && outcomes != evicted) {
                throw std::logic_error("round " + std::to_string(round) + ": the drain's outcomes add up to " +
                                       std::to_string(outcomes) + " blocks, the evictions for the cache to " +
                                       std::to_string(evicted));
            }
            if (runs_forward && batch->NumExtends() == 0 && eviction.ops > eviction_ops) {
                ++decode_only_write_backs;
            }
            eviction_ops = eviction.ops;
        }
        return plan;
    }

    // Random runs: the due ACKs one by one, in a random order, one in twenty
    // twice. Mirrored runs: in one batch, in (op id, kind) order, once.
    void Acknowledge(bool everything) {
        std::vector<Ack> due;
        std::erase_if(acks, [&](const Ack& ack) {
            if (!everything && ack.due > round) {
                return false;
            }
            due.push_back(ack);
            return true;
        });
        if (mirrored) {
            std::ranges::sort(due, {}, [](const Ack& ack) { return std::tuple{ack.op_id, ack.kind}; });
        } else {
            std::ranges::shuffle(due, rng);
        }
        ExecutionEvent batch;
        for (const Ack& ack : due) {
            const bool disk_op = ack.kind == Kind::kDiskWrite || ack.kind == Kind::kDiskRead;
            const int deliveries = !mirrored && !disk_op && ack.kind != Kind::kStorage && Uniform() < 0.05 ? 2 : 1;
            const bool disk_ok = !disk_op || everything || Uniform() >= 0.1;
            for (int delivery = 0; delivery < deliveries; ++delivery) {
                ExecutionEvent single;
                ExecutionEvent& event = mirrored ? batch : single;
                switch (ack.kind) {
                    case Kind::kWriteBack:
                        event.With(cache::WriteBackDone{.op_id = ack.op_id});
                        break;
                    case Kind::kLoad:
                        event.With(cache::LoadBackDone{.op_id = ack.op_id});
                        break;
                    case Kind::kSnapshot:
                        event.With(cache::SnapshotDone{.op_id = ack.op_id});
                        break;
                    case Kind::kRestore:
                        event.With(cache::RestoreDone{.op_id = ack.op_id});
                        break;
                    case Kind::kDiskWrite:
                    case Kind::kDiskRead:
                        event.With(cache::DiskDone{.op_id = ack.op_id, .success = disk_ok});
                        break;
                    case Kind::kStorage:
                        event.With(CompleteStorage(ack.op_id));
                        break;
                }
                if (!mirrored) {
                    Advance(single);
                }
            }
        }
        if (mirrored && !due.empty()) {
            Advance(batch);
        }
    }

    // Requests that left the scheduler; a finished prompt may come back as
    // the start of a later one.
    void Reap() {
        for (auto it = live.begin(); it != live.end();) {
            if (schedulers[0]->RequestTokenSize(it->first) == -1 && (it->second.finished || !it->second.transferring)) {
                if (it->second.finished) {
                    // With what the fused role generated: every landed token
                    // but the last was consumed. A conversation's next turn
                    // renders the reply anew, so it keeps the prompt alone.
                    std::vector<std::int32_t> sequence = it->second.prompt;
                    if (!it->second.out.empty() && !knobs.conversations) {
                        sequence.insert(sequence.end(), it->second.out.begin(), it->second.out.end() - 1);
                    }
                    if (done.size() < 20) {
                        done.push_back(std::move(sequence));
                    } else {
                        done[static_cast<std::size_t>(Rand(0, 20))] = std::move(sequence);
                    }
                }
                it = live.erase(it);
            } else {
                ++it;
            }
        }
    }

    void Run() {
        Submit(Rand(2, 6));
        for (round = 0; round < kRounds; ++round) {
            if (Uniform() < 0.3) {
                Submit(Rand(1, 4));
            }
            Peers(nullptr);
            TickStorage();
            pending.push_back(NextPlan());
            Peers(&pending.back());
            if (knobs.abort_retracting && !just_retracted.empty()) {
                for (const std::string& id : just_retracted) {
                    const auto it = live.find(id);
                    if (it == live.end() || it->second.finished || (retraction_aborts > 0 && Uniform() >= 0.5)) {
                        continue;
                    }
                    AbortLive(id);
                    ++retraction_aborts;
                }
            }
            // Now and then a live request is aborted: before its admission,
            // while it prefills (its admission's write-back maybe not
            // acknowledged yet), while its KV goes out, while it decodes or
            // while it waits to be restored; a fused run that has aborted none
            // by mid-run aborts at the first round from then on with a live
            // request.
            std::vector<std::string> abortable;
            for (const auto& [id, state] : live) {
                if (!state.finished) {
                    abortable.push_back(id);
                }
            }
            if (!abortable.empty() &&
                (Uniform() < 0.05 || (role == Role::kFused && aborts == 0 && round >= kRounds / 2))) {
                const std::string id = abortable[static_cast<std::size_t>(Rand(0, static_cast<int>(abortable.size())))];
                AbortLive(id);
            }
            while (static_cast<std::int32_t>(pending.size()) > overlap_depth) {
                Land(pending.front());
                pending.pop_front();
            }
            if (Uniform() < 0.1) {
                for (; !pending.empty(); pending.pop_front()) {
                    Land(pending.front());
                }
            }
            Reap();
            Acknowledge(/*everything=*/false);
            MaybeFlush();
        }
        // No new prompt: land what is out and acknowledge everything, round
        // after round, until every request left and a plan has nothing to run.
        for (; round < 10 * kRounds; ++round) {
            for (; !pending.empty(); pending.pop_front()) {
                Land(pending.front());
            }
            Acknowledge(/*everything=*/true);
            Peers(nullptr);
            TickStorage();
            const ExecutionPlan plan = NextPlan();
            Peers(&plan);
            Reap();
            const ForwardBatch* batch = FindForwardBatch(plan);
            const bool has_cache_operation = std::ranges::any_of(plan.Operations(), [](const Operation& operation) {
                return std::holds_alternative<CacheOperation>(operation);
            });
            if (live.empty() && stopping.empty() && (batch == nullptr || batch->request_ids.empty()) &&
                !has_cache_operation && !plan.remote_decode.has_value() && acks.empty()) {
                CheckInvariants();
                ClearDrainedCache();
                return;
            }
            pending.push_back(plan);
        }
        throw std::logic_error("the loop did not drain");
    }
};

struct YieldVariant {
    const char* test_name{""};
    const char* label{""};
    LoopKnobs knobs{};
};

const std::vector<YieldVariant>& PrefillChunkYieldVariants() {
    static const std::vector<YieldVariant> kVariants = [] {
        const LoopKnobs short_budget{
            .continue_below = 0.7, .extend_always = true, .chunk_budget = 24, .yield_tokens = 12};
        LoopKnobs short_budget_kv_events = short_budget;
        short_budget_kv_events.kv_events = true;
        LoopKnobs full_attention = short_budget;
        full_attention.full_attention_only = true;
        LoopKnobs short_budget_ranked = short_budget;
        short_budget_ranked.short_prefill_first = true;
        LoopKnobs short_budget_ranked_fill_only = short_budget_ranked;
        short_budget_ranked_fill_only.yield_tokens = 0;
        return std::vector<YieldVariant>{
            {"Drawn", "drawn", LoopKnobs{.yield_tokens = 24}},
            {"InForward", "in-forward", LoopKnobs{.in_forward = true, .yield_tokens = 24}},
            {"Budget24", "24-token budget", short_budget},
            {"Budget24KvEvents", "24-token budget, KV events", short_budget_kv_events},
            {"FullAttention", "full attention", full_attention},
            {"DrawnKvEvents", "drawn, KV events", LoopKnobs{.yield_tokens = 24, .kv_events = true}},
            {"RestrictedStateGroups", "restricted State groups", LoopKnobs{.yield_tokens = 24, .state_grain = 2 * kP}},
            {"ShortPrefillFirst", "short prefill first", LoopKnobs{.yield_tokens = 24, .short_prefill_first = true}},
            {"Budget24ShortPrefillFirst", "24-token budget, short prefill first", short_budget_ranked},
            {"Budget24ShortPrefillFirstNoYield", "24-token budget, short prefill first, no yield",
             short_budget_ranked_fill_only},
        };
    }();
    return kVariants;
}

}  // namespace

struct SeedRange {
    unsigned begin{0};
    unsigned end{0};
};

struct RoleSeedRange {
    Role role{Role::kP};
    SeedRange seeds{};
};

struct WatermarkCase {
    const char* name{""};
    const char* policy{""};
    Role role{Role::kP};
    SeedRange seeds{};
};

struct RoleWriteBackCase {
    const char* name{""};
    Role role{Role::kP};
    bool write_back{false};
};

struct HostSlruCase {
    const char* name{""};
    Role role{Role::kP};
    LoopKnobs groups{};
    SeedRange seeds{0, 16};
};

namespace {

template <std::size_t kShards>
consteval std::array<SeedRange, kShards> SplitSeedRange(SeedRange range) {
    static_assert(kShards > 0);
    if (range.end <= range.begin || (range.end - range.begin) % static_cast<unsigned>(kShards) != 0) {
        throw std::invalid_argument("seed range must divide evenly into non-empty shards");
    }
    const unsigned width = (range.end - range.begin) / static_cast<unsigned>(kShards);
    std::array<SeedRange, kShards> shards{};
    for (std::size_t i = 0; i < kShards; ++i) {
        const unsigned offset = static_cast<unsigned>(i) * width;
        shards[i] = SeedRange{range.begin + offset, range.begin + offset + width};
    }
    return shards;
}

constexpr SeedRange kPrefillRoleSeeds{0, 64};
constexpr SeedRange kMirroredPrefillSeeds{16, 48};
constexpr SeedRange kPrefillDropShortSeeds{0, 32};
constexpr SeedRange kFusedRoleSeeds{0, 64};
constexpr SeedRange kMirroredFusedSeeds{64, 80};
constexpr SeedRange kDecodeRoleSeeds{0, 32};

constexpr auto kPrefillRoleShards = SplitSeedRange<4>(kPrefillRoleSeeds);
constexpr auto kMirroredPrefillShards = SplitSeedRange<4>(kMirroredPrefillSeeds);
constexpr auto kPrefillDropShortShards = SplitSeedRange<4>(kPrefillDropShortSeeds);
constexpr auto kFusedRoleShards = SplitSeedRange<8>(kFusedRoleSeeds);
constexpr auto kMirroredFusedShards = SplitSeedRange<4>(kMirroredFusedSeeds);
constexpr auto kDecodeRoleShards = SplitSeedRange<4>(kDecodeRoleSeeds);

std::string SeedRangeName(const SeedRange& param) {
    return "Seeds" + std::to_string(param.begin) + "To" + std::to_string(param.end - 1);
}

std::string RoleSeedRangeName(const RoleSeedRange& param) {
    const std::string role_name = param.role == Role::kP ? "Prefill" : "Fused";
    return role_name + "Seeds" + std::to_string(param.seeds.begin) + "To" + std::to_string(param.seeds.end - 1);
}

std::string WatermarkCaseName(const WatermarkCase& param) {
    return param.name;
}

std::string RoleWriteBackCaseName(const RoleWriteBackCase& param) {
    return param.name;
}

std::string YieldVariantName(const std::size_t& param) {
    return PrefillChunkYieldVariants()[param].test_name;
}

}  // namespace

// Verifies that the union of each sharded suite's contiguous seed ranges draws
// every policy, shard count, deferred-allocation, retraction, and store-hold
// configuration that the shards guard conditionally per drawn bucket.
TEST_CASE("ClosedLoopRandomTest.SeedConfigurationsCoverAllPoliciesAndShards") {
    {
        std::map<std::int32_t, std::uint64_t> wb_seeds;
        std::uint64_t deferred_seeds = 0;
        for (unsigned seed = kPrefillRoleSeeds.begin; seed < kPrefillRoleSeeds.end; ++seed) {
            const ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/false, LoopKnobs{});
            if (loop.write_back) {
                ++wb_seeds[loop.kv_shards];
            }
            deferred_seeds += loop.deferred ? 1u : 0u;
        }
        for (const std::int32_t shards : {1, 2, 4, 8}) {
            {
                INFO("prefill shards " << shards);
                CHECK(wb_seeds[shards] > 0u);
            }
        }
        CHECK(deferred_seeds > 0u);
    }
    {
        std::map<std::int32_t, std::uint64_t> wb_seeds;
        for (unsigned seed = kMirroredPrefillSeeds.begin; seed < kMirroredPrefillSeeds.end; ++seed) {
            const ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/false, LoopKnobs{});
            if (loop.write_back) {
                ++wb_seeds[loop.kv_shards];
            }
        }
        for (const std::int32_t shards : {1, 2, 4, 8}) {
            {
                INFO("mirrored prefill shards " << shards);
                CHECK(wb_seeds[shards] > 0u);
            }
        }
    }
    {
        std::uint64_t wb_seeds = 0;
        for (unsigned seed = kPrefillDropShortSeeds.begin; seed < kPrefillDropShortSeeds.end; ++seed) {
            const ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/false, LoopKnobs{.drop_short_prompt_ends = true});
            wb_seeds += loop.write_back ? 1u : 0u;
        }
        CHECK(wb_seeds > 0u);
    }
    {
        std::map<std::int32_t, std::uint64_t> wb_seeds;
        std::uint64_t forced_retraction_seeds = 0;
        std::uint64_t held_seeds = 0;
        for (unsigned seed = kFusedRoleSeeds.begin; seed < kFusedRoleSeeds.end; ++seed) {
            const ClosedLoop loop(seed, Role::kFused, /*mirrored_ranks=*/false, LoopKnobs{});
            if (loop.write_back) {
                ++wb_seeds[loop.kv_shards];
            }
            forced_retraction_seeds += loop.force_retraction_interval != 0 ? 1u : 0u;
            held_seeds += loop.hold_plans > 0 ? 1u : 0u;
        }
        for (const std::int32_t shards : {1, 2, 4, 8}) {
            {
                INFO("fused shards " << shards);
                CHECK(wb_seeds[shards] > 0u);
            }
        }
        CHECK(forced_retraction_seeds > 0u);
        CHECK(held_seeds > 0u);
    }
    {
        std::uint64_t wb_seeds = 0;
        std::uint64_t forced_retraction_seeds = 0;
        std::uint64_t held_seeds = 0;
        for (unsigned seed = kMirroredFusedSeeds.begin; seed < kMirroredFusedSeeds.end; ++seed) {
            const ClosedLoop loop(seed, Role::kFused, /*mirrored_ranks=*/false, LoopKnobs{});
            wb_seeds += loop.write_back ? 1u : 0u;
            forced_retraction_seeds += loop.force_retraction_interval != 0 ? 1u : 0u;
            held_seeds += loop.hold_plans > 0 ? 1u : 0u;
        }
        CHECK(wb_seeds > 0u);
        CHECK(forced_retraction_seeds > 0u);
        CHECK(held_seeds > 0u);
    }
}

class PrefillRoleClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<SeedRange> {};

// 64 seeds (sharded across four 16-seed ranges), each of its own
// configuration, acknowledged op by op. Without prefill_chunk_yield_tokens no
// chunk gives way, but whole prompts still fill the budget a chunk leaves.
const auto kPrefillRoleClosedLoopTestCases =
    scheduler_test::NamedCases<PrefillRoleClosedLoopTest::ParamType>(kPrefillRoleShards, SeedRangeName);

PARAMETERIZED_TEST_CASE(PrefillRoleClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    // Per write policy and shard count: the eviction write-backs and the
    // prefix loads the runs made.
    std::map<std::pair<bool, std::int32_t>, std::pair<std::uint64_t, std::uint64_t>> exercised;
    std::map<std::int32_t, std::uint64_t> wb_seeds;
    std::uint64_t deferred_seeds = 0;
    std::uint64_t aborts = 0;
    std::uint64_t handoffs = 0;
    std::uint64_t filled = 0;
    std::uint64_t waiting_plans = 0;
    std::uint64_t waiting_grants = 0;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/false, LoopKnobs{});
        if (loop.write_back) {
            ++wb_seeds[loop.kv_shards];
        }
        deferred_seeds += loop.deferred ? 1u : 0u;
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " overlap "
                     << loop.overlap_depth << " shards " << loop.kv_shards << (loop.deferred ? " deferred" : " early"));
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        const Scheduler& scheduler = *loop.schedulers[0];
        CHECK(scheduler.HostPoolPinnedBlocks() == 0);
        CHECK(scheduler.CanClearCache());
        const HostCacheStats stats = scheduler.GetHostCacheStats();
        auto& [write_backs, loads] = exercised[{loop.write_back, loop.kv_shards}];
        write_backs += stats.eviction_stores.ops;
        loads += stats.prefix_loads.ops;
        aborts += loop.aborts;
        handoffs += loop.handoffs;
        filled += loop.carried_prompts;
        waiting_plans += loop.waiting_plans;
        waiting_grants += loop.waiting_grants;
    }
    // Write-back evicted, wrote back and loaded back at every drawn shard count.
    for (const std::int32_t shards : {1, 2, 4, 8}) {
        if (wb_seeds[shards] == 0) {
            continue;
        }
        const auto& [write_backs, loads] = exercised[{true, shards}];
        {
            INFO("shards " << shards);
            CHECK(write_backs > 0u);
        }
        {
            INFO("shards " << shards);
            CHECK(loads > 0u);
        }
    }
    CHECK(aborts > 0u);
    CHECK(handoffs > 0u);
    {
        INFO("whole prompts filled the budget a chunk left");
        CHECK(filled > 0u);
    }
    // Under deferred allocation computed prompts waited for their
    // destinations and got them.
    if (deferred_seeds > 0) {
        CHECK(waiting_plans > 0u);
        CHECK(waiting_grants > 0u);
    }
}

class MirroredPrefillClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<SeedRange> {};

// 32 seeds (sharded across four 8-seed ranges), each driving two schedulers as
// the ranks of one replica. Seeds 16 to 47 draw write-back at every shard count.
const auto kMirroredPrefillClosedLoopTestCases =
    scheduler_test::NamedCases<MirroredPrefillClosedLoopTest::ParamType>(kMirroredPrefillShards, SeedRangeName);

PARAMETERIZED_TEST_CASE(MirroredPrefillClosedLoopTest, SchedulersPlanAlike, "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    // Per write policy and shard count: the eviction write-backs and the
    // prefix loads the runs made.
    std::map<std::pair<bool, std::int32_t>, std::pair<std::uint64_t, std::uint64_t>> exercised;
    std::map<std::int32_t, std::uint64_t> wb_seeds;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/true, LoopKnobs{});
        if (loop.write_back) {
            ++wb_seeds[loop.kv_shards];
        }
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " overlap "
                     << loop.overlap_depth << " shards " << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
        }
        const HostCacheStats stats = loop.schedulers[0]->GetHostCacheStats();
        auto& [write_backs, loads] = exercised[{loop.write_back, loop.kv_shards}];
        write_backs += stats.eviction_stores.ops;
        loads += stats.prefix_loads.ops;
    }
    // Write-back evicted, wrote back and loaded back at every drawn shard count.
    for (const std::int32_t shards : {1, 2, 4, 8}) {
        if (wb_seeds[shards] == 0) {
            continue;
        }
        const auto& [write_backs, loads] = exercised[{true, shards}];
        {
            INFO("shards " << shards);
            CHECK(write_backs > 0u);
        }
        {
            INFO("shards " << shards);
            CHECK(loads > 0u);
        }
    }
}

class PrefillRoleDroppingShortPromptEndsClosedLoopTest : public scheduler_test::Fixture,
                                                         public scheduler_test::Parameter<SeedRange> {};

// 32 seeds (sharded across four 8-seed ranges) of the P role with the
// in-forward checkpoints on and short prompts' ends dropped, each otherwise of
// its own configuration; every fourth drives two schedulers as the ranks of one
// replica.
const auto kPrefillRoleDroppingShortPromptEndsClosedLoopTestCases =
    scheduler_test::NamedCases<PrefillRoleDroppingShortPromptEndsClosedLoopTest::ParamType>(kPrefillDropShortShards,
                                                                                            SeedRangeName);

PARAMETERIZED_TEST_CASE(PrefillRoleDroppingShortPromptEndsClosedLoopTest, NeverRaisesAndDrains,
                        "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    // The eviction write-backs the write-back runs made.
    std::uint64_t write_backs = 0;
    std::uint64_t wb_seeds = 0;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        const bool mirrored = seed % 4 == 3;
        ClosedLoop loop(seed, Role::kP, mirrored, LoopKnobs{.drop_short_prompt_ends = true});
        wb_seeds += loop.write_back ? 1u : 0u;
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " overlap "
                     << loop.overlap_depth << " shards " << loop.kv_shards << (mirrored ? " mirrored" : ""));
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
        }
        write_backs += loop.schedulers[0]->GetHostCacheStats().eviction_stores.ops;
    }
    if (wb_seeds > 0) {
        CHECK(write_backs > 0u);
    }
}

class GdsHybridPressureClosedLoopTest : public scheduler_test::Fixture,
                                        public scheduler_test::Parameter<RoleSeedRange> {};

// 32 seeds per role (sharded across eight 8-seed role slices), mirrored ranks
// under GDS eviction with KV cache events.
const auto kGdsHybridPressureClosedLoopTestCases =
    scheduler_test::NamedCases<GdsHybridPressureClosedLoopTest::ParamType>(
        std::array{RoleSeedRange{Role::kP, {0, 8}}, RoleSeedRange{Role::kP, {8, 16}}, RoleSeedRange{Role::kP, {16, 24}},
                   RoleSeedRange{Role::kP, {24, 32}}, RoleSeedRange{Role::kFused, {0, 8}},
                   RoleSeedRange{Role::kFused, {8, 16}}, RoleSeedRange{Role::kFused, {16, 24}},
                   RoleSeedRange{Role::kFused, {24, 32}}},
        RoleSeedRangeName);

PARAMETERIZED_TEST_CASE(GdsHybridPressureClosedLoopTest, KeepsMirroredRanksAndWriteBackConsistent,
                        "ClosedLoopRandomTest") {
    const RoleSeedRange param = GetParam();
    std::uint64_t evicted = 0;
    std::uint64_t rejected = 0;
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/true,
                        LoopKnobs{.eviction_policy = "gds", .kv_events = true});
        INFO("GDS seed " << seed << " role " << static_cast<int>(param.role));
        REQUIRE_NOTHROW(loop.Run());
        for (const auto& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
            const auto stats = scheduler->GetHostCacheStats().gds_evictions;
            evicted += stats.evicted_units;
            rejected += stats.retention_rejections;
        }
    }
    CHECK(evicted > 0u);
    CHECK(rejected > 0u);
}

class EvictionWatermarkClosedLoopTest : public scheduler_test::Fixture,
                                        public scheduler_test::Parameter<WatermarkCase> {};

// 8 seeds per (eviction policy, role) shard, mirrored ranks with proactive
// eviction watermark enabled.
const auto kEvictionWatermarkClosedLoopTestCases =
    scheduler_test::NamedCases<EvictionWatermarkClosedLoopTest::ParamType>(
        std::array{WatermarkCase{"LruPrefill", "lru", Role::kP, {0, 8}},
                   WatermarkCase{"LruFused", "lru", Role::kFused, {0, 8}},
                   WatermarkCase{"GdsPrefill", "gds", Role::kP, {0, 8}},
                   WatermarkCase{"GdsFused", "gds", Role::kFused, {0, 8}}},
        WatermarkCaseName);

PARAMETERIZED_TEST_CASE(EvictionWatermarkClosedLoopTest, KeepsHybridRanksAndWriteBackConsistent,
                        "ClosedLoopRandomTest") {
    const WatermarkCase param = GetParam();
    std::uint64_t evicted = 0;
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        INFO(param.policy << " seed " << seed << " role " << static_cast<int>(param.role));
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/true,
                        LoopKnobs{.eviction_policy = param.policy,
                                  .kv_events = true,
                                  .eviction_watermark = 0.9,
                                  .eviction_fraction = 0.5});
        REQUIRE_NOTHROW(loop.Run());
        for (const auto& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
            evicted += scheduler->GetHostCacheStats().device_evictions.watermark.blocks;
        }
    }
    {
        INFO(param.policy);
        CHECK(evicted > 0u);
    }
}

class FusedRoleClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<SeedRange> {};

// 64 seeds (sharded across eight 8-seed ranges) of the fused role, each of its
// own configuration, acknowledged op by op.
const auto kFusedRoleClosedLoopTestCases =
    scheduler_test::NamedCases<FusedRoleClosedLoopTest::ParamType>(kFusedRoleShards, SeedRangeName);

PARAMETERIZED_TEST_CASE(FusedRoleClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    // Per write policy and shard count: the eviction write-backs and the
    // prefix loads the runs made.
    std::map<std::pair<bool, std::int32_t>, std::pair<std::uint64_t, std::uint64_t>> exercised;
    std::map<std::int32_t, std::uint64_t> wb_seeds;
    std::uint64_t total_wb_seeds = 0;
    std::uint64_t forced_retraction_seeds = 0;
    std::uint64_t images = 0;
    std::uint64_t restores = 0;
    std::uint64_t decode_only_write_backs = 0;
    std::uint64_t aborts = 0;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        ClosedLoop loop(seed, Role::kFused, /*mirrored_ranks=*/false, LoopKnobs{});
        if (loop.write_back) {
            ++wb_seeds[loop.kv_shards];
            ++total_wb_seeds;
        }
        forced_retraction_seeds += loop.force_retraction_interval != 0 ? 1u : 0u;
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " mixed " << loop.mixed
                     << " capacity retraction " << loop.capacity_retraction << " knob "
                     << loop.force_retraction_interval << " shards " << loop.kv_shards << " hold " << loop.hold_plans
                     << " plans " << loop.hold_blocks << " blocks");
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        const Scheduler& scheduler = *loop.schedulers[0];
        CHECK(scheduler.HostPoolPinnedBlocks() == 0);
        CHECK(scheduler.CanClearCache());
        const HostCacheStats stats = scheduler.GetHostCacheStats();
        auto& [write_backs, loads] = exercised[{loop.write_back, loop.kv_shards}];
        write_backs += stats.eviction_stores.ops;
        loads += stats.prefix_loads.ops;
        images += stats.retraction_stores.ops;
        restores += stats.restore_loads.ops;
        decode_only_write_backs += loop.decode_only_write_backs;
        aborts += loop.aborts;
    }
    // Write-back evicted, wrote back and loaded back at every drawn shard count.
    for (const std::int32_t shards : {1, 2, 4, 8}) {
        if (wb_seeds[shards] == 0) {
            continue;
        }
        const auto& [write_backs, loads] = exercised[{true, shards}];
        {
            INFO("shards " << shards);
            CHECK(write_backs > 0u);
        }
        {
            INFO("shards " << shards);
            CHECK(loads > 0u);
        }
    }
    if (forced_retraction_seeds > 0) {
        CHECK(images > 0u);
        CHECK(restores > 0u);
    }
    if (total_wb_seeds > 0) {
        CHECK(decode_only_write_backs > 0u);
    }
    CHECK(aborts > 0u);
}

class DecodeRoleClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<SeedRange> {};

// 32 seeds (sharded across four 8-seed ranges) of the D role: remote prefills
// land or fail, landed requests decode to their limit, capacity or forced
// retraction suspends decodes into the snapshot pool, and flushes arrive
// between plans.
const auto kDecodeRoleClosedLoopTestCases =
    scheduler_test::NamedCases<DecodeRoleClosedLoopTest::ParamType>(kDecodeRoleShards, SeedRangeName);

PARAMETERIZED_TEST_CASE(DecodeRoleClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    std::uint64_t retraction_seeds = 0;
    std::uint64_t wb_seeds = 0;
    std::uint64_t images = 0;
    std::uint64_t restores = 0;
    std::uint64_t write_backs = 0;
    std::uint64_t landings = 0;
    std::uint64_t aborts = 0;
    std::uint64_t flushes = 0;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        ClosedLoop loop(seed, Role::kD, /*mirrored_ranks=*/false, LoopKnobs{});
        retraction_seeds += loop.capacity_retraction || loop.force_retraction_interval != 0 ? 1u : 0u;
        wb_seeds += loop.write_back ? 1u : 0u;
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " capacity retraction "
                     << loop.capacity_retraction << " knob " << loop.force_retraction_interval << " shards "
                     << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        const Scheduler& scheduler = *loop.schedulers[0];
        CHECK(scheduler.HostPoolPinnedBlocks() == 0);
        const HostCacheStats stats = scheduler.GetHostCacheStats();
        images += stats.retraction_stores.ops;
        restores += stats.restore_loads.ops;
        write_backs += stats.eviction_stores.ops;
        landings += loop.handoffs;
        aborts += loop.aborts;
        flushes += loop.flushes;
    }
    CHECK(landings > 0u);
    CHECK(aborts > 0u);
    CHECK(flushes > 0u);
    if (retraction_seeds > 0) {
        CHECK(images > 0u);
        CHECK(restores > 0u);
    }
    if (wb_seeds > 0) {
        CHECK(write_backs > 0u);
    }
}

class MirroredFusedClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<SeedRange> {};

// 16 seeds (sharded across four 4-seed ranges) of the fused role, each driving
// two schedulers as the ranks of one replica.
const auto kMirroredFusedClosedLoopTestCases =
    scheduler_test::NamedCases<MirroredFusedClosedLoopTest::ParamType>(kMirroredFusedShards, SeedRangeName);

PARAMETERIZED_TEST_CASE(MirroredFusedClosedLoopTest, SchedulersPlanAlike, "ClosedLoopRandomTest") {
    const SeedRange seeds = GetParam();
    std::uint64_t wb_seeds = 0;
    std::uint64_t forced_retraction_seeds = 0;
    std::uint64_t write_backs = 0;
    std::uint64_t restores = 0;
    for (unsigned seed = seeds.begin; seed < seeds.end; ++seed) {
        ClosedLoop loop(seed, Role::kFused, /*mirrored_ranks=*/true, LoopKnobs{});
        wb_seeds += loop.write_back ? 1u : 0u;
        forced_retraction_seeds += loop.force_retraction_interval != 0 ? 1u : 0u;
        INFO("seed " << seed << (loop.write_back ? " write-back" : " write-through") << " mixed " << loop.mixed
                     << " capacity retraction " << loop.capacity_retraction << " knob "
                     << loop.force_retraction_interval << " shards " << loop.kv_shards << " hold " << loop.hold_plans
                     << " plans " << loop.hold_blocks << " blocks");
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
        }
        const HostCacheStats stats = loop.schedulers[0]->GetHostCacheStats();
        write_backs += stats.eviction_stores.ops;
        restores += stats.restore_loads.ops;
    }
    if (wb_seeds > 0) {
        CHECK(write_backs > 0u);
    }
    if (forced_retraction_seeds > 0) {
        CHECK(restores > 0u);
    }
}

class DemotionChainsClosedLoopTest : public scheduler_test::Fixture,
                                     public scheduler_test::Parameter<RoleWriteBackCase> {};

// Superseded checkpoint demotion on conversations: 16 seeds per role and
// write policy (one shard per pair), every fourth with mirrored ranks, with
// in-forward checkpoints and a Device four times the drawn size, so a
// conversation's checkpoints often outlive its next two turns; three prompts
// in four are a finished prompt's next turn. Under write-back the demoted
// entries an eviction drops count among the drain's outcomes.
const auto kDemotionChainsClosedLoopTestCases = scheduler_test::NamedCases<DemotionChainsClosedLoopTest::ParamType>(
    std::array{RoleWriteBackCase{"PrefillWriteThrough", Role::kP, false},
               RoleWriteBackCase{"PrefillWriteBack", Role::kP, true},
               RoleWriteBackCase{"FusedWriteThrough", Role::kFused, false},
               RoleWriteBackCase{"FusedWriteBack", Role::kFused, true}},
    RoleWriteBackCaseName);

PARAMETERIZED_TEST_CASE(DemotionChainsClosedLoopTest, NeverRaiseAndDrain, "ClosedLoopRandomTest") {
    const RoleWriteBackCase param = GetParam();
    std::uint64_t entries = 0;
    std::uint64_t dropped = 0;
    for (unsigned seed = 0; seed < 16; ++seed) {
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/seed % 4 == 3,
                        LoopKnobs{.demote = true,
                                  .write_back = param.write_back,
                                  .in_forward = true,
                                  .repeat_below = 0.05,
                                  .continue_below = 0.8,
                                  .conversations = true,
                                  .device_pages_factor = 4});
        INFO("seed " << seed << (param.role == Role::kP ? " P" : " fused")
                     << (param.write_back ? " write-back" : " write-through") << " shards " << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
        }
        const Scheduler& scheduler = *loop.schedulers[0];
        entries += scheduler.DemotedCheckpointEntries();
        dropped += scheduler.GetHostCacheStats().demoted_entries_not_written_back;
    }
    INFO((param.role == Role::kP ? "P" : "fused") << (param.write_back ? " write-back" : " write-through"));
    {
        INFO("the runs formed demotion chains");
        CHECK(entries > 0u);
    }
    if (param.write_back) {
        {
            INFO("and evicted demoted entries");
            CHECK(dropped > 0u);
        }
    } else {
        CHECK(dropped == 0u);
    }
}

class PrefillChunkYieldClosedLoopTest : public scheduler_test::Fixture,
                                        public scheduler_test::Parameter<std::size_t> {};

// prefill_chunk_yield_tokens on the P role, at half the chunk budget: 16
// seeds per variant (one shard per variant) -- drawn configurations;
// in-forward checkpoints; with a 24-token budget and prompts that mostly
// continue finished ones, State groups as drawn (also with the KV event feed
// checked after every plan) and full attention alone; drawn configurations
// with the KV event feed; restricted State groups of a two-page grain; and,
// with enable_short_prefill_first, drawn configurations and the 24-token
// budget, where new prompts and the fill follow the ranking, the latter also
// with no yield, where only the fill runs prompts beside a chunk -- every
// fourth with mirrored ranks. Besides draining with nothing pinned, no plan
// leaves two prefills incomplete or runs a completing prefill after the
// incomplete one (NextPlan), so every prompt carried beside a chunk that gave
// way completes in its round, ahead of that chunk. Such a chunk ends on a page
// unless a junction or the final-window rule cuts it; with full attention alone
// neither does, and restricted State groups end it on a whole segment.
const auto kPrefillChunkYieldClosedLoopTestCases =
    scheduler_test::NamedCases<PrefillChunkYieldClosedLoopTest::ParamType>(
        std::views::iota(std::size_t{0}, PrefillChunkYieldVariants().size()), YieldVariantName);

PARAMETERIZED_TEST_CASE(PrefillChunkYieldClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const YieldVariant& variant = PrefillChunkYieldVariants()[GetParam()];
    std::uint64_t yielding_chunks = 0;
    std::uint64_t on_page = 0;
    std::uint64_t carried = 0;
    std::uint64_t kv_stored_events = 0;
    for (unsigned seed = 0; seed < 16; ++seed) {
        ClosedLoop loop(seed, Role::kP, /*mirrored_ranks=*/seed % 4 == 3, variant.knobs);
        INFO(variant.label << " seed " << seed << (loop.write_back ? " write-back" : " write-through") << " overlap "
                           << loop.overlap_depth << " shards " << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK(scheduler->CanClearCache());
        }
        yielding_chunks += loop.yielding_chunks;
        on_page += loop.yielding_chunks_on_page;
        carried += loop.carried_prompts;
        kv_stored_events += loop.kv_stored_events;
    }
    INFO(variant.label);
    {
        INFO("whole prompts ran beside a chunk");
        CHECK(yielding_chunks > 0u);
    }
    CHECK(carried >= yielding_chunks);
    if (variant.knobs.full_attention_only || variant.knobs.state_grain > 1) {
        {
            INFO("every chunk that gave way ended on a page or segment");
            CHECK(on_page == yielding_chunks);
        }
    } else {
        CHECK(on_page > 0u);
    }
    if (variant.knobs.kv_events) {
        {
            INFO("the feed reported stored blocks");
            CHECK(kv_stored_events > 0u);
        }
    }
}

class DiskTierClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<RoleSeedRange> {};

// Local Disk under write-back: Host writes clean to Disk, Disk prefetches feed
// Host hits or expire under StorageTick, Disk completions fail randomly, and
// mid-run plus final clears leave all four pools empty.
const auto kDiskTierClosedLoopTestCases = scheduler_test::NamedCases<DiskTierClosedLoopTest::ParamType>(
    std::array{RoleSeedRange{Role::kFused, SeedRange{0, 8}}, RoleSeedRange{Role::kP, SeedRange{0, 8}}},
    RoleSeedRangeName);

PARAMETERIZED_TEST_CASE(DiskTierClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const RoleSeedRange param = GetParam();
    std::uint64_t writes = 0;
    std::uint64_t reads = 0;
    std::uint64_t flushes = 0;
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/seed % 4 == 0,
                        LoopKnobs{.write_back = true, .disk_pages = 33});
        INFO((param.role == Role::kP ? "P" : "fused") << " seed " << seed << " shards " << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK_FALSE(scheduler->StoragePending());
        }
        writes += loop.disk_writes;
        reads += loop.disk_reads;
        flushes += loop.flushes;
    }
    CHECK(writes > 0u);
    CHECK(reads > 0u);
    CHECK(flushes > 0u);
}

class RetractionAbortPressureClosedLoopTest : public scheduler_test::Fixture,
                                              public scheduler_test::Parameter<RoleSeedRange> {};

// High-pressure tight pool with short-prefill-first (fused), KV events, and
// same-step Retraction x Abort injection before SnapshotDone/RestoreDone land.
const auto kRetractionAbortPressureClosedLoopTestCases =
    scheduler_test::NamedCases<RetractionAbortPressureClosedLoopTest::ParamType>(
        std::array{RoleSeedRange{Role::kFused, SeedRange{0, 8}}, RoleSeedRange{Role::kFused, SeedRange{8, 16}},
                   RoleSeedRange{Role::kD, SeedRange{0, 8}}},
        [](const RoleSeedRange& param) {
            const std::string role = param.role == Role::kD ? "Decode" : "Fused";
            return role + "Seeds" + std::to_string(param.seeds.begin) + "To" + std::to_string(param.seeds.end - 1);
        });

PARAMETERIZED_TEST_CASE(RetractionAbortPressureClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const RoleSeedRange param = GetParam();
    std::uint64_t retraction_aborts = 0;
    std::uint64_t kv_stored = 0;
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/seed % 4 == 0,
                        LoopKnobs{.short_prefill_first = param.role == Role::kFused,
                                  .kv_events = true,
                                  .abort_retracting = true,
                                  .force_retraction_interval = param.role == Role::kD || seed % 2 == 0 ? 3 : -3,
                                  .device_pages_override = 20});
        INFO((param.role == Role::kD ? "D" : "fused")
             << " seed " << seed << (loop.write_back ? " write-back" : " write-through") << " shards "
             << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
        }
        retraction_aborts += loop.retraction_aborts;
        kv_stored += loop.kv_stored_events;
    }
    CHECK(retraction_aborts > 0u);
    CHECK(kv_stored > 0u);
}

class HostSlruClosedLoopTest : public scheduler_test::Fixture, public scheduler_test::Parameter<HostSlruCase> {};

const auto kHostSlruClosedLoopTestCases = scheduler_test::NamedCases<HostSlruClosedLoopTest::ParamType>(
    std::array{
        HostSlruCase{"FusedFullAttentionSeeds0To15", Role::kFused, LoopKnobs{.full_attention_only = true}, {0, 16}},
        HostSlruCase{"FusedFullAttentionSeeds16To31", Role::kFused, LoopKnobs{.full_attention_only = true}, {16, 32}},
        HostSlruCase{"FusedFullAttentionSeeds32To47", Role::kFused, LoopKnobs{.full_attention_only = true}, {32, 48}},
        HostSlruCase{"FusedSlidingWindowSeeds0To15", Role::kFused, LoopKnobs{.history_and_window_only = true}, {0, 16}},
        HostSlruCase{
            "FusedSlidingWindowSeeds16To31", Role::kFused, LoopKnobs{.history_and_window_only = true}, {16, 32}},
        HostSlruCase{
            "FusedSlidingWindowSeeds32To47", Role::kFused, LoopKnobs{.history_and_window_only = true}, {32, 48}},
        HostSlruCase{"FusedHybridSeeds0To15", Role::kFused, LoopKnobs{}, {0, 16}},
        HostSlruCase{"FusedHybridSeeds16To31", Role::kFused, LoopKnobs{}, {16, 32}},
        HostSlruCase{"FusedHybridSeeds32To47", Role::kFused, LoopKnobs{}, {32, 48}},
        HostSlruCase{"PrefillSlidingWindowSeeds0To15", Role::kP, LoopKnobs{.history_and_window_only = true}, {0, 16}},
        HostSlruCase{"PrefillSlidingWindowSeeds16To31", Role::kP, LoopKnobs{.history_and_window_only = true}, {16, 32}},
        HostSlruCase{
            "PrefillSlidingWindowSeeds32To47", Role::kP, LoopKnobs{.history_and_window_only = true}, {32, 48}}},
    [](const HostSlruCase& param) { return std::string{param.name}; });

// Host SLRU over an L3 store, with retractions, snapshot-pool restores,
// finishes and aborts, on two ranks: one reuses what its write-through drains
// learned of the Host prefixes they walked, the other walks every prefix in
// full. Reuse may only save visits: the ranks plan alike and hold the same
// Host blocks. Every Host row across all groups satisfies strict Host prefix
// closure (scheduler_invariants_oracle.h), whichever path registered it.
PARAMETERIZED_TEST_CASE(HostSlruClosedLoopTest, ReusedHostWalksChangeNoPlanAndNoEviction, "ClosedLoopRandomTest") {
    const HostSlruCase& param = GetParam();
    std::uint64_t retraction_stores = 0;
    std::uint64_t l3_read_blocks = 0;
    std::uint64_t aborts = 0;
    std::array<std::uint64_t, 2> visits{};
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        LoopKnobs knobs = param.groups;
        knobs.eviction_policy = "slru";
        knobs.write_back = false;
        knobs.max_new_factor = 6;
        knobs.l3 = true;
        knobs.plain_host_walks = true;
        knobs.abort_retracting = true;
        knobs.force_retraction_interval = std::array{0, 3, -3, 3}[seed % 4];
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/true, knobs);
        INFO(param.name << " seed " << seed << " knob " << loop.force_retraction_interval << " shards "
                        << loop.kv_shards << " hold " << loop.hold_plans << " plans " << loop.hold_blocks << " blocks");
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK_FALSE(scheduler->StoragePending());
        }
        retraction_stores += loop.schedulers[0]->GetHostCacheStats().retraction_stores.ops;
        l3_read_blocks += loop.l3_read_blocks;
        aborts += loop.aborts;
        for (std::size_t rank = 0; rank < visits.size(); ++rank) {
            visits[rank] += loop.host_walk_visits[rank];
        }
    }
    CHECK(l3_read_blocks > 0u);
    CHECK(aborts > 0u);
    {
        INFO("the drains reused what earlier ones learned");
        CHECK(visits[0] < visits[1]);
    }
    if (param.role != Role::kP) {
        CHECK(retraction_stores > 0u);
    }
}

class HostSlruWriteBackDiskClosedLoopTest : public scheduler_test::Fixture,
                                            public scheduler_test::Parameter<HostSlruCase> {};

const auto kHostSlruWriteBackDiskClosedLoopTestCases =
    scheduler_test::NamedCases<HostSlruWriteBackDiskClosedLoopTest::ParamType>(
        std::array{HostSlruCase{"FusedFullAttentionDiskSeeds0To15",
                                Role::kFused,
                                LoopKnobs{.full_attention_only = true, .disk_pages = 33},
                                {0, 16}},
                   HostSlruCase{"FusedFullAttentionDiskSeeds16To31",
                                Role::kFused,
                                LoopKnobs{.full_attention_only = true, .disk_pages = 33},
                                {16, 32}},
                   HostSlruCase{"FusedSlidingWindowDiskSeeds0To15",
                                Role::kFused,
                                LoopKnobs{.disk_pages = 33, .history_and_window_only = true},
                                {0, 16}},
                   HostSlruCase{"FusedSlidingWindowDiskSeeds16To31",
                                Role::kFused,
                                LoopKnobs{.disk_pages = 33, .history_and_window_only = true},
                                {16, 32}},
                   HostSlruCase{"FusedHybridDiskSeeds0To15", Role::kFused, LoopKnobs{.disk_pages = 33}, {0, 16}},
                   HostSlruCase{"FusedHybridDiskSeeds16To31", Role::kFused, LoopKnobs{.disk_pages = 33}, {16, 32}},
                   HostSlruCase{"PrefillHybridDiskSeeds0To15", Role::kP, LoopKnobs{.disk_pages = 33}, {0, 16}},
                   HostSlruCase{"PrefillHybridDiskSeeds16To31", Role::kP, LoopKnobs{.disk_pages = 33}, {16, 32}},
                   HostSlruCase{"FusedHybridWriteBackSeeds0To15", Role::kFused, LoopKnobs{}, {0, 16}},
                   HostSlruCase{"FusedHybridWriteBackSeeds16To31", Role::kFused, LoopKnobs{}, {16, 32}},
                   HostSlruCase{"FusedFullAttentionWriteBackRetractSeeds0To15",
                                Role::kFused,
                                LoopKnobs{.full_attention_only = true, .force_retraction_interval = 3},
                                {0, 16}},
                   HostSlruCase{"FusedFullAttentionWriteBackRetractSeeds16To31",
                                Role::kFused,
                                LoopKnobs{.full_attention_only = true, .force_retraction_interval = 3},
                                {16, 32}}},
        [](const HostSlruCase& param) { return std::string{param.name}; });

// Host SLRU under write-back eviction with Disk tier (cleaning, repair, reads)
// or Host-only write-back, plus forced retractions, snapshot restores, and aborts.
PARAMETERIZED_TEST_CASE(HostSlruWriteBackDiskClosedLoopTest, NeverRaisesAndDrains, "ClosedLoopRandomTest") {
    const HostSlruCase& param = GetParam();
    std::uint64_t disk_writes = 0;
    std::uint64_t disk_reads = 0;
    for (unsigned seed = param.seeds.begin; seed < param.seeds.end; ++seed) {
        LoopKnobs knobs = param.groups;
        knobs.eviction_policy = "slru";
        knobs.write_back = true;
        knobs.abort_retracting = true;
        ClosedLoop loop(seed, param.role, /*mirrored_ranks=*/seed % 4 == 0, knobs);
        INFO(param.name << " seed " << seed << " shards " << loop.kv_shards);
        try {
            loop.Run();
        } catch (const std::exception& error) {
            FAIL_CHECK("raised: " << error.what());
            continue;
        }
        for (const std::unique_ptr<Scheduler>& scheduler : loop.schedulers) {
            CHECK(scheduler->HostPoolPinnedBlocks() == 0);
            CHECK_FALSE(scheduler->StoragePending());
        }
        disk_writes += loop.disk_writes;
        disk_reads += loop.disk_reads;
    }
    if (param.groups.disk_pages > 0) {
        CHECK(disk_writes > 0u);
        CHECK(disk_reads > 0u);
    }
}
}  // namespace tokenspeed::test
