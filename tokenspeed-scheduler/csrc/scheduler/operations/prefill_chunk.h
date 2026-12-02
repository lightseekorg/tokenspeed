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

#include "cache/coordinator/cache_coordinator.h"
#include "scheduler/types.h"

namespace tokenspeed {

// Production planning does not publish or retain anything. A positive offset
// requests a third State output; zero leaves the existing chunk-end producer.
struct CheckpointMaterializationPlan {
    enum class Producer { kNatural, kInterior };
    struct GroupOutput {
        std::int32_t extra_blocks;
        // Token intervals that must be published before history reclaim.
        std::int32_t history_begin;
        std::int32_t history_end;
        std::int32_t sink_end;
    };
    std::int32_t target_tokens;
    std::int32_t first_pos;
    std::int32_t chunk_tokens;
    std::int32_t checkpoint_offset;
    Producer producer;
    std::vector<GroupOutput> groups;
    bool NeedsExtraOutput() const { return checkpoint_offset > 0; }
    void ApplyOutputDemand(std::span<GroupDemand> demands) const {
        _assert(demands.size() == groups.size(), "checkpoint demands cover every cache group");
        for (std::size_t i = 0; i < demands.size(); ++i)
            if (auto* state = std::get_if<StateStep>(&demands[i].extent))
                state->checkpoint = groups[i].extra_blocks != 0;
    }
    CheckpointMaterializationPlan WithoutExtraOutput() const {
        _assert(NeedsExtraOutput(), "only an interior checkpoint needs output fallback");
        auto result = *this;
        result.chunk_tokens = target_tokens - first_pos;
        result.checkpoint_offset = 0;
        result.producer = Producer::kNatural;
        for (auto& group : result.groups) group.extra_blocks = 0;
        return result;
    }
};
CheckpointMaterializationPlan PlanCheckpointMaterialization(std::int32_t checkpoint, std::int32_t first_pos,
                                                            std::int32_t tokens, std::int32_t junction,
                                                            std::int32_t max_chunk_tokens,
                                                            std::int32_t prefix_granularity,
                                                            CheckpointProductionConfig production,
                                                            std::span<const CacheGroupConfig> groups);

// How a local prefill chunk is cut. A chunk is min(budget, unscheduled)
// shaped by what the cache groups need: a junction cut when a hit's KV
// coverage reached further than its state checkpoint; for replayable groups
// the re-fed window is debited from a hit chunk's budget and a prompt's final
// chunk is never shorter than the window (ChunkKeepingFinalWindow). On the P
// role a chunk that cannot finish may take a smaller budget so that whole
// prompts waiting behind it join its forward (YieldingChunkBudget). Every
// function here is pure token arithmetic on the coordinator's facts; the
// forward planner calls PrefillChunkTokens and never branches on a group kind
// itself.

// The page boundary before a long prompt's replay tail where a reusable
// State checkpoint is worth writing: a later prompt that resends this one or
// diverges after the boundary resumes there instead of at an earlier
// checkpoint. The tail is the final token, the prefix replay tokens and the
// largest replayable window, whichever is longest. Zero for a prompt within
// one chunk budget (a later prompt re-prefills it cheaply) and for a model
// without State groups. The forward that spans the boundary writes the
// state there (SchedulerConfig::state_checkpoint_in_forward); no chunk is cut.
// Restricted State groups instead save the last aligned segment entrance,
// including prompts that fit one chunk budget.
std::int32_t PrefillStateCheckpointTokens(const CacheCoordinator& coordinator, std::int32_t prompt_tokens,
                                          std::int32_t chunk_budget, std::int32_t prefix_replay_tokens);

// Chunk size that never leaves the prompt's final chunk shorter than
// replay_window: bounded replay narrows the model's decoder to the prompt's
// last window, which must therefore sit in one forward. A chunk that would
// leave 0 < remainder < replay_window is shortened so exactly replay_window
// tokens remain; when the whole remainder must go in one chunk and does not
// fit, 0 is returned and the request waits for a fresher budget. With
// replay_window 0 the chunk is returned unchanged.
std::int32_t ChunkKeepingFinalWindow(std::int32_t prefill_tokens, std::int32_t unscheduled, std::int32_t replay_window);

// Token count of a local prefill chunk starting at first_pos with the given
// unscheduled prompt, remaining round budget and pending junction (0 means
// none): a chunk is cut to end at the junction so the natural checkpoint it
// leaves coincides with KV already cached, and the next prompt resumes there.
// `resumes_hit` marks a hit's first chunk, whose re-fed replay window
// (CacheCoordinator::ReplayTokens) comes out of the budget before any new
// token. A junction inside the prompt's final replay window yields to the
// window rule: the chunk passes the junction rather than waiting for a chunk
// end that satisfies both. Returns 0 when no chunk fits this round's budget.
// For restricted State groups, nonterminal chunks contain whole checkpoint
// segments; a terminal remainder is carried whole whenever it fits.
std::int32_t PrefillChunkTokens(const CacheCoordinator& coordinator, std::int32_t first_pos, bool resumes_hit,
                                std::int32_t unscheduled, std::int32_t token_budget, std::int32_t junction_tokens);

// A local prefill chunk of `tokens` starting at first_pos, cut down to end
// on a prefix page boundary (SchedulerConfig::state_checkpoint_chunk_interval:
// the next chunk's admission may publish its live State there). A chunk that
// completes its prompt, one that ends at its junction and one without a page
// boundary past its start keep their end. Shortening a chunk only lengthens
// the remainder, so the final-window rule (ChunkKeepingFinalWindow) holds.
std::int32_t PageAlignedChunkTokens(const CacheCoordinator& coordinator, std::int32_t first_pos, std::int32_t tokens,
                                    std::int32_t unscheduled, std::int32_t junction_tokens);

// The round budget a local prefill chunk starting at first_pos takes when it
// gives way to whole prompts (SchedulerConfig::prefill_chunk_yield_tokens):
// `yield_tokens` is what those prompts take, replay included. A chunk that
// cannot finish its prompt within token_budget (`resumes_hit`: a hit's first
// chunk, whose replay window comes out of the budget) ends instead on the
// last alignment boundary at least yield_tokens before the budget's end --
// a page, or for restricted State groups a whole checkpoint segment -- so it
// gives up fewer than yield_tokens plus one boundary. The budget is returned
// unchanged when nothing is yielded, when the chunk finishes within it, and
// when the cut would leave less than one boundary (or MinPrefillChunkTokens)
// of new tokens.
std::int32_t YieldingChunkBudget(const CacheCoordinator& coordinator, std::int32_t first_pos, bool resumes_hit,
                                 std::int32_t unscheduled, std::int32_t token_budget, std::int32_t yield_tokens);

// Budget a fused mixed-mode decode batch leaves untouched so a pending local
// prefill can still advance: for replayable groups the replay window plus the
// larger of another window (a final chunk carried whole) and one prefix page;
// 0 otherwise. SchedulerConfig::Validate holds max_scheduled_tokens to it.
std::int32_t MinPrefillChunkTokens(const CacheCoordinator& coordinator);

}  // namespace tokenspeed
