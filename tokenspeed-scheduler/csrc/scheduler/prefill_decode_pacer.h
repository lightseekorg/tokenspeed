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

namespace tokenspeed {

// Tracks fused-role prefill/decode pacing state across rounds
// (docs/design/scheduler.md §3.3). Driven purely by per-round counts and
// outcomes so mirrored ranks stay identical without external coordination.
class PrefillDecodePacer {
public:
    struct Config {
        std::int32_t prefill_decode_interval{0};
        std::int32_t prefill_decode_min_interval{0};
        std::int32_t max_consecutive_prefill_rounds{0};
        std::int32_t prefill_interval_min_decoding{0};
    };

    struct RoundState {
        // Must always be initialized and >= 0; only affects pacing when
        // ReadsReadyDecodingCount() is true (callers may skip counting and pass
        // 0 otherwise).
        std::int32_t ready_decoding_count;
        bool has_overdue_prefill;
    };

    struct RoundOutcome {
        bool pushed_prefill;
        // The prefill is an early batch, run while decode rounds were owed.
        bool early_prefill;
        bool pushed_decode;
        // Only affects pacing when ReadsReadyDecodingCount() is true (callers
        // may pass false otherwise).
        bool decodes_waiting;
    };

    explicit PrefillDecodePacer(Config config);

    bool Enabled() const noexcept {
        return config_.prefill_decode_interval > 0 || config_.prefill_decode_min_interval > 0;
    }

    // True when ready_decoding_count and decodes_waiting affect pacing
    // (max_consecutive_prefill_rounds > 0). When false, callers may skip
    // counting and pass 0 / false (ready_decoding_count must still be
    // initialized and non-negative).
    bool ReadsReadyDecodingCount() const noexcept { return config_.max_consecutive_prefill_rounds > 0; }

    // With bounded suspension, each prompt's deferred count restarts when one
    // of its chunks runs so the deferral bound applies per chunk.
    bool ResetsDeferredRoundsOnPrefill() const noexcept { return config_.max_consecutive_prefill_rounds > 0; }

    // True only when an overdue waiting prompt could flip OwesDecodeRound from
    // true to false, allowing callers to skip scanning candidates otherwise.
    bool CanSuspendWithOverduePrefill() const noexcept;

    // True when a waiting prompt has been deferred at least
    // prefill_decode_interval rounds and may suspend the interval.
    bool IsPrefillOverdue(std::int32_t deferred_rounds) const;

    // True when this round owes decodes ahead of local prefill.
    bool OwesDecodeRound(const RoundState& state) const;

    // True when an early batch may run in a round that owes decodes: the last
    // prefill was a regular one, and a decode round has run since.
    bool AllowsEarlyPrefill(const RoundState& state) const;

    // Decode rounds of the current interval that have already run.
    std::int32_t DecodeRoundsServed() const noexcept {
        return config_.prefill_decode_interval - prefill_deferral_rounds_left_;
    }

    // Advances pacing counters from the completed round's outcome.
    void RecordRound(const RoundOutcome& outcome) noexcept;

private:
    bool intervalDecodingThresholdMet(std::int32_t ready_decoding_count) const noexcept;
    bool prefillRunCappedBelowThreshold() const noexcept;
    bool prefillSuspensionAllowed() const noexcept;

    const Config config_;
    // Reset by a prefill round, counted down by a decode-only round.
    std::int32_t prefill_deferral_rounds_left_{0};
    // Same countdown, but never suspended by an overdue prompt.
    std::int32_t prefill_min_rounds_left_{0};
    // Back-to-back prefill rounds that held a decode back (saturating at the cap).
    std::int32_t consecutive_prefill_rounds_{0};
    // True once a run hits the cap, blocking overdue suspension until the debt clears.
    bool prefill_interval_held_{false};
    // Only a regular prefill can enable another early batch.
    bool last_prefill_was_early_{false};
};

}  // namespace tokenspeed
