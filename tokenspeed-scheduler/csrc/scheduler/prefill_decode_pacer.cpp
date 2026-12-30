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

#include "scheduler/prefill_decode_pacer.h"

#include <algorithm>
#include <stdexcept>

#include "utils.h"

namespace tokenspeed {

// Standalone preconditions; SchedulerConfig::Validate() is the user-facing
// check that reports CLI flag names.
PrefillDecodePacer::PrefillDecodePacer(Config config) : config_{config} {
    if (config_.prefill_decode_interval < 0) {
        throw std::invalid_argument("PrefillDecodePacer: prefill_decode_interval must be >= 0");
    }
    if (config_.prefill_decode_min_interval < 0) {
        throw std::invalid_argument("PrefillDecodePacer: prefill_decode_min_interval must be >= 0");
    }
    if (config_.max_consecutive_prefill_rounds < 0) {
        throw std::invalid_argument("PrefillDecodePacer: max_consecutive_prefill_rounds must be >= 0");
    }
    if (config_.max_consecutive_prefill_rounds != 0 && config_.prefill_decode_interval == 0) {
        throw std::invalid_argument(
            "PrefillDecodePacer: max_consecutive_prefill_rounds requires prefill_decode_interval > 0");
    }
    if (config_.prefill_interval_min_decoding < 0) {
        throw std::invalid_argument("PrefillDecodePacer: prefill_interval_min_decoding must be >= 0");
    }
    if (config_.prefill_interval_min_decoding != 0 && config_.max_consecutive_prefill_rounds == 0) {
        throw std::invalid_argument(
            "PrefillDecodePacer: prefill_interval_min_decoding requires max_consecutive_prefill_rounds > 0");
    }
}

bool PrefillDecodePacer::CanSuspendWithOverduePrefill() const noexcept {
    return prefill_min_rounds_left_ == 0 && prefill_deferral_rounds_left_ > 0 && prefillSuspensionAllowed();
}

bool PrefillDecodePacer::IsPrefillOverdue(std::int32_t deferred_rounds) const {
    _assert(deferred_rounds >= 0, "PrefillDecodePacer: deferred_rounds must be >= 0");
    return config_.prefill_decode_interval > 0 && deferred_rounds >= config_.prefill_decode_interval;
}

bool PrefillDecodePacer::OwesDecodeRound(const RoundState& state) const {
    _assert(state.ready_decoding_count >= 0, "PrefillDecodePacer: ready_decoding_count must be >= 0");
    if (!intervalDecodingThresholdMet(state.ready_decoding_count)) {
        return prefillRunCappedBelowThreshold();
    }
    return prefill_min_rounds_left_ > 0 ||
           (prefill_deferral_rounds_left_ > 0 && !(prefillSuspensionAllowed() && state.has_overdue_prefill));
}

bool PrefillDecodePacer::AllowsEarlyPrefill(const RoundState& state) const {
    return !last_prefill_was_early_ && DecodeRoundsServed() > 0 &&
           intervalDecodingThresholdMet(state.ready_decoding_count) && OwesDecodeRound(state);
}

void PrefillDecodePacer::RecordRound(const RoundOutcome& outcome) noexcept {
    if (outcome.pushed_prefill) {
        // Credit one of every 16 decode rounds already served, so an early
        // batch does not restart the entire wait for a queued long prompt.
        const std::int32_t credit = outcome.early_prefill ? DecodeRoundsServed() / 16 : 0;
        prefill_deferral_rounds_left_ = config_.prefill_decode_interval - credit;
        last_prefill_was_early_ = outcome.early_prefill;
        prefill_min_rounds_left_ = config_.prefill_decode_min_interval;
    } else if (outcome.pushed_decode) {
        prefill_deferral_rounds_left_ = std::max(prefill_deferral_rounds_left_ - 1, 0);
        prefill_min_rounds_left_ = std::max(prefill_min_rounds_left_ - 1, 0);
    }
    if (config_.max_consecutive_prefill_rounds > 0) {
        // Decoding ends the run (even in mixed mode beside a prefill chunk),
        // and prefilling with no decode waiting stalls nothing. Reaching the
        // cap holds the interval until its decode rounds have been paid.
        if (outcome.pushed_decode || !outcome.decodes_waiting) {
            consecutive_prefill_rounds_ = 0;
        } else if (outcome.pushed_prefill && consecutive_prefill_rounds_ < config_.max_consecutive_prefill_rounds) {
            // Strict '<' keeps the saturating increment overflow-free even when cap == INT32_MAX.
            ++consecutive_prefill_rounds_;
        }
        if (outcome.pushed_prefill && consecutive_prefill_rounds_ >= config_.max_consecutive_prefill_rounds) {
            prefill_interval_held_ = true;
        } else if (prefill_deferral_rounds_left_ == 0) {
            prefill_interval_held_ = false;
        }
    }
}

bool PrefillDecodePacer::intervalDecodingThresholdMet(std::int32_t ready_decoding_count) const noexcept {
    return config_.prefill_interval_min_decoding == 0 || ready_decoding_count >= config_.prefill_interval_min_decoding;
}

bool PrefillDecodePacer::prefillRunCappedBelowThreshold() const noexcept {
    // Reachable only when prefill_interval_min_decoding > 0, which requires
    // max_consecutive_prefill_rounds > 0.
    return consecutive_prefill_rounds_ >= config_.max_consecutive_prefill_rounds;
}

bool PrefillDecodePacer::prefillSuspensionAllowed() const noexcept {
    return config_.max_consecutive_prefill_rounds == 0 ||
           (!prefill_interval_held_ && consecutive_prefill_rounds_ < config_.max_consecutive_prefill_rounds);
}

}  // namespace tokenspeed
