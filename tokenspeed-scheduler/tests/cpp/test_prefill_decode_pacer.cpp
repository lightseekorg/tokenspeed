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

#include "scheduler_test.h"

#include <string_view>
#include <string>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tokenspeed::test {
namespace {

constexpr PrefillDecodePacer::RoundState State(std::int32_t ready_decoding_count, bool has_overdue_prefill) {
    return PrefillDecodePacer::RoundState{
        .ready_decoding_count = ready_decoding_count,
        .has_overdue_prefill = has_overdue_prefill,
    };
}

constexpr PrefillDecodePacer::RoundOutcome PrefillOnly(bool decodes_waiting) {
    return PrefillDecodePacer::RoundOutcome{
        .pushed_prefill = true,
        .pushed_decode = false,
        .decodes_waiting = decodes_waiting,
    };
}

constexpr PrefillDecodePacer::RoundOutcome DecodeOnly() {
    return PrefillDecodePacer::RoundOutcome{
        .pushed_prefill = false,
        .pushed_decode = true,
        .decodes_waiting = true,
    };
}

constexpr PrefillDecodePacer::RoundOutcome MixedRound(bool decodes_waiting) {
    return PrefillDecodePacer::RoundOutcome{
        .pushed_prefill = true,
        .pushed_decode = true,
        .decodes_waiting = decodes_waiting,
    };
}

constexpr PrefillDecodePacer::RoundOutcome IdleRound(bool decodes_waiting) {
    return PrefillDecodePacer::RoundOutcome{
        .pushed_prefill = false,
        .pushed_decode = false,
        .decodes_waiting = decodes_waiting,
    };
}

// Model the decision as a property of the history. P holds a decode back,
// F has none waiting, M is mixed, D decodes, and I idles with work waiting.
// Five rounds suffice to hit the cap and pay the full three-decode interval.
TEST_CASE("PrefillDecodePacerTest.DecodeDebtMatchesModel") {
    constexpr std::string_view alphabet = "PFMDI";
    constexpr std::array actions{PrefillOnly(true), PrefillOnly(false), MixedRound(true), DecodeOnly(),
                                 IdleRound(true)};
    constexpr int depth = 5;
    constexpr int histories = [&] {
        int count = 1;
        for (int i = 0; i < depth; ++i) count *= actions.size();
        return count;
    }();
    for (int history = 0; history < histories; ++history) {
        PrefillDecodePacer pacer({.prefill_decode_interval = 3,
                                  .prefill_decode_min_interval = 1,
                                  .max_consecutive_prefill_rounds = 2,
                                  .prefill_interval_min_decoding = 2});
        std::string trace;
        int code = history;
        for (int step = 0; step < depth; ++step) {
            const auto action = code % actions.size();
            code /= actions.size();
            trace += alphabet[action];
            pacer.RecordRound(actions[action]);
        }
        CAPTURE(trace);
        std::erase(trace, 'I');
        // A capped run blocks overdue suspension until three consecutive
        // decode-only rounds have paid it off, even if a new prefill ran.
        const auto paid = trace.rfind("DDD");
        const auto capped = trace.rfind("PP");
        const bool held = capped != std::string::npos && (paid == std::string::npos || capped > paid);
        const bool owes = trace.find_first_of("PFM") != std::string::npos && !trace.ends_with("DDD");
        REQUIRE(pacer.OwesDecodeRound(State(1, true)) == trace.ends_with("PP"));
        REQUIRE(pacer.OwesDecodeRound(State(2, false)) == owes);
        REQUIRE(pacer.OwesDecodeRound(State(2, true)) == (held || (owes && !trace.ends_with("D"))));
    }
}

TEST_CASE("PrefillDecodePacerTest.DisabledByDefaultNeverOwesDecodes") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{}};
    CHECK_FALSE(pacer.Enabled());
    CHECK_FALSE(pacer.ResetsDeferredRoundsOnPrefill());
    CHECK_FALSE(pacer.IsPrefillOverdue(0));
    CHECK_FALSE(pacer.IsPrefillOverdue(10));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));

    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/true)));
}

TEST_CASE("PrefillDecodePacerTest.IntervalCountsDownOnDecodeAndResetsOnPrefill") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{.prefill_decode_interval = 3}};
    CHECK(pacer.Enabled());
    CHECK_FALSE(pacer.ResetsDeferredRoundsOnPrefill());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, false)));

    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, false)));

    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, false)));
    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, false)));
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, false)));

    // Extra decode rounds floor at zero without underflowing.
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, false)));

    // A prefill mid-countdown resets the full interval.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    pacer.RecordRound(DecodeOnly());
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    for (int i = 0; i < 3; ++i) {
        CHECK(pacer.OwesDecodeRound(State(1, false)));
        pacer.RecordRound(DecodeOnly());
    }
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, false)));
}

TEST_CASE("PrefillDecodePacerTest.OverduePromptSuspendsUncappedInterval") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{.prefill_decode_interval = 2}};
    CHECK_FALSE(pacer.IsPrefillOverdue(0));
    CHECK_FALSE(pacer.IsPrefillOverdue(1));
    CHECK(pacer.IsPrefillOverdue(2));
    CHECK(pacer.IsPrefillOverdue(5));

    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));

    // Uncapped suspension stays allowed across arbitrarily many back-to-back prefills.
    for (int i = 0; i < 5; ++i) {
        pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
        CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
        CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    }

    // Once no prompt is overdue, the full interval is owed again.
    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
}

TEST_CASE("PrefillDecodePacerTest.MinIntervalEnforcesNonSuspendableFloor") {
    // Min interval alone (prefill_decode_interval = 0): nothing is ever overdue
    // and overdue flags cannot suspend it.
    PrefillDecodePacer min_only{PrefillDecodePacer::Config{.prefill_decode_min_interval = 2}};
    CHECK(min_only.Enabled());
    CHECK_FALSE(min_only.IsPrefillOverdue(0));
    CHECK_FALSE(min_only.IsPrefillOverdue(10));

    min_only.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(min_only.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    min_only.RecordRound(DecodeOnly());
    CHECK(min_only.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    min_only.RecordRound(DecodeOnly());
    CHECK_FALSE(min_only.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));

    // Combined N = 4, M = 2: first 2 rounds are non-suspendable, remaining 2
    // can be suspended by an overdue prompt.
    PrefillDecodePacer combined{PrefillDecodePacer::Config{
        .prefill_decode_interval = 4,
        .prefill_decode_min_interval = 2,
    }};
    combined.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    for (int i = 0; i < 2; ++i) {
        CHECK(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
        combined.RecordRound(DecodeOnly());
    }
    // Now M is 0 while N has 2 rounds left.
    CHECK_FALSE(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    CHECK(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    combined.RecordRound(DecodeOnly());
    CHECK_FALSE(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    CHECK(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    combined.RecordRound(DecodeOnly());
    CHECK_FALSE(combined.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));

    // M >= N: the full M rounds are owed without suspension.
    PrefillDecodePacer min_dominates{PrefillDecodePacer::Config{
        .prefill_decode_interval = 2,
        .prefill_decode_min_interval = 4,
    }};
    min_dominates.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    for (int i = 0; i < 4; ++i) {
        CHECK(min_dominates.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
        min_dominates.RecordRound(DecodeOnly());
    }
    CHECK_FALSE(min_dominates.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
}

TEST_CASE("PrefillDecodePacerTest.MaxConsecutivePrefillCapLocksIntervalUntilDebtPaid") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 3,
        .max_consecutive_prefill_rounds = 2,
    }};
    CHECK(pacer.Enabled());
    CHECK(pacer.ResetsDeferredRoundsOnPrefill());

    // First prefill with a decode waiting: run length 1 < cap 2, overdue may suspend.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));

    // Second consecutive prefill reaches cap 2 and latches the held interval.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));

    // First decode resets consecutive count to 0, yet the held lock MUST persist
    // until all 3 owed decode rounds are paid.
    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));

    // Once debt reaches 0, the held lock clears so the next run can suspend again.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
}

TEST_CASE("PrefillDecodePacerTest.CapOfOneHoldsOnFirstPrefillThatStallsADecode") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 2,
        .max_consecutive_prefill_rounds = 1,
    }};
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
}

TEST_CASE("PrefillDecodePacerTest.MinDecodingThresholdWaivesIntervalsUntilCapAndPreservesHeldDebt") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 3,
        .prefill_decode_min_interval = 2,
        .max_consecutive_prefill_rounds = 2,
        .prefill_interval_min_decoding = 3,
    }};

    // Prefill 1: run length 1 < cap 2. At/above T=3 both M and N apply; below
    // T=3 both N and M are waived.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/0, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/true)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/4, /*has_overdue_prefill=*/false)));

    // Prefill 2: reaches cap 2 and latches held interval. Even below T=3, one
    // decode round is forced and cannot be suspended by an overdue prompt.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/true)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));

    // The single forced decode ends the run: below T=3 no further decode is
    // owed, while deferral (2 left), min (1 left), and the held lock survive.
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));

    // When ready decodes rise back to T=3, the remaining held interval is owed
    // in full without suspension (even after M drops to 0).
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());  // deferral: 2 -> 1, min: 1 -> 0, held still true
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
    pacer.RecordRound(DecodeOnly());  // deferral: 1 -> 0, held clears
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));

    // Confirm held cleared: next single prefill past M allows overdue suspension at T=3.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    pacer.RecordRound(DecodeOnly());
    pacer.RecordRound(DecodeOnly());  // deferral = 1, min = 0, consecutive = 0, held = false
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));
}

TEST_CASE("PrefillDecodePacerTest.HeldIntervalSurvivesWaivedPrefillBelowThreshold") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 3,
        .max_consecutive_prefill_rounds = 2,
        .prefill_interval_min_decoding = 3,
    }};

    // Reach cap -> held = true, deferral = 3.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    // Forced decode below T -> consecutive = 0, deferral = 2, held stays true.
    pacer.RecordRound(DecodeOnly());
    // Waived prefill below T -> deferral resets to 3, consecutive = 1 < 2, held stays true.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    // Once T is met, all 3 rounds are owed without suspension.
    for (int i = 0; i < 3; ++i) {
        CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
        pacer.RecordRound(DecodeOnly());
    }
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));
}

TEST_CASE("PrefillDecodePacerTest.MixedModeResetsRunAndStartsIntervalWithoutLatchingCap") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 2,
        .prefill_decode_min_interval = 1,
        .max_consecutive_prefill_rounds = 1,
        .prefill_interval_min_decoding = 3,
    }};

    // Mixed rounds decode beside prefill, so even with cap=1 they never reach
    // the cap or latch the held lock, while still starting N and M.
    pacer.RecordRound(MixedRound(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));

    // After M=1 decode round, N still has 1 round left and is NOT held, so an
    // overdue prompt can suspend it.
    pacer.RecordRound(DecodeOnly());
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));

    // Repeated mixed rounds below T never force a decode round.
    for (int i = 0; i < 4; ++i) {
        pacer.RecordRound(MixedRound(/*decodes_waiting=*/true));
        CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/2, /*has_overdue_prefill=*/false)));
    }
}

TEST_CASE("PrefillDecodePacerTest.IdleRoundsAndNoWaitingDecodesBehaveAsSpecified") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 2,
        .max_consecutive_prefill_rounds = 2,
        .prefill_interval_min_decoding = 3,
    }};

    // Prefill with no decodes waiting starts the interval, resets the run, and
    // does not count toward the cap.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/false));
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/false));
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/false));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/false)));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/true)));

    // Start a run of 1 with decodes waiting.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    // An idle round while decodes wait preserves interval and run length.
    pacer.RecordRound(IdleRound(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/false)));

    // An idle round with no decodes waiting resets the run length while
    // preserving the owed interval.
    pacer.RecordRound(IdleRound(/*decodes_waiting=*/false));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/3, /*has_overdue_prefill=*/false)));

    // Because the idle round reset the run to 0, one prefill with decodes
    // waiting brings the run to 1 (not 2) and does not hit cap=2 yet.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/false)));
    // Second prefill hits cap=2.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/true)));

    // If all decodes leave and a prefill runs with decodes_waiting=false, the
    // run resets to 0 so below-T stops forcing a decode.
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/false));
    CHECK_FALSE(pacer.OwesDecodeRound(State(/*ready_decoding_count=*/1, /*has_overdue_prefill=*/false)));
}

TEST_CASE("PrefillDecodePacerTest.CanSuspendWithOverduePrefillMatchesDecisionGate") {
    const auto assert_gate_matches_decision = [](const PrefillDecodePacer& pacer, bool expected_can_suspend) {
        CHECK(pacer.CanSuspendWithOverduePrefill() == expected_can_suspend);
        for (const std::int32_t decodes : {0, 1, 4}) {
            const bool without_overdue = pacer.OwesDecodeRound(State(decodes, /*has_overdue_prefill=*/false));
            const bool with_overdue = pacer.OwesDecodeRound(State(decodes, /*has_overdue_prefill=*/true));
            if (!expected_can_suspend) {
                {
                    INFO("decodes=" << decodes);
                    CHECK(with_overdue == without_overdue);
                }
            } else {
                {
                    INFO("decodes=" << decodes);
                    CHECK(without_overdue);
                }
                {
                    INFO("decodes=" << decodes);
                    CHECK_FALSE(with_overdue);
                }
            }
        }
    };

    // Min-interval only: an overdue prompt can never suspend the floor.
    {
        PrefillDecodePacer pacer{PrefillDecodePacer::Config{.prefill_decode_min_interval = 2}};
        assert_gate_matches_decision(pacer, false);
        pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
        assert_gate_matches_decision(pacer, false);
        pacer.RecordRound(DecodeOnly());
        assert_gate_matches_decision(pacer, false);
    }

    // Combined interval=3 + min_interval=1 + cap=2: only true once min floor clears and before cap latches.
    {
        PrefillDecodePacer pacer{PrefillDecodePacer::Config{
            .prefill_decode_interval = 3,
            .prefill_decode_min_interval = 1,
            .max_consecutive_prefill_rounds = 2,
        }};
        assert_gate_matches_decision(pacer, false);

        pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
        assert_gate_matches_decision(pacer, false);  // min_interval floor active

        pacer.RecordRound(DecodeOnly());
        assert_gate_matches_decision(pacer, true);  // floor cleared, debt=2, suspension allowed

        pacer.RecordRound(DecodeOnly());
        assert_gate_matches_decision(pacer, true);  // debt=1

        pacer.RecordRound(DecodeOnly());
        assert_gate_matches_decision(pacer, false);  // debt=0

        // Two back-to-back prefills latch prefill_interval_held_, disabling suspension even after floor clears.
        pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
        pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
        pacer.RecordRound(DecodeOnly());
        assert_gate_matches_decision(pacer, false);
    }
}

TEST_CASE("PrefillDecodePacerTest.AcceptsMaxInt32CapWithoutPrematureHold") {
    PrefillDecodePacer pacer{PrefillDecodePacer::Config{
        .prefill_decode_interval = 2,
        .max_consecutive_prefill_rounds = std::numeric_limits<std::int32_t>::max(),
    }};
    pacer.RecordRound(PrefillOnly(/*decodes_waiting=*/true));
    CHECK(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/false)));
    CHECK_FALSE(pacer.OwesDecodeRound(State(1, /*has_overdue_prefill=*/true)));
}

TEST_CASE("PrefillDecodePacerTest.RejectsInvalidConfigAndRuntimePreconditions") {
    // Negative config values.
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{.prefill_decode_interval = -1}}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{.prefill_decode_min_interval = -1}}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{
                        .prefill_decode_interval = 2,
                        .max_consecutive_prefill_rounds = -1,
                    }}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{
                        .prefill_decode_interval = 2,
                        .max_consecutive_prefill_rounds = 1,
                        .prefill_interval_min_decoding = -1,
                    }}),
                    std::invalid_argument);

    // Cross-knob dependencies.
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{.max_consecutive_prefill_rounds = 1}}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{
                        .prefill_decode_min_interval = 2,
                        .max_consecutive_prefill_rounds = 1,
                    }}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{.prefill_interval_min_decoding = 2}}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{
                        .prefill_decode_interval = 4,
                        .prefill_interval_min_decoding = 2,
                    }}),
                    std::invalid_argument);
    CHECK_THROWS_AS((PrefillDecodePacer{PrefillDecodePacer::Config{
                        .prefill_decode_min_interval = 2,
                        .prefill_interval_min_decoding = 2,
                    }}),
                    std::invalid_argument);

    // Negative runtime observations.
    const PrefillDecodePacer valid{PrefillDecodePacer::Config{.prefill_decode_interval = 2}};
    CHECK_THROWS_AS(valid.IsPrefillOverdue(-1), std::runtime_error);
    CHECK_THROWS_AS(valid.OwesDecodeRound(State(/*ready_decoding_count=*/-1, /*has_overdue_prefill=*/false)),
                    std::runtime_error);
}

}  // namespace
}  // namespace tokenspeed::test
