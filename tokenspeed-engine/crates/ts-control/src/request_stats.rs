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

//! Request lifecycle clocks and the per-request performance summary.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ts_metrics::PdPhase;

use crate::request::{FinishReason, RequestState};

/// First occurrences of the local PD lifecycle boundaries.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PdMilestone {
    Submitted,
    Bootstrapped,
    RemoteAdmitted,
    Planned,
    Scheduled,
    PromptDone,
    TransferDone,
    OutputPrepared,
}

/// Request-owned monotonic timestamps, collected independently of exporters.
#[derive(Debug, Clone)]
pub(crate) struct PdTimings {
    role: crate::output::Role,
    registered: Instant,
    pub(crate) submitted: Option<Instant>,
    pub(crate) bootstrapped: Option<Instant>,
    pub(crate) remote_admitted: Option<Instant>,
    pub(crate) planned: Option<Instant>,
    pub(crate) scheduled: Option<Instant>,
    pub(crate) prompt_done: Option<Instant>,
    pub(crate) transfer_done: Option<Instant>,
    pub(crate) output_prepared: Option<Instant>,
}

impl PdTimings {
    pub(crate) fn new(role: crate::output::Role, registered: Instant) -> Option<Box<Self>> {
        if role == crate::output::Role::Plain {
            return None;
        }
        Some(Box::new(Self {
            role,
            registered,
            submitted: None,
            bootstrapped: None,
            remote_admitted: None,
            planned: None,
            scheduled: None,
            prompt_done: None,
            transfer_done: None,
            output_prepared: None,
        }))
    }

    /// Stamp a boundary once and return only the phase it completes.
    pub(crate) fn mark(&mut self, milestone: PdMilestone, now: Instant) -> Option<(PdPhase, f64)> {
        self.mark_with(milestone, || now)
    }

    /// Observe KV arrival once, retaining the total and its completion/observation split.
    pub(crate) fn remote_kv_ready(
        &mut self,
        ready: Instant,
        observed: Instant,
    ) -> [Option<(PdPhase, f64)>; 3] {
        if self.transfer_done.is_some() {
            return [None; 3];
        }
        let total = self.mark(PdMilestone::TransferDone, observed);
        if self.role != crate::output::Role::Decode || ready < self.registered || ready > observed {
            return [total, None, None];
        }
        let completion = self
            .remote_admitted
            .and_then(|begin| ready.checked_duration_since(begin))
            .map(|duration| (PdPhase::DecodeKvReadyWait, duration.as_secs_f64()));
        [
            total,
            completion,
            Some((
                PdPhase::DecodeKvObservationWait,
                observed.duration_since(ready).as_secs_f64(),
            )),
        ]
    }

    /// `mark`, reading the clock only when the boundary is not yet stamped.
    pub(crate) fn mark_with(
        &mut self,
        milestone: PdMilestone,
        now: impl FnOnce() -> Instant,
    ) -> Option<(PdPhase, f64)> {
        let at = match milestone {
            PdMilestone::Submitted => &mut self.submitted,
            PdMilestone::Bootstrapped => &mut self.bootstrapped,
            PdMilestone::RemoteAdmitted => &mut self.remote_admitted,
            PdMilestone::Planned => &mut self.planned,
            PdMilestone::Scheduled => &mut self.scheduled,
            PdMilestone::PromptDone => &mut self.prompt_done,
            PdMilestone::TransferDone => &mut self.transfer_done,
            PdMilestone::OutputPrepared => &mut self.output_prepared,
        };
        if at.is_some() {
            return None;
        }
        let now = now();
        assert!(now >= self.registered, "PD milestone precedes registration");
        *at = Some(now);
        use crate::output::Role;
        let (phase, begin) = match (self.role, milestone) {
            (_, PdMilestone::Bootstrapped) => (PdPhase::BootstrapWait, self.submitted),
            (Role::Prefill, PdMilestone::Planned) => {
                (PdPhase::PrefillScheduleWait, self.bootstrapped)
            }
            (Role::Prefill, PdMilestone::Scheduled) => (PdPhase::PrefillDispatchWait, self.planned),
            (Role::Prefill, PdMilestone::PromptDone) => (PdPhase::Prefill, self.scheduled),
            (Role::Prefill, PdMilestone::TransferDone) => {
                (PdPhase::PrefillKvTransferTail, self.prompt_done)
            }
            (Role::Decode, PdMilestone::RemoteAdmitted) => {
                (PdPhase::DecodeKvReserveWait, self.bootstrapped)
            }
            (Role::Decode, PdMilestone::TransferDone) => {
                (PdPhase::DecodeKvArrivalWait, self.remote_admitted)
            }
            _ => return None,
        };
        begin.map(|begin| (phase, now.duration_since(begin).as_secs_f64()))
    }
}

/// Wall-clock seconds, the clock the request's `created_time` uses.
pub fn wall_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// A request's lifecycle timestamps, wall-clock seconds, 0 until reached.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestTimings {
    scheduled: f64,
    prefill_done: f64,
    first_token: f64,
    finish: f64,
    /// Rounds in which other requests' prefill interrupted this decode, and
    /// their seconds.
    preempt_count: i64,
    preempt_time: f64,
    preempted_last_step: bool,
}

impl RequestTimings {
    /// Its first forward dispatched.
    pub fn mark_scheduled(&mut self, now: f64) {
        if self.scheduled == 0.0 {
            self.scheduled = now;
        }
    }

    /// Its prompt completed; on a decode node, the remote KV and bootstrap
    /// token landed.
    pub fn mark_prefill_done(&mut self, now: f64) {
        if self.prefill_done == 0.0 {
            self.prefill_done = now;
        }
    }

    /// Its first output token existed; on a decode node, its first local
    /// decode output, or the bootstrap token when that token ends the
    /// request.
    pub fn mark_first_token(&mut self, now: f64) {
        if self.first_token == 0.0 {
            self.first_token = now;
        }
    }

    /// The lifecycle points and preemptions a trace carries, zero until
    /// reached: scheduled, prefill done, first token, preemption count and
    /// the seconds decode waited behind other requests' prefill.
    pub fn trace_points(&self) -> (f64, f64, f64, i64, f64) {
        (
            self.scheduled,
            self.prefill_done,
            self.first_token,
            self.preempt_count,
            self.preempt_time,
        )
    }

    /// A decode step took `step` seconds; `prefilling_others` when other
    /// requests prefilled in it. Each run of such steps counts once.
    pub fn record_decode_step(&mut self, step: f64, prefilling_others: bool) {
        if prefilling_others {
            if !self.preempted_last_step {
                self.preempt_count += 1;
            }
            self.preempt_time += step;
        }
        self.preempted_last_step = prefilling_others;
    }
}

/// Python's `repr` of a float in the ranges these lines print.
fn py_float(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

fn ms(end: f64, start: f64) -> f64 {
    if end > 0.0 && start > 0.0 {
        round((end - start) * 1e3, 2)
    } else {
        0.0
    }
}

/// The accepted tokens per verify a finished request averaged
/// (`accept_draft_tokens`): its tokens but the first over its verify rounds.
pub fn accept_draft_tokens(state: &RequestState) -> Option<f64> {
    (state.spec_verify_ct > 0)
        .then(|| (state.output_ids.len() as f64 - 1.0) / state.spec_verify_ct as f64)
}

/// `Req: {rid} Finish! Accept_num_tokens_avg: {avg}`.
pub fn accept_length_line(rid: &str, state: &RequestState) -> String {
    let average = accept_draft_tokens(state).map_or_else(|| "0".to_owned(), py_float);
    format!("Req: {rid} Finish! Accept_num_tokens_avg: {average}")
}

/// `Req: {rid} Finish! RequestStats(...)`, for a
/// request that ended at `finish` with `spec_num_tokens`-wide verify.
pub fn stats_line(
    rid: &str,
    state: &RequestState,
    timings: &RequestTimings,
    finish: f64,
    spec_num_tokens: Option<usize>,
) -> String {
    let prompt = state.prompt_len;
    let output = state.output_ids.len() as i64;
    // `first_token` is this role's first output, not a decode node's KV
    // landing. The decode window therefore excludes queue, prefill and the
    // wait for a decode execution permit; those are in TTFT and
    // `decode_wait_ms` instead.
    let decode_window = if timings.first_token > 0.0 {
        finish - timings.first_token
    } else {
        0.0
    };
    let decode_tps = if decode_window > 0.0 && output > 1 {
        round((output - 1) as f64 / decode_window, 1)
    } else {
        0.0
    };
    let (acc_len, acc_rate) = match (spec_num_tokens, accept_draft_tokens(state)) {
        (Some(width), Some(accepted)) => {
            let rate = if width > 1 {
                round((accepted - 1.0).max(0.0) / (width - 1) as f64, 4)
            } else {
                0.0
            };
            (py_float(round(accepted, 2)), py_float(rate))
        }
        _ => ("None".to_owned(), "None".to_owned()),
    };
    let status = if matches!(state.finished_reason, Some(FinishReason::Abort { .. })) {
        "aborted"
    } else {
        "finished"
    };
    let reason = state
        .finished_reason
        .as_ref()
        .map_or("unknown", FinishReason::wire_type);
    let hit_rate = if prompt > 0 {
        round(state.cached_tokens as f64 / prompt as f64, 4)
    } else {
        0.0
    };
    let created = state.created_time;
    // A decode node's remote prefill stamps `prefill_done` when the KV
    // lands, before its first decode dispatch stamps `scheduled`; the gap is
    // then decode admission wait, not prefill time. It is part of `ttft_ms`
    // and outside the decode window. Keep each direction under its own name
    // so no role prints a misleading negative.
    let gap = ms(timings.prefill_done, timings.scheduled);
    let (prefill_ms, decode_wait_ms) = if gap >= 0.0 {
        (gap.abs(), 0.0)
    } else {
        (0.0, -gap)
    };
    format!(
        "Req: {rid} Finish! RequestStats(status='{status}', reason='{reason}', \
         prompt_tokens={prompt}, cache_tokens={}, output_tokens={output}, cache_hit_rate={}, \
         queue_ms={}, prefill_ms={}, decode_wait_ms={}, ttft_ms={}, total_ms={}, \
         preempt_ms={}, preempt_count={}, decode_tps={}, acc_len={acc_len}, \
         acc_rate={acc_rate}, recv_ts={}, commit_ts={}, finish_ts={})",
        state.cached_tokens,
        py_float(hit_rate),
        py_float(ms(timings.scheduled, created)),
        py_float(prefill_ms),
        py_float(decode_wait_ms),
        py_float(ms(timings.first_token, created)),
        py_float(ms(finish, created)),
        py_float(round(timings.preempt_time * 1e3, 2)),
        timings.preempt_count,
        py_float(decode_tps),
        py_float(round(created, 3)),
        py_float(round(timings.scheduled, 3)),
        py_float(round(finish, 3)),
    )
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, time::Duration};

    use super::*;

    #[test]
    fn metric_phases_use_monotonic_first_milestones() {
        use crate::output::Role;
        use std::time::Duration;

        for (role, steps) in [
            (
                Role::Prefill,
                vec![
                    (PdMilestone::Submitted, 3, None),
                    (
                        PdMilestone::Bootstrapped,
                        200,
                        Some((PdPhase::BootstrapWait, 0.197)),
                    ),
                    (
                        PdMilestone::Planned,
                        211,
                        Some((PdPhase::PrefillScheduleWait, 0.011)),
                    ),
                    (
                        PdMilestone::Scheduled,
                        224,
                        Some((PdPhase::PrefillDispatchWait, 0.013)),
                    ),
                    (
                        PdMilestone::PromptDone,
                        309,
                        Some((PdPhase::Prefill, 0.085)),
                    ),
                    (
                        PdMilestone::TransferDone,
                        334,
                        Some((PdPhase::PrefillKvTransferTail, 0.025)),
                    ),
                    (PdMilestone::OutputPrepared, 340, None),
                ],
            ),
            (
                Role::Decode,
                vec![
                    (PdMilestone::Submitted, 3, None),
                    (
                        PdMilestone::Bootstrapped,
                        20,
                        Some((PdPhase::BootstrapWait, 0.017)),
                    ),
                    (
                        PdMilestone::RemoteAdmitted,
                        30,
                        Some((PdPhase::DecodeKvReserveWait, 0.01)),
                    ),
                    (
                        PdMilestone::TransferDone,
                        250,
                        Some((PdPhase::DecodeKvArrivalWait, 0.22)),
                    ),
                    (PdMilestone::Planned, 252, None),
                    (PdMilestone::Scheduled, 255, None),
                    (PdMilestone::OutputPrepared, 260, None),
                ],
            ),
        ] {
            let start = Instant::now();
            let mut timings = PdTimings::new(role, start).unwrap();
            for (milestone, ms, expected) in steps {
                let now = start + Duration::from_millis(ms);
                let actual = timings.mark(milestone, now);
                match (actual, expected) {
                    (Some((phase, seconds)), Some((expected_phase, expected_seconds))) => {
                        assert_eq!(phase, expected_phase);
                        assert!((seconds - expected_seconds).abs() < 1e-12);
                    }
                    (None, None) => {}
                    other => panic!("unexpected phase sample: {other:?}"),
                }
                assert_eq!(
                    timings.mark(milestone, now + Duration::from_millis(1)),
                    None
                );
                assert_eq!(
                    timings.mark_with(milestone, || panic!("clock read after the stamp")),
                    None
                );
            }
        }
    }

    #[test]
    fn absent_phase_starts_are_not_zero_samples_and_real_zero_is_preserved() {
        let start = Instant::now();
        let mut missing = PdTimings::new(crate::output::Role::Prefill, start).unwrap();
        assert_eq!(missing.mark(PdMilestone::TransferDone, start), None);
        assert_eq!(missing.transfer_done, Some(start));
        assert_eq!(missing.prompt_done, None);
        let mut zero = PdTimings::new(crate::output::Role::Prefill, start).unwrap();
        assert_eq!(zero.mark(PdMilestone::Submitted, start), None);
        assert_eq!(
            zero.mark(PdMilestone::Bootstrapped, start),
            Some((PdPhase::BootstrapWait, 0.0))
        );
        assert_eq!(zero.mark(PdMilestone::Bootstrapped, start), None);
        assert!(PdTimings::new(crate::output::Role::Plain, start).is_none());
    }

    #[test]
    fn decode_distinguishes_kv_completion_from_later_observation_once() {
        let start = Instant::now();
        let mut timings = PdTimings::new(crate::output::Role::Decode, start).unwrap();
        timings.mark(
            PdMilestone::RemoteAdmitted,
            start + Duration::from_millis(10),
        );
        let ready = start + Duration::from_millis(20);
        let observed = start + Duration::from_millis(50);
        assert_eq!(
            timings.remote_kv_ready(ready, observed),
            [
                Some((PdPhase::DecodeKvArrivalWait, 0.04)),
                Some((PdPhase::DecodeKvReadyWait, 0.01)),
                Some((PdPhase::DecodeKvObservationWait, 0.03)),
            ]
        );
        assert_eq!(
            timings.remote_kv_ready(ready, observed + Duration::from_millis(1)),
            [None; 3]
        );
        assert_eq!(timings.transfer_done, Some(observed));
    }

    #[test]
    fn invalid_kv_completion_keeps_the_observed_total_without_split_samples() {
        let start = Instant::now();
        let observed = start + Duration::from_millis(50);
        for ready in [
            start - Duration::from_millis(1),
            observed + Duration::from_millis(1),
        ] {
            let mut timings = PdTimings::new(crate::output::Role::Decode, start).unwrap();
            timings.mark(PdMilestone::RemoteAdmitted, start);
            assert_eq!(
                timings.remote_kv_ready(ready, observed),
                [Some((PdPhase::DecodeKvArrivalWait, 0.05)), None, None]
            );
        }
    }

    #[test]
    fn absent_remote_admission_does_not_hide_a_real_zero_observation_gap() {
        let start = Instant::now();
        let mut timings = PdTimings::new(crate::output::Role::Decode, start).unwrap();
        assert_eq!(
            timings.remote_kv_ready(start, start),
            [None, None, Some((PdPhase::DecodeKvObservationWait, 0.0))]
        );
        assert_eq!(timings.transfer_done, Some(start));
    }

    #[test]
    fn the_stats_line_is_the_python_repr() {
        let mut state = RequestState::new(vec![1, 2, 3, 4], 8, BTreeSet::new(), true, None, false);
        state.created_time = 100.0;
        state.cached_tokens = 2;
        state.output_ids = vec![5, 6, 7];
        state.spec_verify_ct = 2;
        state.finished_reason = Some(FinishReason::Length(3));
        let mut timings = RequestTimings::default();
        timings.mark_scheduled(100.5);
        timings.mark_prefill_done(100.75);
        timings.mark_first_token(100.75);
        timings.record_decode_step(0.25, true);
        timings.record_decode_step(0.25, true);
        timings.record_decode_step(0.25, false);
        assert_eq!(
            stats_line("r", &state, &timings, 101.0, Some(4)),
            "Req: r Finish! RequestStats(status='finished', reason='length', prompt_tokens=4, \
             cache_tokens=2, output_tokens=3, cache_hit_rate=0.5, queue_ms=500.0, \
             prefill_ms=250.0, decode_wait_ms=0.0, ttft_ms=750.0, total_ms=1000.0, \
             preempt_ms=500.0, preempt_count=1, decode_tps=8.0, acc_len=1.0, \
             acc_rate=0.0, recv_ts=100.0, commit_ts=100.5, finish_ts=101.0)"
        );
        assert_eq!(
            accept_length_line("r", &state),
            "Req: r Finish! Accept_num_tokens_avg: 1.0"
        );
    }

    #[test]
    fn decode_stats_report_the_kv_ready_gap_as_decode_wait() {
        let mut state = RequestState::new(vec![1, 2, 3, 4], 8, BTreeSet::new(), true, None, false);
        state.created_time = 100.0;
        state.cached_tokens = 2;
        state.output_ids = vec![5, 6, 7];
        state.spec_verify_ct = 2;
        state.finished_reason = Some(FinishReason::Length(3));
        let mut timings = RequestTimings::default();
        // D role: the KV lands, the first decode dispatches after a permit
        // wait, and the first local output follows. The wait is decode_wait
        // and TTFT, not the decode window.
        timings.mark_scheduled(100.5);
        timings.mark_prefill_done(100.25);
        timings.mark_first_token(100.75);
        assert_eq!(
            stats_line("r", &state, &timings, 101.25, Some(4)),
            "Req: r Finish! RequestStats(status='finished', reason='length', prompt_tokens=4, \
             cache_tokens=2, output_tokens=3, cache_hit_rate=0.5, queue_ms=500.0, \
             prefill_ms=0.0, decode_wait_ms=250.0, ttft_ms=750.0, total_ms=1250.0, \
             preempt_ms=0.0, preempt_count=0, decode_tps=4.0, acc_len=1.0, acc_rate=0.0, \
             recv_ts=100.0, commit_ts=100.5, finish_ts=101.25)"
        );
    }

    #[test]
    fn a_sub_rounding_gap_prints_zero_not_negative_zero() {
        let mut state = RequestState::new(vec![1, 2, 3, 4], 8, BTreeSet::new(), true, None, false);
        state.created_time = 100.0;
        state.output_ids = vec![5];
        let mut timings = RequestTimings::default();
        // The KV lands a fraction of a microsecond before the dispatch: the
        // gap rounds to -0.0, which must still print as 0.0.
        timings.mark_scheduled(100.5);
        timings.mark_prefill_done(100.5 - 1e-9);
        let line = stats_line("r", &state, &timings, 101.0, None);
        assert!(line.contains("prefill_ms=0.0,"), "{line}");
        assert!(!line.contains("-0.0"), "{line}");
    }
}
