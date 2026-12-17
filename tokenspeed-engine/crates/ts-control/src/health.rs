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

//! Business progress and idle real-forward checks for one logical replica.
//!
//! Native I/O owns each check's deadline; the control loop owns probe resources.
//! Only business commits update business evidence. Timed-out claimed probes keep
//! their ownership until ordinary forward and release resources have retired.

use std::{
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use tokio::sync::watch;

/// The host lifecycle for the generation tracked by health checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HealthLifecycle {
    /// Startup has yet to make the rank available.
    Starting,
    /// The rank is available if its required progress is current.
    Serving,
    /// A control operation has made the rank temporarily unavailable.
    Maintenance,
    /// A failure has made the rank permanently unavailable.
    Fatal,
}

/// A consistent view of lifecycle and progress for one rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HealthSnapshot {
    /// The rank's current serving lifecycle.
    pub lifecycle: HealthLifecycle,
    /// The generation used to accept or reject completions.
    pub epoch: u64,
    /// The last valid business completion in the current generation.
    pub last_business_success: Option<Instant>,
    /// The last heartbeat, or the start of the serving generation.
    pub last_loop_progress: Instant,
    /// The start of busy work or its latest successful business completion.
    /// `None` means there is no current business work to time.
    pub no_progress_since: Option<Instant>,
}

/// Serving generation shared with internal request provenance.
pub type HealthEpoch = u64;

/// Private control-loop work; never accepted from frontend request metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbeIntent {
    /// Process-local identity, never reused across generations.
    pub id: u64,
    /// Serving generation under which this check was created.
    pub epoch: u64,
    /// Fixed deadline chosen by the first caller, shared by every joined caller.
    pub deadline: Instant,
}

struct Check {
    intent: ProbeIntent,
    claimed: bool,
    failed: bool,
    compute_finished: Option<Instant>,
    result: watch::Sender<Option<bool>>,
}

/// Which evidence an idle probe can supply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeMode {
    Compute,
    Liveness,
}

struct State {
    mode: ProbeMode,
    snapshot: HealthSnapshot,
    /// Queue drain and heartbeats cannot clear a previously observed fault.
    fault_at: Option<Instant>,
    /// A D probe timed out without a confirmed stall. Block progress shortcuts
    /// across drains and maintenance, but allow another idle probe.
    idle_timeout_at: Option<Instant>,
    /// Business and probes may supply recovery, but only business is cached.
    recovery_success: Option<Instant>,
    next_probe_id: u64,
    check: Option<Check>,
}

/// CPU-only evidence and probe ownership, shared by the loop and native I/O.
pub struct Health {
    timeout: Duration,
    state: Mutex<State>,
}

impl Health {
    /// Starts unhealthy, sharing one timeout across progress, evidence and probes.
    ///
    /// # Panics
    ///
    /// Panics if `timeout` is zero.
    pub fn new(timeout: Duration, now: Instant) -> Self {
        assert!(!timeout.is_zero(), "health timeout must be positive");
        Self {
            timeout,
            state: Mutex::new(State {
                mode: ProbeMode::Compute,
                snapshot: HealthSnapshot {
                    lifecycle: HealthLifecycle::Starting,
                    epoch: 0,
                    last_business_success: None,
                    last_loop_progress: now,
                    no_progress_since: None,
                },
                fault_at: None,
                idle_timeout_at: None,
                recovery_success: None,
                next_probe_id: 0,
                check: None,
            }),
        }
    }

    /// Attached before the rank enters serving.
    pub(crate) fn set_probe_mode(&self, mode: ProbeMode) {
        self.state().mode = mode;
    }

    /// Each replica member validates its own progress clock. Only the owner
    /// checks the caller's deadline.
    pub(crate) fn liveness_available(&self, epoch: HealthEpoch) -> bool {
        let mut state = self.state();
        let now = Instant::now();
        self.observe_deadlines(&mut state, now);
        state.snapshot.epoch == epoch
            && self.progress_current(&state, now)
            && Self::recovered(&state)
    }

    /// Keeps headroom for the loop to publish its heartbeat while idle.
    pub fn idle_wait(&self, max_wait: Duration) -> Duration {
        max_wait.min(self.timeout / 2)
    }

    /// Returns the generation to tag a dispatch with.
    pub fn epoch(&self) -> u64 {
        self.state().snapshot.epoch
    }

    /// Copies business evidence without renewing it.
    pub fn snapshot(&self) -> HealthSnapshot {
        self.state().snapshot
    }

    /// Starts a new serving generation. Fatal is final; old probes still retire.
    pub fn mark_serving(&self, now: Instant) -> u64 {
        let mut state = self.state();
        if state.snapshot.lifecycle != HealthLifecycle::Fatal {
            Self::advance_epoch(&mut state, HealthLifecycle::Serving);
            state.snapshot.last_loop_progress = now;
        }
        state.snapshot.epoch
    }

    /// Invalidates evidence before maintenance work can block the control loop.
    pub fn begin_maintenance(&self) {
        let mut state = self.state();
        if matches!(
            state.snapshot.lifecycle,
            HealthLifecycle::Starting | HealthLifecycle::Serving
        ) {
            // Settle the serving interval before discarding its clocks.
            self.settle_deadlines(&mut state, Instant::now());
            Self::advance_epoch(&mut state, HealthLifecycle::Maintenance);
        }
    }

    /// Permanently marks this replica unavailable; late success cannot clear it.
    pub fn mark_fatal(&self) {
        let mut state = self.state();
        Self::invalidate_check(&mut state);
        state.snapshot.lifecycle = HealthLifecycle::Fatal;
        state.snapshot.last_business_success = None;
        state.snapshot.no_progress_since = None;
        state.recovery_success = None;
    }

    /// Updates control-loop progress, remembering an outage before renewing it.
    pub fn heartbeat(&self, now: Instant) {
        let mut state = self.state();
        if state.snapshot.lifecycle == HealthLifecycle::Serving {
            self.observe_deadlines(&mut state, now);
            state.snapshot.last_loop_progress = now;
        }
    }

    /// Starts timing business work, or stops timing it after remembering faults.
    /// Probe work must not call this publisher.
    pub fn observe_work(&self, now: Instant, has_work: bool) {
        let mut state = self.state();
        if state.snapshot.lifecycle == HealthLifecycle::Serving {
            if has_work {
                self.observe_deadlines(&mut state, now);
                state.snapshot.no_progress_since.get_or_insert(now);
            } else {
                self.settle_deadlines(&mut state, now);
                state.snapshot.no_progress_since = None;
            }
        }
    }

    /// Publishes only valid current-generation business commits.
    pub fn record_business_success(&self, epoch: u64, completed_at: Instant) {
        let mut state = self.state();
        if state.snapshot.lifecycle == HealthLifecycle::Serving && epoch == state.snapshot.epoch {
            let published_at = Instant::now();
            // Preserve real gaps before compute without inventing a busy fault
            // when timely compute was merely delayed on its way to publication.
            self.settle_deadlines(&mut state, completed_at);
            state.snapshot.last_business_success = Some(
                state
                    .snapshot
                    .last_business_success
                    .map_or(completed_at, |last| last.max(completed_at)),
            );
            state.recovery_success = Some(
                state
                    .recovery_success
                    .map_or(completed_at, |last| last.max(completed_at)),
            );
            if let Some(since) = &mut state.snapshot.no_progress_since {
                *since = (*since).max(completed_at);
            }
            // Current health and check deadlines use publication time, even if
            // the native runtime has not run the deadline task yet.
            self.observe_deadlines(&mut state, published_at);
            if state.idle_timeout_at.is_some_and(|at| completed_at > at) {
                state.idle_timeout_at = None;
            }
            // A D intent owns no rows. If business wins the scheduling race,
            // the owner cancels the superseded idle vote at the next relay.
            // P and fused compute still require their normal release fences.
            if state.check.as_ref().is_some_and(|check| {
                !check.claimed
                    || (state.mode == ProbeMode::Liveness
                        && check.intent.epoch == epoch
                        && check.result.borrow().is_none()
                        && !check.failed
                        && check.compute_finished.is_none()
                        && completed_at >= check.intent.deadline - self.timeout)
            }) && self.progress_current(&state, published_at)
                && Self::can_use_progress(&state)
            {
                if let Some(check) = state.check.take() {
                    check.result.send_replace(Some(true));
                }
            }
        }
    }

    /// Synchronous progress-only answer. Idle without fresh business needs a
    /// real forward through `check_forward`; reads never renew business time.
    pub fn check(&self, now: Instant) -> bool {
        let mut state = self.state();
        self.observe_deadlines(&mut state, now);
        self.progress_current(&state, now)
            && Self::can_use_progress(&state)
            && (state.snapshot.no_progress_since.is_some() || self.business_fresh(&state, now))
    }

    /// Joins one replica-local check. The native runtime owns its original
    /// deadline, independently of loop/GPU progress and of caller cancellation.
    pub async fn check_forward(self: &Arc<Self>) -> bool {
        let (mut result, timer) = {
            let mut state = self.state();
            let now = Instant::now();
            self.observe_deadlines(&mut state, now);
            if !self.progress_current(&state, now)
                || (state.mode == ProbeMode::Liveness && !Self::recovered(&state))
            {
                return false;
            }
            if let Some(check) = state.check.as_ref().filter(|check| {
                check.intent.epoch == state.snapshot.epoch && check.result.borrow().is_none()
            }) {
                (check.result.subscribe(), None)
            } else if Self::can_use_progress(&state) && self.business_fresh(&state, now) {
                return true;
            } else if state.snapshot.no_progress_since.is_some() {
                // Existing business gets its original no-progress budget; a
                // health query must never inject competing compute into it.
                return Self::can_use_progress(&state);
            } else if state.check.is_some() {
                // Terminal or old-generation claimed work still owns resources.
                // Without independent business evidence, wait for retirement.
                return false;
            } else {
                let intent = ProbeIntent {
                    id: state.next_probe_id,
                    epoch: state.snapshot.epoch,
                    deadline: now + self.timeout,
                };
                state.next_probe_id = state
                    .next_probe_id
                    .checked_add(1)
                    .expect("health probe id overflow");
                let (sender, receiver) = watch::channel(None);
                state.check = Some(Check {
                    intent,
                    claimed: false,
                    failed: false,
                    compute_finished: None,
                    result: sender,
                });
                (receiver, Some(intent))
            }
        };
        if let Some(intent) = timer {
            let health = self.clone();
            let mut timer_result = result.clone();
            tokio::spawn(async move {
                if tokio::time::timeout_at(
                    intent.deadline.into(),
                    timer_result.wait_for(Option::is_some),
                )
                .await
                .is_err()
                {
                    let mut state = health.state();
                    if state
                        .check
                        .as_ref()
                        .is_some_and(|check| check.intent == intent)
                    {
                        health.expire(&mut state, Instant::now());
                    }
                }
            });
        }
        let healthy = match result.wait_for(Option::is_some).await {
            Ok(result) => (*result).unwrap_or(false),
            Err(_) => false,
        };
        healthy
    }

    /// A proposal rides the input relay without reserving scheduler resources.
    pub(crate) fn pending_probe(&self) -> Option<ProbeIntent> {
        let state = self.state();
        let check = state.check.as_ref()?;
        (!check.claimed && state.snapshot.no_progress_since.is_none()).then_some(check.intent)
    }

    /// Claims resources only while the replica is serving and locally idle.
    pub fn claim_probe(&self) -> Option<ProbeIntent> {
        self.claim_probe_if(None)
    }

    /// A delayed relay must never claim a replacement check.
    pub(crate) fn claim_probe_if(
        &self,
        expected: Option<(u64, HealthEpoch)>,
    ) -> Option<ProbeIntent> {
        let mut state = self.state();
        let now = Instant::now();
        self.observe_deadlines(&mut state, now);
        if !self.progress_current(&state, now)
            || state.snapshot.no_progress_since.is_some()
            || (state.mode == ProbeMode::Liveness && !Self::recovered(&state))
        {
            return None;
        }
        let check = state.check.as_mut()?;
        if check.claimed
            || check.result.borrow().is_some()
            || expected.is_some_and(|key| key != (check.intent.id, check.intent.epoch))
        {
            return None;
        }
        check.claimed = true;
        Some(check.intent)
    }

    /// Only the owner consults its monotonic deadline; peers receive commands.
    pub fn probe_expired(&self, intent: ProbeIntent) -> bool {
        let mut state = self.state();
        self.expire(&mut state, Instant::now());
        state.snapshot.lifecycle != HealthLifecycle::Serving
            || state.snapshot.epoch != intent.epoch
            || !state
                .check
                .as_ref()
                .is_some_and(|check| check.intent == intent && check.result.borrow().is_none())
    }

    /// Reports ordinary admission without changing business evidence.
    pub fn note_probe_admitted(&self, intent: ProbeIntent) {
        self.note_probe(intent, false);
    }
    /// Reports ordinary dispatch without changing business evidence.
    pub fn note_probe_dispatched(&self, intent: ProbeIntent) {
        self.note_probe(intent, false);
    }
    /// Reports compute completion; resource retirement still gates the result.
    pub fn note_probe_compute_finished(&self, intent: ProbeIntent) {
        self.note_probe_compute_finished_at(intent, Instant::now());
    }
    /// Preserves the original local completion time across delayed publication.
    pub fn note_probe_compute_finished_at(&self, intent: ProbeIntent, completed_at: Instant) {
        let mut state = self.state();
        if let Some(check) = state
            .check
            .as_mut()
            .filter(|check| check.intent == intent && check.claimed)
        {
            check.compute_finished.get_or_insert(completed_at);
        }
    }
    /// Remembers invalid probe rows until their normal resources retire.
    pub fn note_probe_failure(&self, intent: ProbeIntent) {
        self.note_probe(intent, true);
    }

    fn note_probe(&self, intent: ProbeIntent, failed: bool) {
        let mut state = self.state();
        if let Some(check) = state
            .check
            .as_mut()
            .filter(|check| check.intent == intent && check.claimed)
        {
            check.failed |= failed;
        }
    }

    /// Completes only the matching claimed probe, after all replica members'
    /// ordinary resources and release fences retired. Late success stays false.
    pub fn retire_probe(&self, intent: ProbeIntent, success: bool) {
        let mut state = self.state();
        let now = Instant::now();
        self.observe_deadlines(&mut state, now);
        let Some(check) = state.check.take() else {
            return;
        };
        if check.intent != intent || !check.claimed {
            state.check = Some(check);
            return;
        }
        // The coordinator normally reports compute before its release fence.
        // A trusted caller that only reports terminal success does so at now.
        let computed = check.compute_finished.unwrap_or(now);
        let success = success
            && !check.failed
            && state.snapshot.epoch == intent.epoch
            && now < intent.deadline
            && check.result.borrow().is_none()
            && self.progress_current(&state, now)
            && match state.mode {
                ProbeMode::Compute => state.fault_at.is_none_or(|fault| computed > fault),
                ProbeMode::Liveness => check.compute_finished.is_some() && Self::recovered(&state),
            };
        if success && state.mode == ProbeMode::Liveness {
            // A slot can become blocked between the idle vote and retirement.
            // Reject this retry without turning a retryable timeout into a stall.
            if state.idle_timeout_at.is_some() && state.snapshot.no_progress_since.is_some() {
                check.result.send_replace(Some(false));
                return;
            }
            state.idle_timeout_at = None;
        } else if success {
            state.recovery_success = Some(
                state
                    .recovery_success
                    .map_or(computed, |last| last.max(computed)),
            );
        } else if state.snapshot.epoch == intent.epoch && check.result.borrow().is_none() {
            Self::fault(&mut state, now);
        }
        check.result.send_replace(Some(success));
    }

    fn business_fresh(&self, state: &State, now: Instant) -> bool {
        state
            .snapshot
            .last_business_success
            .is_some_and(|last| now.saturating_duration_since(last) < self.timeout)
    }

    fn progress_current(&self, state: &State, now: Instant) -> bool {
        state.snapshot.lifecycle == HealthLifecycle::Serving
            && now.saturating_duration_since(state.snapshot.last_loop_progress) < self.timeout
            && state
                .snapshot
                .no_progress_since
                .is_none_or(|since| now.saturating_duration_since(since) < self.timeout)
    }

    fn advance_epoch(state: &mut State, lifecycle: HealthLifecycle) {
        Self::invalidate_check(state);
        state.snapshot.epoch = state
            .snapshot
            .epoch
            .checked_add(1)
            .expect("health epoch overflow");
        state.snapshot.lifecycle = lifecycle;
        state.snapshot.last_business_success = None;
        state.snapshot.no_progress_since = None;
        // Only unresolved faults survive a generation change. Forgetting the
        // recovery evidence alone would revive a fault that already cleared.
        if Self::recovered(state) {
            state.fault_at = None;
        }
        state.recovery_success = None;
    }

    fn can_use_progress(state: &State) -> bool {
        state.idle_timeout_at.is_none() && Self::recovered(state)
    }

    fn recovered(state: &State) -> bool {
        state.fault_at.is_none_or(|fault| {
            state
                .recovery_success
                .is_some_and(|success| success > fault)
        })
    }

    fn fault(state: &mut State, at: Instant) {
        state.fault_at = Some(state.fault_at.map_or(at, |old| old.max(at)));
        if state.mode == ProbeMode::Liveness {
            Self::invalidate_check(state);
        }
    }

    fn observe_deadlines(&self, state: &mut State, now: Instant) {
        self.evaluate_deadlines(state, now, false);
    }

    // Resolve an interval against device completion, or wall time on drain
    // and maintenance, before replacing the business clock.
    fn settle_deadlines(&self, state: &mut State, now: Instant) {
        self.evaluate_deadlines(state, now, true);
    }

    fn evaluate_deadlines(&self, state: &mut State, now: Instant, closing: bool) {
        if state.snapshot.lifecycle != HealthLifecycle::Serving {
            return;
        }
        // A delayed timer must not lose an elapsed probe when a busy
        // interval invalidates its callers or maintenance changes the epoch.
        if state
            .check
            .as_ref()
            .is_some_and(|check| now >= check.intent.deadline)
        {
            self.expire(state, now);
        }
        if now.saturating_duration_since(state.snapshot.last_loop_progress) >= self.timeout {
            Self::fault(state, state.snapshot.last_loop_progress + self.timeout);
        }
        if let Some(since) = state.snapshot.no_progress_since {
            if now.saturating_duration_since(since) >= self.timeout {
                if closing {
                    Self::fault(state, since + self.timeout);
                } else {
                    // Fail callers now, but settle the interval against the device
                    // timestamp at commit, or against wall time on drain.
                    Self::invalidate_check(state);
                }
            }
        }
    }

    fn expire(&self, state: &mut State, now: Instant) {
        let Some(check) = state.check.take() else {
            return;
        };
        if now >= check.intent.deadline {
            if check.result.borrow().is_none() {
                if check.intent.epoch == state.snapshot.epoch {
                    // Arrival is neither a stall nor proof of recovery. The
                    // business and heartbeat clocks independently latch faults.
                    if state.mode == ProbeMode::Liveness
                        && !check.failed
                        && now.saturating_duration_since(state.snapshot.last_loop_progress)
                            < self.timeout
                    {
                        state.idle_timeout_at = Some(check.intent.deadline);
                    } else {
                        Self::fault(state, check.intent.deadline);
                    }
                }
                check.result.send_replace(Some(false));
            }
            if check.claimed {
                state.check = Some(check);
            }
        } else {
            state.check = Some(check);
        }
    }

    fn invalidate_check(state: &mut State) {
        if let Some(check) = state.check.take() {
            check.result.send_replace(Some(false));
            if check.claimed {
                state.check = Some(check);
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::{Health, HealthLifecycle};
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(10);

    #[test]
    #[should_panic(expected = "health timeout must be positive")]
    fn rejects_a_zero_timeout() {
        Health::new(Duration::ZERO, Instant::now());
    }

    #[test]
    fn idle_wait_keeps_headroom_for_a_short_timeout() {
        let start = Instant::now();
        let max_wait = Duration::from_millis(10);
        let short_timeout = Health::new(Duration::from_millis(2), start);
        let long_timeout = Health::new(Duration::from_secs(45), start);

        assert_eq!(short_timeout.idle_wait(max_wait), Duration::from_millis(1));
        assert_eq!(long_timeout.idle_wait(max_wait), max_wait);
        assert_eq!(short_timeout.idle_wait(Duration::ZERO), Duration::ZERO);
    }

    #[test]
    fn configured_timeout_expires_idle_business_evidence_at_its_boundary() {
        let start = Instant::now();
        let timeout = Duration::from_millis(20);
        let health = Health::new(timeout, start);
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);

        let before_deadline = start + timeout - Duration::from_nanos(1);
        health.heartbeat(before_deadline);
        assert!(health.check(before_deadline));
        health.heartbeat(start + timeout);
        assert!(
            !health.check(start + timeout),
            "idle business evidence must expire at the configured timeout"
        );
        assert_eq!(health.snapshot().last_business_success, Some(start));
    }

    #[tokio::test]
    async fn expired_idle_business_starts_a_probe_with_the_configured_budget() {
        let timeout = Duration::from_millis(100);
        let start = Instant::now() - Duration::from_millis(120);
        let health = std::sync::Arc::new(Health::new(timeout, start));
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);
        health.heartbeat(start + Duration::from_millis(60));
        health.heartbeat(Instant::now());

        let before_check = Instant::now();
        let mut check = Box::pin(health.check_forward());
        assert!(
            tokio::time::timeout(Duration::from_millis(5), &mut check)
                .await
                .is_err(),
            "expired idle business must wait for a real probe"
        );
        let intent = health
            .claim_probe()
            .expect("idle check must publish a probe");
        assert!(intent.deadline >= before_check + timeout);
        assert!(intent.deadline <= Instant::now() + timeout);
        health.note_probe_compute_finished(intent);
        health.retire_probe(intent, true);
        assert!(check.await);
        assert_eq!(health.snapshot().last_business_success, Some(start));
    }

    #[test]
    fn idle_expires_at_timeout_without_a_heartbeat() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);

        assert!(health.check(start + Duration::from_secs(9)));
        assert!(!health.check(start + TIMEOUT));

        let heartbeat = start + Duration::from_secs(12);
        health.heartbeat(heartbeat);
        assert!(
            !health.check(heartbeat),
            "a resumed heartbeat is not compute recovery"
        );
        health.record_business_success(epoch, heartbeat);
        assert!(health.check(heartbeat + Duration::from_secs(9)));
        assert!(!health.check(heartbeat + TIMEOUT));
    }

    #[test]
    fn busy_heartbeats_and_new_arrivals_cannot_extend_business_deadline() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        health.mark_serving(start);
        health.observe_work(start, true);

        let later = start + Duration::from_secs(9);
        health.heartbeat(later);
        health.observe_work(later, true);
        assert!(health.check(later));
        assert!(!health.check(start + TIMEOUT));
    }

    #[test]
    fn work_observation_preserves_the_loop_heartbeat_deadline() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        let later = start + Duration::from_secs(9);

        health.observe_work(later, true);
        health.record_business_success(epoch, later);
        assert!(!health.check(start + TIMEOUT));
        health.observe_work(start + TIMEOUT, false);
        assert!(!health.check(start + TIMEOUT));
    }

    #[test]
    fn first_work_after_idle_gets_a_new_business_deadline() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);
        health.observe_work(start, true);
        health.observe_work(start + Duration::from_secs(1), false);

        health.heartbeat(start + Duration::from_secs(9));
        health.heartbeat(start + Duration::from_secs(18));
        let first_new_work = start + Duration::from_secs(25);
        health.heartbeat(first_new_work);
        health.observe_work(first_new_work, true);
        let before_deadline = first_new_work + Duration::from_secs(9);
        health.heartbeat(before_deadline);
        assert!(health.check(before_deadline));
        assert!(!health.check(first_new_work + TIMEOUT));
    }

    #[test]
    fn successful_business_renews_the_deadline_during_busy_work() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.observe_work(start, true);

        let success = start + Duration::from_secs(8);
        health.record_business_success(epoch, success);
        health.heartbeat(success);
        health.heartbeat(success + Duration::from_secs(9));
        assert!(health.check(success + Duration::from_secs(9)));
        assert!(!health.check(success + TIMEOUT));
        assert_eq!(health.snapshot().last_business_success, Some(success));

        health.observe_work(success + TIMEOUT, false);
        assert!(!health.check(success + TIMEOUT));
        assert_eq!(health.snapshot().last_business_success, Some(success));
    }

    #[test]
    fn lifecycle_requires_explicit_serving_and_fatal_is_sticky() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let after_startup = start + Duration::from_secs(15);

        assert_eq!(health.snapshot().lifecycle, HealthLifecycle::Starting);
        health.record_business_success(health.epoch(), after_startup);
        health.heartbeat(after_startup);
        assert!(!health.check(after_startup));
        assert_eq!(health.snapshot().last_business_success, None);

        let epoch = health.mark_serving(after_startup);
        assert!(!health.check(after_startup));
        health.record_business_success(epoch, after_startup);
        assert!(health.check(after_startup));
        health.mark_fatal();
        health.begin_maintenance();
        let after_fatal = start + Duration::from_secs(16);
        let epoch = health.mark_serving(after_fatal);
        health.heartbeat(after_fatal);
        health.record_business_success(epoch, after_fatal);
        assert_eq!(health.snapshot().lifecycle, HealthLifecycle::Fatal);
        assert!(!health.check(after_fatal));
    }

    #[test]
    fn maintenance_clears_evidence_and_rejects_old_generation_success() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let old_epoch = health.mark_serving(start);
        health.observe_work(start, true);
        health.record_business_success(old_epoch, start);

        health.begin_maintenance();
        let maintenance = health.snapshot();
        assert_eq!(maintenance.lifecycle, HealthLifecycle::Maintenance);
        assert_ne!(maintenance.epoch, old_epoch);
        assert_eq!(maintenance.last_business_success, None);
        assert_eq!(maintenance.no_progress_since, None);
        health.observe_work(start, false);
        health.heartbeat(start);
        health.record_business_success(maintenance.epoch, start);
        assert!(!health.check(start));
        assert_eq!(health.snapshot().last_business_success, None);

        let resumed = start + Duration::from_secs(11);
        let epoch = health.mark_serving(resumed);
        assert_ne!(epoch, maintenance.epoch);
        assert_eq!(health.epoch(), epoch);
        health.observe_work(resumed, true);
        let late = resumed + Duration::from_secs(9);
        health.heartbeat(late);
        health.record_business_success(old_epoch, late);
        assert_eq!(health.snapshot().last_business_success, None);
        assert!(!health.check(resumed + TIMEOUT));
    }

    #[test]
    fn checks_leave_freshness_evidence_unchanged() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        health.mark_serving(start);
        health.observe_work(start, true);
        let before = health.snapshot();

        assert!(health.check(start + Duration::from_secs(9)));
        assert!(!health.check(start + TIMEOUT));
        assert_eq!(health.snapshot(), before);
    }

    #[test]
    fn draining_timed_out_work_requires_new_compute_evidence() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);
        health.observe_work(start, true);
        let failed = start + TIMEOUT;
        health.heartbeat(failed);
        assert!(!health.check(failed));

        health.observe_work(failed, false);
        health.heartbeat(failed);
        assert!(
            !health.check(failed),
            "queue drain and a heartbeat do not prove forward recovery"
        );
    }

    #[test]
    fn idle_without_business_evidence_requires_a_forward_probe() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        health.mark_serving(start);
        health.heartbeat(start);
        assert!(
            !health.check(start),
            "an idle heartbeat proves no computation"
        );
    }

    fn active_health(timeout: Duration) -> std::sync::Arc<Health> {
        let now = Instant::now();
        let health = std::sync::Arc::new(Health::new(timeout, now));
        health.mark_serving(now);
        health
    }

    async fn claim(health: &Health) -> super::ProbeIntent {
        for _ in 0..100 {
            if let Some(intent) = health.claim_probe() {
                return intent;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        panic!("health check did not publish a probe intent");
    }

    #[tokio::test]
    async fn recheck_compute_poll_cannot_change_timely_commit_recovery() {
        let now = Instant::now();
        let start = now - Duration::from_secs(11);
        for poll in [false, true] {
            let health = std::sync::Arc::new(Health::new(TIMEOUT, start));
            let epoch = health.mark_serving(start);
            health.observe_work(start, true);
            let completed = start + Duration::from_secs(9);
            health.heartbeat(completed);
            if poll {
                assert!(!health.check_forward().await);
            }
            health.record_business_success(epoch, completed);
            assert!(health.check_forward().await, "poll={poll}");
            health.observe_work(Instant::now(), false);
            assert!(health.check(Instant::now()));
        }
    }

    #[tokio::test]
    async fn decode_expired_check_survives_delayed_timer_and_invalidation() {
        for maintenance in [false, true] {
            let health = active_health(TIMEOUT);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let mut first = Box::pin(health.check_forward());
            poll_pending(first.as_mut()).await;
            // Simulate a delayed timer with a live loop and an older device result.
            let now = Instant::now();
            let deadline = now - Duration::from_secs(2);
            health.state().check.as_mut().unwrap().intent.deadline = deadline;
            let completed = deadline - Duration::from_secs(1);
            if maintenance {
                health.begin_maintenance();
                health.mark_serving(now);
                health.observe_work(now, true);
            } else {
                health.observe_work(deadline - TIMEOUT + Duration::from_secs(1), true);
                assert!(!health.check_forward().await);
                health.record_business_success(health.epoch(), completed);
            }
            assert!(!first.await);
            assert!(!health.check_forward().await, "maintenance={maintenance}");
            health.record_business_success(health.epoch(), Instant::now());
            assert!(health.check_forward().await);
        }
    }

    #[tokio::test]
    async fn decode_retry_cannot_clear_timeout_with_pending_local_work() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.heartbeat(intent.deadline - Duration::from_secs(1));
        health.expire(&mut health.state(), intent.deadline);
        assert!(!first.await);
        health.retire_probe(intent, false);
        for _ in 0..3 {
            let mut retry = Box::pin(health.check_forward());
            poll_pending(retry.as_mut()).await;
            let next = health.claim_probe().unwrap();
            health.observe_work(Instant::now(), true);
            health.note_probe_compute_finished(next);
            health.retire_probe(next, true);
            assert!(!retry.await);
            assert!(!health.check_forward().await);
            health.observe_work(Instant::now(), false);
        }
        let mut idle = Box::pin(health.check_forward());
        poll_pending(idle.as_mut()).await;
        let last = health.claim_probe().unwrap();
        health.note_probe_compute_finished(last);
        health.retire_probe(last, true);
        assert!(idle.await);
        assert!(health.snapshot().last_business_success.is_none());
    }

    #[tokio::test]
    async fn interleaved_remote_wait_does_not_latch_a_decode_stall() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        let start = intent.deadline - TIMEOUT;
        // Register at 8s, then classify the request as remote-only at 9s.
        health.observe_work(start + Duration::from_secs(8), true);
        health.observe_work(start + Duration::from_secs(9), false);
        health.heartbeat(start + Duration::from_secs(9));
        health.expire(&mut health.state(), intent.deadline);
        assert!(!first.await);
        health.retire_probe(intent, false);
        let mut retry = Box::pin(health.check_forward());
        poll_pending(retry.as_mut()).await;
        let next = health.claim_probe().unwrap();
        assert_ne!(intent.id, next.id);
        health.note_probe_compute_finished(next);
        health.retire_probe(next, true);
        assert!(retry.await);
        assert_eq!(health.snapshot().last_business_success, None);
    }

    #[tokio::test]
    async fn interleaved_arrival_is_not_recovery_after_idle_timeout() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.heartbeat(intent.deadline - Duration::from_secs(1));
        health.expire(&mut health.state(), intent.deadline);
        assert!(!first.await);
        health.retire_probe(intent, false);
        let arrival = intent.deadline + Duration::from_secs(1);
        health.observe_work(arrival, true);
        assert!(
            !health.check_forward().await,
            "arrival alone returned healthy"
        );
        assert!(!health.check(arrival + Duration::from_secs(1)));
        health.record_business_success(health.epoch(), arrival + Duration::from_secs(2));
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn interleaved_idle_timeout_survives_drain_maintenance_and_late_results() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let old = health.claim_probe().unwrap();
        let before = old.deadline - Duration::from_secs(1);
        health.heartbeat(before);
        health.expire(&mut health.state(), old.deadline);
        assert!(!first.await);
        health.note_probe_compute_finished_at(old, before);
        health.retire_probe(old, true);
        health.record_business_success(old.epoch, before);
        for _ in 0..2 {
            health.observe_work(old.deadline, true);
            assert!(!health.check_forward().await);
            health.observe_work(old.deadline, false);
            health.begin_maintenance();
            health.mark_serving(old.deadline);
        }
        let mut retry = Box::pin(health.check_forward());
        poll_pending(retry.as_mut()).await;
        let next = health.claim_probe().unwrap();
        health.retire_probe(old, true);
        health.record_business_success(old.epoch, old.deadline + Duration::from_secs(1));
        poll_pending(retry.as_mut()).await;
        health.note_probe_compute_finished(next);
        health.retire_probe(next, true);
        assert!(retry.await);
        health.observe_work(Instant::now(), true);
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn interleaved_business_stall_overrides_retryable_timeout() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let old = health.claim_probe().unwrap();
        let arrival = old.deadline - Duration::from_secs(2);
        health.heartbeat(arrival);
        health.observe_work(arrival, true);
        health.expire(&mut health.state(), old.deadline);
        assert!(!first.await);
        assert!(!health.check_forward().await);
        let stalled = arrival + TIMEOUT;
        health.heartbeat(stalled - Duration::from_secs(1));
        health.observe_work(stalled, false);
        health.retire_probe(old, true);
        for _ in 0..3 {
            assert!(!health.check_forward().await);
            assert!(health.claim_probe().is_none());
            health.begin_maintenance();
            health.mark_serving(stalled);
        }
        health.record_business_success(health.epoch(), stalled + Duration::from_secs(1));
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn recheck_idle_decode_timeout_requires_a_new_probe() {
        for claimed in [false, true] {
            let health = active_health(TIMEOUT);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let mut first = Box::pin(health.check_forward());
            poll_pending(first.as_mut()).await;
            let intent = health.state().check.as_ref().unwrap().intent;
            if claimed {
                assert_eq!(health.claim_probe(), Some(intent));
            }
            health.heartbeat(intent.deadline - Duration::from_secs(1));
            health.expire(&mut health.state(), intent.deadline);
            assert!(!first.await);
            if claimed {
                assert!(!health.check_forward().await);
                health.note_probe_compute_finished_at(intent, Instant::now());
                health.retire_probe(intent, true);
            }
            let mut retry = Box::pin(health.check_forward());
            poll_pending(retry.as_mut()).await;
            let next = health.claim_probe().unwrap();
            assert_ne!(next.id, intent.id);
            health.note_probe_compute_finished_at(next, Instant::now());
            health.retire_probe(next, true);
            assert!(retry.await);
            assert_eq!(health.snapshot().last_business_success, None);
            assert!(!health.check(Instant::now()));
        }
    }

    #[tokio::test]
    async fn recheck_decode_timeout_cannot_hide_business_or_loop_faults() {
        for busy in [false, true] {
            let health = active_health(TIMEOUT);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let mut first = Box::pin(health.check_forward());
            poll_pending(first.as_mut()).await;
            let intent = health.claim_probe().unwrap();
            if busy {
                health.observe_work(intent.deadline - TIMEOUT, true);
                health.heartbeat(intent.deadline - Duration::from_secs(1));
            }
            health.expire(&mut health.state(), intent.deadline);
            assert!(!first.await);
            health.observe_work(intent.deadline, false);
            health.heartbeat(intent.deadline);
            health.retire_probe(intent, true);
            for _ in 0..3 {
                assert!(!health.check_forward().await);
                assert!(health.claim_probe().is_none());
            }
            health.begin_maintenance();
            health.mark_serving(intent.deadline);
            assert!(!health.check_forward().await);
            health
                .record_business_success(health.epoch(), intent.deadline + Duration::from_secs(1));
            assert!(health.check_forward().await);
        }
    }

    #[tokio::test]
    async fn maintenance_does_not_revive_a_recovered_decode_fault() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        health.observe_work(Instant::now() - TIMEOUT * 2, true);
        health.observe_work(Instant::now(), false);
        assert!(!health.check_forward().await);
        health.record_business_success(health.epoch(), Instant::now());
        assert!(health.check_forward().await);

        for _ in 0..2 {
            health.begin_maintenance();
            health.mark_serving(Instant::now());
            assert_eq!(health.snapshot().last_business_success, None);
            assert!(health.liveness_available(health.epoch()));
            let mut check = Box::pin(health.check_forward());
            poll_pending(check.as_mut()).await;
            let intent = health.claim_probe().unwrap();
            health.note_probe_compute_finished_at(intent, Instant::now());
            health.retire_probe(intent, true);
            assert!(check.await);
        }
    }

    #[tokio::test]
    async fn claimed_decode_business_resolves_pending_idle_check() {
        let health = active_health(Duration::from_secs(2));
        health.set_probe_mode(super::ProbeMode::Liveness);
        let check = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        health.observe_work(Instant::now(), true);
        health.record_business_success(intent.epoch, Instant::now());
        assert!(tokio::time::timeout(Duration::from_millis(200), check)
            .await
            .expect("business must not wait for an idle round")
            .unwrap());
        assert!(health.probe_expired(intent));
        health.retire_probe(intent, false);
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn maintenance_settles_unobserved_decode_deadlines() {
        for expired in [false, true] {
            let health = active_health(TIMEOUT);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let age = if expired { TIMEOUT * 2 } else { Duration::ZERO };
            health.observe_work(Instant::now() - age, true);
            health.begin_maintenance();
            let epoch = health.mark_serving(Instant::now());
            assert_eq!(health.liveness_available(epoch), !expired);
        }
    }

    #[tokio::test]
    async fn maintenance_preserves_unresolved_decode_faults_and_rejects_late_success() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let old_epoch = health.epoch();
        health.observe_work(Instant::now() - TIMEOUT * 2, true);
        health.observe_work(Instant::now(), false);
        health.begin_maintenance();
        let epoch = health.mark_serving(Instant::now());
        health.record_business_success(old_epoch, Instant::now());
        assert!(!health.check_forward().await);

        health.record_business_success(epoch, Instant::now());
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn maintenance_rejects_old_business_success_after_a_new_decode_fault() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let epoch = health.epoch();
        health.begin_maintenance();
        health.mark_serving(Instant::now());
        let mut check = Box::pin(health.check_forward());
        poll_pending(check.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.retire_probe(intent, false);
        assert!(!check.await);
        health.record_business_success(epoch, Instant::now());
        assert!(!health.check_forward().await);
    }

    #[tokio::test]
    async fn synchronized_liveness_leaves_business_and_recovery_evidence_unchanged() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        for _ in 0..2 {
            let mut check = Box::pin(health.check_forward());
            poll_pending(check.as_mut()).await;
            let intent = health.claim_probe().unwrap();
            health.note_probe_compute_finished_at(intent, Instant::now());
            health.retire_probe(intent, true);
            assert!(check.await);
            assert_eq!(health.state().recovery_success, None);
            assert_eq!(health.snapshot().last_business_success, None);
        }
    }

    #[tokio::test]
    async fn liveness_fault_invalidates_joiners_and_requires_later_business() {
        let health = active_health(TIMEOUT);
        health.set_probe_mode(super::ProbeMode::Liveness);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        let mut second = Box::pin(health.check_forward());
        poll_pending(second.as_mut()).await;
        health.observe_work(Instant::now() - TIMEOUT * 2, true);
        health.observe_work(Instant::now(), false);
        assert!(!first.await);
        assert!(!second.await);
        health.note_probe_compute_finished_at(intent, Instant::now());
        health.retire_probe(intent, true);
        assert!(!health.check_forward().await);
        assert!(health.state().check.is_none());
        health.begin_maintenance();
        let epoch = health.mark_serving(Instant::now());
        assert!(!health.check_forward().await);
        health.record_business_success(epoch, Instant::now());
        assert!(health.check_forward().await);
        // Age the business cache while keeping the loop current.
        let business = health.state().recovery_success;
        health.state().snapshot.last_business_success = Some(Instant::now() - TIMEOUT);
        let mut next = Box::pin(health.check_forward());
        poll_pending(next.as_mut()).await;
        let replacement = health.claim_probe().unwrap();
        health.note_probe_compute_finished_at(replacement, Instant::now());
        health.retire_probe(replacement, true);
        assert!(next.await);
        assert_eq!(health.state().recovery_success, business);
    }

    #[tokio::test]
    async fn liveness_requires_a_native_completion_and_current_generation() {
        for failure in ["missing_stamp", "epoch", "fatal"] {
            let health = active_health(TIMEOUT);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let mut check = Box::pin(health.check_forward());
            poll_pending(check.as_mut()).await;
            let intent = health.claim_probe().unwrap();
            match failure {
                "epoch" => {
                    health.begin_maintenance();
                    health.mark_serving(Instant::now());
                }
                "fatal" => health.mark_fatal(),
                _ => {}
            }
            if failure != "missing_stamp" {
                health.note_probe_compute_finished_at(intent, Instant::now());
            }
            health.retire_probe(intent, true);
            assert!(!check.await, "{failure}");
            assert_eq!(health.state().recovery_success, None);
        }
    }

    #[tokio::test]
    async fn concurrent_idle_checks_share_one_probe_without_renewing_business() {
        let health = active_health(Duration::from_secs(1));
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        let second = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        tokio::task::yield_now().await;
        assert!(health.claim_probe().is_none());
        health.note_probe_admitted(intent);
        health.note_probe_dispatched(intent);
        health.note_probe_compute_finished(intent);
        health.retire_probe(intent, true);
        assert!(first.await.unwrap());
        assert!(second.await.unwrap());
        assert_eq!(health.snapshot().last_business_success, None);
        assert!(
            !health.check(Instant::now()),
            "a later idle check needs new computation"
        );
    }

    #[tokio::test]
    async fn business_completion_can_resolve_an_unclaimed_probe() {
        let health = active_health(Duration::from_secs(1));
        let mut check = Box::pin(health.check_forward());
        assert!(tokio::time::timeout(Duration::from_millis(5), &mut check)
            .await
            .is_err());
        health.record_business_success(health.epoch(), Instant::now());
        assert!(check.await);
        assert!(health.claim_probe().is_none());
        assert!(health.check_forward().await);
    }

    // Poll without yielding so the current-thread runtime cannot run the
    // deadline task before a synchronous business callback publishes its result.
    async fn poll_pending(mut check: std::pin::Pin<&mut impl std::future::Future<Output = bool>>) {
        std::future::poll_fn(|cx| {
            assert!(check.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
    }

    #[tokio::test]
    async fn a_delayed_proposal_cannot_claim_a_replacement_probe() {
        let health = active_health(Duration::from_secs(1));
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let old = health.pending_probe().unwrap();
        health.begin_maintenance();
        assert!(!first.await);
        health.mark_serving(Instant::now());
        let mut second = Box::pin(health.check_forward());
        poll_pending(second.as_mut()).await;
        let new = health.pending_probe().unwrap();
        assert!(health.claim_probe_if(Some((old.id, old.epoch))).is_none());
        assert!(health.claim_probe_if(Some((old.id, new.epoch))).is_none());
        assert!(health.claim_probe_if(Some((new.id, old.epoch))).is_none());
        assert_eq!(health.claim_probe_if(Some((new.id, new.epoch))), Some(new));
        health.retire_probe(new, true);
        assert!(second.await);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delayed_timer_cannot_let_new_business_succeed_an_expired_check() {
        let timeout = Duration::from_millis(200);
        let health = active_health(timeout);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.state().check.as_ref().unwrap().intent;
        let mut second = Box::pin(health.check_forward());
        poll_pending(second.as_mut()).await;
        assert_eq!(health.state().check.as_ref().unwrap().intent, intent);

        std::thread::sleep(timeout + Duration::from_millis(50));
        health.heartbeat(Instant::now());
        let completed_at = Instant::now();
        assert!(completed_at > intent.deadline);
        health.record_business_success(health.epoch(), completed_at);

        assert!(
            !first.await,
            "new business cannot rewrite an expired result"
        );
        assert!(!second.await, "joined callers share the original deadline");
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
        assert!(
            health.check_forward().await,
            "new business can recover later calls"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delayed_timer_cannot_let_old_business_succeed_an_expired_check() {
        let timeout = Duration::from_millis(200);
        let health = active_health(timeout);
        let mut check = Box::pin(health.check_forward());
        poll_pending(check.as_mut()).await;
        let intent = health.state().check.as_ref().unwrap().intent;
        let completed_at = Instant::now();
        assert!(completed_at < intent.deadline);

        // Keep the control loop current without giving the deadline task a turn.
        while Instant::now() < intent.deadline + Duration::from_millis(50) {
            std::thread::sleep(Duration::from_millis(20));
            health.heartbeat(Instant::now());
        }
        assert!(Instant::now() >= intent.deadline);
        health.record_business_success(health.epoch(), completed_at);

        assert!(
            !check.await,
            "publication must respect the original deadline"
        );
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
        assert!(
            !health.check(Instant::now()),
            "pre-fault compute is not recovery"
        );

        // A fresh busy budget removes stale idle evidence as the reason to
        // fail: only the remembered fault should still prevent recovery.
        let resumed_at = Instant::now();
        health.heartbeat(resumed_at);
        health.observe_work(resumed_at, true);
        assert!(
            !health.check(resumed_at),
            "new busy work cannot turn pre-fault compute into recovery"
        );
        let recovered_at = Instant::now();
        health.record_business_success(health.epoch(), recovered_at);
        assert!(health.check(recovered_at));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delayed_business_cannot_succeed_a_check_with_an_expired_heartbeat() {
        let timeout = Duration::from_secs(1);
        let started = Instant::now() - Duration::from_millis(600);
        let health = std::sync::Arc::new(Health::new(timeout, started));
        health.mark_serving(started);
        let mut check = Box::pin(health.check_forward());
        poll_pending(check.as_mut()).await;
        let intent = health.state().check.as_ref().unwrap().intent;
        let completed_at = Instant::now();
        assert!(completed_at < started + timeout);

        std::thread::sleep(Duration::from_millis(500));
        let published_at = Instant::now();
        assert!(published_at >= started + timeout);
        assert!(
            published_at < intent.deadline,
            "check budget must still be live"
        );
        health.record_business_success(health.epoch(), completed_at);

        assert!(
            !check.await,
            "old compute cannot prove current control-loop health"
        );
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn timely_business_completes_joined_unclaimed_checks_with_original_compute_time() {
        let health = active_health(Duration::from_secs(1));
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.state().check.as_ref().unwrap().intent;
        let completed_at = Instant::now();
        health.observe_work(completed_at, true);
        std::thread::sleep(Duration::from_millis(20));
        let mut second = Box::pin(health.check_forward());
        poll_pending(second.as_mut()).await;
        assert_eq!(health.state().check.as_ref().unwrap().intent, intent);
        assert!(Instant::now() < intent.deadline);

        health.record_business_success(health.epoch(), completed_at);
        assert!(first.await);
        assert!(second.await);
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
        assert_eq!(health.snapshot().no_progress_since, Some(completed_at));
        assert!(health.claim_probe().is_none());
    }

    #[test]
    fn polling_during_publication_cannot_latch_a_spurious_decode_fault() {
        let timeout = Duration::from_secs(10);
        let now = Instant::now();
        let started = now - Duration::from_secs(11);
        for poll in [false, true] {
            let health = Health::new(timeout, started);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let epoch = health.mark_serving(started);
            health.observe_work(started, true);
            let completed = started + Duration::from_secs(9);
            health.heartbeat(completed);
            if poll {
                assert!(!health.check(now));
            }
            health.record_business_success(epoch, completed);
            health.observe_work(Instant::now(), false);
            assert!(health.check(Instant::now()), "poll={poll}");
        }
    }

    #[test]
    fn delayed_decode_commit_cannot_erase_a_control_outage_or_drained_stall() {
        let timeout = Duration::from_secs(10);
        let now = Instant::now();
        let started = now - Duration::from_secs(11);
        for drain in [false, true] {
            let health = Health::new(timeout, started);
            health.set_probe_mode(super::ProbeMode::Liveness);
            let epoch = health.mark_serving(started);
            health.observe_work(started, true);
            let completed = started + Duration::from_secs(9);
            if drain {
                health.heartbeat(completed);
                health.observe_work(now, false);
            }
            health.heartbeat(now);
            health.record_business_success(epoch, completed);
            health.observe_work(Instant::now(), false);
            assert!(!health.check(Instant::now()), "drain={drain}");
            health.record_business_success(epoch, Instant::now());
            assert!(health.check(Instant::now()));
        }
    }

    #[test]
    fn timely_business_delayed_past_the_previous_busy_deadline_is_still_current() {
        let timeout = Duration::from_millis(500);
        let started = Instant::now();
        let health = Health::new(timeout, started);
        let epoch = health.mark_serving(started);
        health.observe_work(started, true);

        std::thread::sleep(Duration::from_millis(300));
        let completed_at = Instant::now();
        assert!(completed_at < started + timeout);
        health.heartbeat(completed_at);
        std::thread::sleep(Duration::from_millis(300));
        let published_at = Instant::now();
        assert!(published_at >= started + timeout);
        assert!(published_at < completed_at + timeout);

        health.record_business_success(epoch, completed_at);
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
        assert_eq!(health.snapshot().no_progress_since, Some(completed_at));
        assert!(
            health.check(published_at),
            "timely compute is current business progress"
        );
        health.observe_work(published_at, false);
        assert!(
            health.check(published_at),
            "draining timely work must not invent a fault"
        );
    }

    #[tokio::test]
    async fn dropping_a_caller_does_not_cancel_the_shared_probe() {
        let health = active_health(Duration::from_secs(1));
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        first.abort();
        let second = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        tokio::task::yield_now().await;
        assert!(health.claim_probe().is_none());
        health.retire_probe(intent, true);
        assert!(second.await.unwrap());
    }

    #[tokio::test]
    async fn a_claimed_timeout_keeps_ownership_until_retirement_and_never_accepts_late_success() {
        let health = active_health(Duration::from_millis(50));
        let heartbeat = tokio::spawn({
            let health = health.clone();
            async move {
                loop {
                    health.heartbeat(Instant::now());
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        });
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        assert!(!first.await.unwrap());
        assert!(health.probe_expired(intent));
        assert!(health.claim_probe().is_none());
        assert!(!health.check_forward().await);
        health.retire_probe(intent, true);
        assert!(!health.check(Instant::now()));
        let next = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let replacement = claim(&health).await;
        assert_ne!(replacement.id, intent.id);
        health.retire_probe(intent, true);
        assert!(
            health.claim_probe().is_none(),
            "an old callback cannot release new ownership"
        );
        health.retire_probe(replacement, true);
        assert!(next.await.unwrap());
        heartbeat.abort();
    }

    #[tokio::test]
    async fn expired_claim_does_not_mask_new_business_before_retirement() {
        let timeout = Duration::from_millis(100);
        let health = active_health(timeout);
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        let mut joined = Box::pin(health.check_forward());
        poll_pending(joined.as_mut()).await;

        tokio::time::sleep_until((intent.deadline + Duration::from_millis(10)).into()).await;
        health.heartbeat(Instant::now());
        assert!(health.probe_expired(intent));
        assert!(!first.await);
        assert!(
            !joined.await,
            "the original callers keep their failed result"
        );
        assert!(
            !tokio::time::timeout(Duration::from_millis(10), health.check_forward())
                .await
                .expect("retained work cannot be replaced by another probe")
        );
        assert!(health.claim_probe().is_none());

        let completed_at = Instant::now();
        health.record_business_success(health.epoch(), completed_at);
        assert!(health.check(Instant::now()));
        assert!(
            health.check_forward().await,
            "a terminal claimed check cannot mask fresh business"
        );
        assert!(
            health.claim_probe().is_none(),
            "old resources still own retirement"
        );
        health.retire_probe(intent, true);
        assert!(health.check_forward().await);
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
    }

    #[tokio::test]
    async fn old_epoch_claim_does_not_mask_new_epoch_business_before_retirement() {
        let health = active_health(Duration::from_secs(1));
        let old_epoch = health.epoch();
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.begin_maintenance();
        assert!(!first.await);
        let epoch = health.mark_serving(Instant::now());
        assert_ne!(epoch, old_epoch);
        assert!(
            !tokio::time::timeout(Duration::from_millis(10), health.check_forward())
                .await
                .expect("a new epoch cannot replace claimed work without evidence")
        );
        assert!(health.claim_probe().is_none());

        let completed_at = Instant::now();
        health.record_business_success(epoch, completed_at);
        assert!(health.check(Instant::now()));
        assert!(
            health.check_forward().await,
            "old-generation resources cannot mask current business"
        );
        assert!(health.claim_probe().is_none());
        health.record_business_success(old_epoch, Instant::now());
        assert_eq!(health.snapshot().last_business_success, Some(completed_at));

        health.begin_maintenance();
        health.mark_serving(Instant::now());
        assert!(
            !tokio::time::timeout(Duration::from_millis(10), health.check_forward())
                .await
                .expect("answering from business must retain old claimed resources")
        );
        assert!(health.claim_probe().is_none());
        health.retire_probe(intent, true);
        let mut next = Box::pin(health.check_forward());
        poll_pending(next.as_mut()).await;
        let replacement = health.claim_probe().unwrap();
        assert_ne!(replacement.id, intent.id);
        health.retire_probe(replacement, true);
        assert!(next.await, "new probing resumes only after old retirement");
    }

    #[tokio::test]
    async fn old_epoch_claim_does_not_mask_a_valid_busy_budget() {
        let health = active_health(Duration::from_secs(1));
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.begin_maintenance();
        assert!(!first.await);
        let resumed_at = Instant::now();
        health.mark_serving(resumed_at);
        health.observe_work(resumed_at, true);
        assert_eq!(health.snapshot().last_business_success, None);
        assert!(health.check(Instant::now()));
        assert!(
            health.check_forward().await,
            "old-generation resources cannot mask a valid busy budget"
        );
        assert!(health.claim_probe().is_none());
        health.retire_probe(intent, true);
        assert!(health.check_forward().await);
        assert_eq!(health.snapshot().last_business_success, None);
    }

    #[tokio::test]
    async fn current_pending_claim_keeps_its_join_result_despite_fresh_business() {
        let health = active_health(Duration::from_secs(1));
        let mut first = Box::pin(health.check_forward());
        poll_pending(first.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        health.record_business_success(health.epoch(), Instant::now());
        assert!(health.check(Instant::now()));
        let mut joined = Box::pin(health.check_forward());
        poll_pending(joined.as_mut()).await;
        assert!(health.claim_probe().is_none());
        health.note_probe_failure(intent);
        health.retire_probe(intent, true);
        assert!(!first.await);
        assert!(
            !joined.await,
            "current pending callers share the probe result"
        );
    }

    #[test]
    fn older_business_cannot_regress_same_epoch_success_times() {
        let start = Instant::now() - Duration::from_millis(100);
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.observe_work(start, true);
        let recent = start + Duration::from_millis(30);
        health.record_business_success(epoch, recent);
        health.record_business_success(epoch, start + Duration::from_millis(10));

        assert_eq!(health.snapshot().last_business_success, Some(recent));
        assert_eq!(health.snapshot().no_progress_since, Some(recent));
        assert_eq!(health.state().recovery_success, Some(recent));
        assert!(health.check(Instant::now()));
    }

    #[test]
    fn older_business_cannot_move_a_new_busy_interval_backwards() {
        let start = Instant::now() - Duration::from_millis(100);
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        let completed_at = start + Duration::from_millis(10);
        health.record_business_success(epoch, completed_at);
        let busy_since = start + Duration::from_millis(30);
        health.observe_work(busy_since, true);
        health.record_business_success(epoch, completed_at);

        assert_eq!(health.snapshot().last_business_success, Some(completed_at));
        assert_eq!(health.snapshot().no_progress_since, Some(busy_since));
        assert!(health.check(Instant::now()));
    }

    #[tokio::test]
    async fn older_business_cannot_undo_same_epoch_probe_recovery() {
        // Exercise the Health API invariant for delayed same-epoch publication;
        // the serial event loop need not produce this caller ordering.
        let timeout = Duration::from_secs(1);
        let now = Instant::now();
        let start = now - Duration::from_millis(1500);
        let health = std::sync::Arc::new(Health::new(timeout, start));
        let epoch = health.mark_serving(start);
        health.heartbeat(now - Duration::from_millis(900));
        health.observe_work(now - Duration::from_millis(1200), true);
        let older_compute = now - Duration::from_millis(300);
        let fault_observed = now - Duration::from_millis(100);
        assert!(!health.check(fault_observed));
        health.observe_work(fault_observed, false);
        health.heartbeat(now);
        let mut check = Box::pin(health.check_forward());
        poll_pending(check.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        let probe_compute = Instant::now();
        health.note_probe_compute_finished_at(intent, probe_compute);
        health.retire_probe(intent, true);
        assert!(check.await);
        health.observe_work(Instant::now(), true);
        assert!(health.check(Instant::now()));

        health.record_business_success(epoch, older_compute);
        assert!(
            health.check(Instant::now()),
            "older business cannot undo post-fault compute recovery"
        );
        assert_eq!(health.state().recovery_success, Some(probe_compute));
        assert_eq!(health.snapshot().last_business_success, Some(older_compute));
    }

    #[tokio::test]
    async fn late_probe_retirement_preserves_newer_same_epoch_recovery() {
        let health = active_health(Duration::from_secs(1));
        let mut check = Box::pin(health.check_forward());
        poll_pending(check.as_mut()).await;
        let intent = health.claim_probe().unwrap();
        let probe_compute = Instant::now();
        health.note_probe_compute_finished_at(intent, probe_compute);
        let business_compute = Instant::now();
        assert!(business_compute > probe_compute);
        health.record_business_success(health.epoch(), business_compute);
        let business = health.snapshot();
        health.retire_probe(intent, true);

        assert!(check.await);
        assert_eq!(health.state().recovery_success, Some(business_compute));
        assert_eq!(
            health.snapshot(),
            business,
            "probe cannot renew business evidence"
        );
        assert!(health.check_forward().await);
    }

    #[tokio::test]
    async fn busy_timeout_wins_over_a_successful_probe_and_draining_requires_recovery() {
        let health = active_health(Duration::from_secs(1));
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        let expired = Instant::now() - Duration::from_secs(2);
        health.observe_work(expired, true);
        health.heartbeat(Instant::now());
        health.retire_probe(intent, true);
        assert!(!first.await.unwrap());
        assert!(!health.check_forward().await);
        health.observe_work(Instant::now(), false);
        assert!(!health.check(Instant::now()));
        let recovery = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let recovery_intent = claim(&health).await;
        health.retire_probe(recovery_intent, true);
        assert!(recovery.await.unwrap());
        assert_eq!(health.snapshot().last_business_success, None);
    }

    #[tokio::test]
    async fn old_epoch_and_fatal_cannot_be_recovered_by_probe_callbacks() {
        let health = active_health(Duration::from_secs(1));
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        health.begin_maintenance();
        assert!(!first.await.unwrap());
        health.mark_serving(Instant::now());
        assert!(
            health.claim_probe().is_none(),
            "old claimed work still owns retirement"
        );
        health.retire_probe(intent, true);
        let next = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let current = claim(&health).await;
        health.mark_fatal();
        health.retire_probe(current, true);
        health.mark_serving(Instant::now());
        assert!(!next.await.unwrap());
        assert!(!health.check_forward().await);
    }

    #[test]
    fn expired_work_that_drains_before_a_query_still_requires_new_success() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.observe_work(start, true);
        let drained = start + TIMEOUT;
        health.heartbeat(drained);
        health.observe_work(drained, false);
        assert!(!health.check(drained));
        health.observe_work(drained, true);
        assert!(
            !health.check(drained),
            "a new arrival is not recovery evidence"
        );
        health.record_business_success(epoch, drained + Duration::from_millis(1));
        assert!(health.check(drained + Duration::from_millis(1)));
    }

    #[tokio::test]
    async fn compute_before_a_later_control_outage_cannot_prove_recovery() {
        let timeout = Duration::from_millis(300);
        let started = Instant::now() - Duration::from_millis(240);
        let health = std::sync::Arc::new(Health::new(timeout, started));
        health.mark_serving(started);
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        health.note_probe_compute_finished(intent);
        tokio::time::sleep(Duration::from_millis(100)).await;
        health.heartbeat(Instant::now());
        health.retire_probe(intent, true);
        assert!(
            !first.await.unwrap(),
            "retirement after an outage cannot relabel older compute as recovery"
        );
    }

    #[test]
    fn busy_deadline_expires_business_evidence_even_when_the_loop_is_current() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        let epoch = health.mark_serving(start);
        health.record_business_success(epoch, start);
        health.observe_work(start, true);
        health.heartbeat(start + TIMEOUT);
        assert!(!health.check(start + TIMEOUT));
        health.observe_work(start + TIMEOUT, false);
        assert!(
            !health.check(start + TIMEOUT),
            "expired pre-fault business is not recovery"
        );
    }

    #[test]
    fn maintenance_requires_new_compute_to_recover_an_observed_fault() {
        let start = Instant::now();
        let health = Health::new(TIMEOUT, start);
        health.mark_serving(start);
        health.observe_work(start, true);
        health.heartbeat(start + TIMEOUT);
        assert!(!health.check(start + TIMEOUT));

        health.begin_maintenance();
        let resumed = start + TIMEOUT + Duration::from_secs(1);
        let epoch = health.mark_serving(resumed);
        health.observe_work(resumed, true);
        assert!(health.snapshot().last_business_success.is_none());
        assert!(
            !health.check(resumed),
            "a lifecycle round trip is not proof of compute recovery"
        );

        health.record_business_success(epoch, resumed + Duration::from_millis(1));
        assert!(health.check(resumed + Duration::from_millis(1)));
    }

    #[tokio::test]
    async fn a_later_caller_keeps_the_first_callers_deadline() {
        let health = active_health(Duration::from_millis(100));
        let heartbeat = tokio::spawn({
            let health = health.clone();
            async move {
                loop {
                    health.heartbeat(Instant::now());
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        });
        let first = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let second = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        assert!(!first.await.unwrap());
        assert!(!tokio::time::timeout(Duration::from_millis(25), second)
            .await
            .expect("joined deadline was extended")
            .unwrap());
        assert!(health.claim_probe().is_none());
        health.retire_probe(intent, false);
        heartbeat.abort();
    }

    #[tokio::test]
    async fn explicit_compute_time_survives_a_callback_after_control_recovery() {
        let timeout = Duration::from_secs(1);
        let started = Instant::now() - Duration::from_millis(500);
        let health = std::sync::Arc::new(Health::new(timeout, started));
        health.mark_serving(started);
        let check = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let intent = claim(&health).await;
        let completed_at = Instant::now();
        assert!(completed_at < started + timeout);
        tokio::time::sleep(Duration::from_millis(650)).await;
        let callback_at = Instant::now();
        assert!(callback_at >= started + timeout);
        assert!(
            callback_at < intent.deadline,
            "the shared probe deadline must not explain this failure"
        );
        health.heartbeat(callback_at);
        health.note_probe_compute_finished_at(intent, completed_at);
        health.retire_probe(intent, true);
        assert!(
            Instant::now() < intent.deadline,
            "retirement must still be within the original check budget"
        );
        assert!(
            !check.await.unwrap(),
            "late callback at {callback_at:?} must retain pre-fault compute time {completed_at:?}"
        );
    }
}
