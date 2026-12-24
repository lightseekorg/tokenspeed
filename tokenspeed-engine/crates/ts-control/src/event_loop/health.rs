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

//! Health integration at the existing round, dispatch and commit boundaries.
//! Keep device work and replica collectives on the scheduling thread.
use super::*;
use crate::{
    forward_health::{Command as HealthCommand, ComputeProbe, Phase, Probe},
    health::{Health, HealthLifecycle},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LivenessVote {
    Blocked,
    Pad,
    Probe,
}

impl LivenessVote {
    /// Appended to the existing attention-DP row, in the same order on every rank.
    pub(super) fn fields(self, local_probe: bool) -> [i64; 3] {
        [
            i64::from(self == Self::Probe),
            i64::from(self != Self::Blocked),
            i64::from(local_probe),
        ]
    }

    pub(super) fn independent(self, tokens: i64, stop: bool, width: usize) -> Option<DpRound> {
        // Device consumers index metadata by world rank even without a DP gather.
        (self == Self::Probe && tokens == 0 && !stop).then(|| DpRound {
            num_tokens: vec![0; width],
            batch_sizes: vec![0; width],
            num_extends: vec![0; width],
            prompt_logprob_ranks: Vec::new(),
            idle_forward: true,
            liveness_probe: true,
            probe_only: true,
        })
    }
}

/// The group decides what to run. Only a rank with a local intent synchronizes
/// its idle forward, including ordinary padding for another rank's business.
pub(super) struct DpHealth {
    pub(super) liveness_probe: bool,
    pub(super) probe_only: bool,
}

impl DpHealth {
    pub(super) fn resolve(rows: &[Vec<i64>], any_work: bool, stop: bool) -> Self {
        const REQUEST: usize = 7;
        const CAN_PAD: usize = 8;
        const PROBE_ONLY: usize = 9;
        let liveness_probe = !stop
            && !any_work
            && rows.iter().any(|row| row[REQUEST] != 0)
            && rows.iter().all(|row| row[CAN_PAD] != 0);
        Self {
            liveness_probe,
            probe_only: liveness_probe
                || (any_work && rows.iter().all(|row| row[0] == 0 || row[PROBE_ONLY] != 0)),
        }
    }
}

#[derive(Default)]
pub(super) struct HealthRelay {
    all_retired: bool,
    any_failed: bool,
    enabled: bool,
}

impl HealthRelay {
    pub(super) fn new(status: Option<(bool, bool)>) -> Self {
        let (all_retired, any_failed) = status.unwrap_or((true, false));
        Self {
            all_retired,
            any_failed,
            enabled: status.is_some(),
        }
    }

    pub(super) fn report(&self) -> Option<Vec<u8>> {
        self.enabled
            .then(|| vec![u8::from(self.all_retired), u8::from(self.any_failed)])
    }

    pub(super) fn merge<'a>(
        &mut self,
        parts: &mut impl Iterator<Item = &'a [u8]>,
    ) -> Result<(), RelayError> {
        if self.enabled {
            let [retired, failed] = parts.next().ok_or(RelayError::Truncated)? else {
                return Err(RelayError::Truncated);
            };
            self.all_retired &= *retired != 0;
            self.any_failed |= *failed != 0;
        }
        Ok(())
    }
}

/// Raw counts and the one reserved row's contribution from the same scheduler snapshot.
pub(super) struct SchedulerWork {
    sizes: SchedulerSizes,
    probe_waiting: bool,
    probe_tokens: i64,
}

impl SchedulerWork {
    fn business_waiting(&self) -> usize {
        self.sizes.waiting - usize::from(self.probe_waiting)
    }
}

/// Each in-flight batch keeps one admission cutoff and at most one
/// private row. Ordinary decode requires no extra per-row allocations.
#[derive(Default, Clone, Copy)]
pub(super) struct ForwardEvidence {
    epoch: u64,
    admitted_through: u64,
    pub(super) probe: Option<usize>,
    pub(super) has_business: bool,
}

impl ForwardEvidence {
    pub(super) fn probe_only(self) -> bool {
        self.probe.is_some() && !self.has_business
    }

    fn capture(
        ids: &[String],
        startup: bool,
        probe: Option<&ComputeProbe>,
        epoch: u64,
        admitted_through: u64,
    ) -> Self {
        let probe = probe.and_then(|p| ids.iter().position(|rid| rid == &p.rid));
        Self {
            epoch,
            admitted_through,
            probe,
            has_business: !startup && ids.len() > usize::from(probe.is_some()),
        }
    }
}

impl<D: DataPlane, F: Frontend> EventLoop<D, F> {
    /// Registration precedes serving and all warmup work drains before admission.
    pub fn attach_health(&mut self, health: Arc<Health>, query_shard_size: usize) {
        let role = self.outputs.role();
        if role != crate::output::Role::Decode {
            self.replay_retirements
                .get_or_insert_with(ReplayRetirements::default);
        }
        self.health = Some(ForwardHealth::new(
            health,
            self.ranks.mesh.rank(),
            role,
            query_shard_size,
        ));
    }
    pub(super) fn mark_health_fatal(&self) {
        if let Some(h) = &self.health {
            h.shared.mark_fatal();
        }
    }

    pub(super) fn observe_local_stop(&mut self, source: &InputSource) {
        // Only the frontend owner publishes local stop state. Followers must
        // wait for the relay so probe admission sees the same lifecycle.
        if self.owns_frontend()
            && matches!(
                source,
                InputSource::Local {
                    stop_requested: true,
                    ..
                }
            )
        {
            self.stop_serving();
        }
    }

    pub(super) fn stop_serving(&mut self) {
        self.stopping = true;
        self.begin_health_maintenance();
    }
    fn reserved(&mut self, rid: &str) -> Option<&mut ComputeProbe> {
        self.health
            .as_mut()?
            .active
            .as_mut()?
            .row
            .as_mut()
            .filter(|p| p.rid == rid)
    }
    pub(super) fn abort_reserved_probe(&mut self, rid: &str) -> bool {
        let Some(p) = self.reserved(rid) else {
            return false;
        };
        // An early abort belongs to the next client Add. A refused Add
        // already owns its terminal reply and cannot cancel a later reuse.
        if !p.refused_client_add {
            self.outputs.defer_client_abort(rid);
        }
        true
    }
    pub(super) fn refuse_probe_collision(&mut self, rid: &str) -> bool {
        let Some(p) = self.reserved(rid) else {
            return false;
        };
        p.refused_client_add = true;
        true
    }
    pub(super) fn refuse_reserved_request(
        &mut self,
        mut admission: Admission,
        outputs: &mut Vec<StreamedOutput>,
    ) {
        admission.state.abort(
            "Request id is reserved by an internal operation; retry with a new request id",
            true,
            Some(409),
        );
        outputs.extend(
            self.outputs
                .publish_finished_at_admission(&admission.rid, admission.state),
        );
    }
    /// Start the heartbeat only after registration on all owners sharing the
    /// first serving round. Independent replicas need no cross-DP barrier.
    pub fn start_serving_health(&mut self, stop: &AtomicBool) -> Result<bool, LoopError> {
        // Coordinated DP spans all replica members. Independent replicas
        // agree only within their own TP/PP group.
        let group = self.ranks.dp.as_ref().unwrap_or(&self.ranks.replica);
        if !self.ranks.mesh.startup_barrier(group, stop)? {
            return Ok(false);
        }
        if let Some(health) = &self.health {
            health.shared.mark_serving(Instant::now());
        }
        Ok(true)
    }

    pub(super) fn finish_relayed_probe(&mut self, stop: bool, report: HealthRelay) {
        if stop {
            self.stop_serving();
        }
        if let Some(h) = &mut self.health {
            h.finish(report.all_retired, report.any_failed);
        }
    }

    pub(super) fn begin_health_maintenance(&self) {
        self.update_health_lifecycle(false);
    }

    pub(super) fn health_maintenance(&self) -> bool {
        self.controls.admit_blocked()
            || self.controls.releasing_or_released()
            || self.controls.reload_pending()
            || self.cache_clear_started.is_some()
            || self.collective_resume_pending
    }

    pub(super) fn observe_business_work(&self) {
        if let Some(health) = &self.health {
            health.shared.observe_work(Instant::now(), true);
        }
    }

    fn scheduler_work(&self) -> SchedulerWork {
        let sizes = self.scheduler.sizes();
        let (probe_waiting, probe_tokens) = self
            .health
            .as_ref()
            .and_then(ForwardHealth::row)
            .map_or((false, 0), |p| self.scheduler.request_load(&p.rid));
        SchedulerWork {
            sizes,
            probe_waiting,
            probe_tokens,
        }
    }

    /// The reserved RID stays private through retirement. Only hide its output
    /// contribution while the registered admission still matches the probe.
    pub(super) fn frontend_load(&mut self) -> (Load, SchedulerWork) {
        let work = self.scheduler_work();
        let mut registered = self.outputs.num_running();
        let mut resident = self.outputs.num_resident_tokens();
        let mut waiting = work.sizes.waiting;
        let mut pending = work.sizes.pending_prefill_tokens;
        if let Some(state) = self
            .health
            .as_ref()
            .and_then(ForwardHealth::row)
            .and_then(|p| {
                self.outputs
                    .state(&p.rid)
                    .filter(|s| s.admission == p.admission)
            })
        {
            registered -= 1;
            waiting = work.business_waiting();
            pending -= work.probe_tokens;
            resident -= state.prompt_len + state.output_ids.len() as i64;
        }
        let load = Load {
            num_running: registered
                .checked_sub(waiting)
                .expect("waiting requests must be registered") as i64,
            num_waiting: waiting as i64,
            kv_active_pages: i64::from(self.active_pages()),
            kv_total_pages: self.config.kv_total_pages,
            kv_used_pages: self.config.kv_total_pages - i64::from(work.sizes.empty_lcm_blocks),
            num_resident_tokens: resident,
            num_waiting_uncached_tokens: pending,
            prefill_work: self.prefill_work_projection(),
        };
        (load, work)
    }

    fn business_work(
        &self,
        reported_sizes: Option<SchedulerWork>,
        events: &[ForwardEvent],
    ) -> bool {
        if self
            .in_flight
            .iter()
            .any(|flight| flight.evidence.has_business)
            || (!self.controls.admit_blocked() && !self.withheld.is_empty())
            || self.epd_gate.as_ref().is_some_and(|gate| gate.has_ready())
        {
            return true;
        }
        // Grammar compilation is asynchronous CPU work. Its output states
        // exist before scheduler admission, so exclude them from local work.
        let compiling_business = self
            .grammar_queue
            .iter()
            .filter(|(submission, _, _)| {
                self.outputs.state(&submission.rid).is_some_and(|state| {
                    state.origin.is_business() && state.admission == submission.spec.admission_id
                })
            })
            .count();
        // Startup is drained before serving. At most one remaining state
        // belongs to a private request, even when business joins an idle check.
        let private = self
            .health
            .as_ref()
            .and_then(ForwardHealth::row)
            .is_some_and(|p| self.outputs.state(&p.rid).is_some());
        // Staged embeddings are registered but cannot run until every rank receives them.
        if self.outputs.num_running()
            == compiling_business + self.staged.len() + usize::from(private)
        {
            return false;
        }
        // Remote-only waits cannot produce a local model commit. Once D
        // receives KV, the ready/decoding request counts as local work.
        // P no longer owes a forward once its final prompt chunk committed.
        if self.outputs.role() == crate::output::Role::Plain {
            return true;
        }
        let work = reported_sizes.unwrap_or_else(|| self.scheduler_work());
        let sizes = &work.sizes;
        if self.outputs.role() == crate::output::Role::Decode {
            // Bootstrap feedback enters Waiting *after* planning. Only rows
            // still queued after a scheduling opportunity count as blocked.
            sizes.running > 0
                || (sizes.waiting > 0
                    && sizes.waiting
                        > events
                            .iter()
                            .filter(|event| {
                                event.kind == ForwardEventKind::PdBootstrapped
                                    && self.outputs.state(&event.request_id).is_some()
                            })
                            .count())
        } else {
            // A local P probe can queue behind completed prompts that still
            // hold rows for transfer. It owes no business completion.
            work.business_waiting() > 0
                || self.outputs.unfinished_business_prompts()
                    > sizes.bootstrapping + self.staged.len() + compiling_business
        }
    }

    /// Lifecycle snapshots change before work that may wait on the device.
    /// Only completed restoration starts a new generation with empty evidence.
    pub(super) fn update_health_lifecycle(&self, resident: bool) -> bool {
        self.health.as_ref().is_some_and(|h| {
            if !self.stopping && matches!(self.controls.drain(), Some(Drain::Pause)) {
                h.shared.begin_pause_drain();
                return false;
            }
            h.shared.set_available(
                resident && !self.startup_origin && !self.stopping && !self.health_maintenance(),
            )
        })
    }

    pub(super) fn apply_health_command(
        &mut self,
        command: Option<HealthCommand>,
        released: &mut Vec<String>,
    ) -> Result<Option<String>, LoopError> {
        let Some(command) = command else {
            return Ok(None);
        };
        let owner = self.owns_frontend();
        let busy = owner
            && matches!(command, HealthCommand::Start { .. })
            && self.business_work(None, &[]);
        let Some(h) = self.health.as_mut() else {
            return Err(LoopError::Control(
                "replica health configuration differs across ranks".into(),
            ));
        };
        let (id, epoch) = match command {
            HealthCommand::Liveness { id, epoch } => {
                h.begin(Probe::new(id, epoch));
                return Ok(None);
            }
            HealthCommand::Cancel { id } => {
                let Some(p) = h.active.as_mut().filter(|p| p.id == id) else {
                    return Ok(None);
                };
                p.phase = Phase::Cancelled;
                let Some(row) = &p.row else { return Ok(None) };
                let rid = row.rid.clone();
                if let Some(state) = self.outputs.state(&rid) {
                    if state.admission != row.admission || state.origin != p.origin() {
                        return Err(LoopError::Control(
                            "probe admission changed before retirement".into(),
                        ));
                    }
                    self.outputs.mark_abort(&rid, false);
                    released.extend(self.outputs.reap_unscheduled(&rid).released);
                }
                return Ok(Some(rid));
            }
            HealthCommand::Start { id, epoch } => (id, epoch),
        };
        let mut proceed = !owner || (!busy && h.claim(id, epoch));
        let snapshot = h.shared.snapshot();
        let available =
            proceed && snapshot.lifecycle == HealthLifecycle::Serving && snapshot.epoch == epoch;
        let replica = &self.ranks.replica;
        // All members pick the same free key before acquiring any row.
        // Rejected inputs may still own a device release in this round.
        let mut attempt = 0_u64;
        let mut probe = Probe::new(id, epoch);
        let admission = loop {
            let mut key = format!("__ts_local_health_{epoch}_{id}");
            if attempt != 0 {
                key.push_str(&format!("_{attempt}"));
            }
            let rid = &key;
            let ready = available && (attempt == 0 || !owner || h.permit_start_round());
            let free = ready
                && !released.contains(rid)
                && self.outputs.state(rid).is_none()
                && !self.outputs.has_pending_abort(rid)
                && self.scheduler.request_token_size(rid) < 0;
            let admission = if free {
                h.admission(rid, &self.config.limits)
            } else {
                None
            };
            let mut ready = ready && (!free || admission.is_some());
            let mut free = free;
            if replica.size() > 1 {
                let votes = self.ranks.mesh.all_reduce(
                    replica,
                    &[i64::from(proceed), i64::from(ready), i64::from(free)],
                    Reduce::Min,
                )?;
                proceed = votes[0] != 0;
                ready = votes[1] != 0;
                free = votes[2] != 0;
            }
            if !proceed {
                return Ok(None);
            }
            if !ready {
                break None;
            }
            if free {
                break admission;
            }
            attempt += 1;
        };
        let Some(mut admission) = admission else {
            h.begin(probe);
            h.fail(Instant::now());
            return Ok(None);
        };
        self.outputs.assign_admission(&mut admission.state);
        admission.spec.admission_id = admission.state.admission;
        admission.state.origin = probe.origin();
        probe.row = Some(ComputeProbe {
            rid: admission.rid.clone(),
            admission: admission.state.admission,
            refused_client_add: false,
            retirement: None,
        });
        h.begin(probe);
        self.data_plane.admit(std::slice::from_ref(&admission))?;
        let rid = admission.rid.clone();
        self.outputs
            .register(rid.clone(), admission.state, &admission.sampling_params);
        let submitted = match self.outputs.role() {
            crate::output::Role::Plain => self.scheduler.submit_requests(&[admission.spec]),
            crate::output::Role::Prefill => {
                self.scheduler.submit_local_prefill_probe(&admission.spec)
            }
            crate::output::Role::Decode => unreachable!("D uses an idle forward"),
        };
        if let Err(error) = submitted {
            let failed = self.outputs.fail_unscheduled(
                &rid,
                &format!("Local probe admission failed: {}", error.what()),
                None,
            );
            released.extend(failed.released);

            h.fail(Instant::now());
        } else {
            h.trace("admitted");
        }
        Ok(None)
    }

    /// The owner checks the deadline after the slowest peer reaches the gate.
    pub(super) fn permit_probe_round(
        &mut self,
        released: &mut Vec<String>,
    ) -> Result<Option<String>, LoopError> {
        let owner = self.owns_frontend();
        let Some(h) = &mut self.health else {
            return Ok(None);
        };
        let Some(p) = &h.active else { return Ok(None) };
        if p.phase != Phase::Pending || (p.row.is_none() && !h.pending_liveness()) {
            return Ok(None);
        }
        let id = p.id;
        let group = &self.ranks.replica;
        let ready = !p.failed && (p.row.is_some() || h.shared.liveness_available(p.epoch));
        let ready = if group.size() > 1 {
            self.ranks
                .mesh
                .all_gather(group, &[u8::from(ready)])?
                .iter()
                .all(|v| v.as_slice() == [1])
        } else {
            ready
        };
        // A peer rejected compute admission. Stamp the vote on the owner's
        // clock before a later business completion can race the release fence.
        if owner && !ready && p.row.is_some() && !p.failed {
            h.fail(Instant::now());
        }
        let mut permit = owner && ready && h.permit_start_round();
        if group.size() > 1 {
            let payload = if owner {
                vec![u8::from(permit)]
            } else {
                Vec::new()
            };
            permit = match self.ranks.mesh.broadcast(group, 0, payload)?.as_slice() {
                [0] => false,
                [1] => true,
                _ => return Err(RelayError::Truncated.into()),
            };
        }
        if permit {
            return Ok(None);
        }
        self.apply_health_command(Some(HealthCommand::Cancel { id }), released)
    }

    /// Decide under the scheduler lock before advance can drop the row.
    /// Record the fence only after the device accepts the release.
    pub(super) fn release_retirement(&mut self, released: &[String]) -> (Option<u64>, bool) {
        if released.is_empty() {
            return (None, false);
        }
        let probe = self
            .health
            .as_ref()
            .and_then(ForwardHealth::row)
            .is_some_and(|row| released.contains(&row.rid));
        let fence = if self.replay_fences_required || probe {
            self.issue_replay_retirement()
        } else {
            None
        };
        (fence, probe)
    }

    pub(super) fn probe_released(&mut self, retirement: Option<u64>) {
        if let Some(h) = &mut self.health {
            if let Some(row) = h.active.as_mut().and_then(|p| p.row.as_mut()) {
                row.retirement = retirement;
                h.trace("release_requested");
            }
        }
    }

    pub(super) fn health_retirement_status(&self) -> Option<(bool, bool)> {
        let h = self.health.as_ref()?;
        let p = h.active.as_ref()?;
        let complete = p.phase == Phase::Complete;
        let Some(row) = &p.row else {
            // D has no row. A rejected compute admission has no resources either.
            return Some((
                p.failed || p.phase != Phase::Pending,
                p.failed || p.phase == Phase::Cancelled || !h.shared.liveness_available(p.epoch),
            ));
        };
        let retired = row
            .retirement
            .zip(self.replay_retirements.as_ref())
            .is_some_and(|(id, f)| f.completed >= id)
            && !self
                .in_flight
                .iter()
                .any(|flight| flight.evidence.probe.is_some())
            && self.outputs.state(&row.rid).is_none()
            && self.scheduler.request_token_size(&row.rid) < 0;
        Some((retired, p.failed || !complete))
    }

    pub(super) fn finish_health_round(
        &mut self,
        stop: bool,
        resident: bool,
        sizes: Option<SchedulerWork>,
        events: &[ForwardEvent],
    ) {
        let committed = self.health.as_mut().and_then(|h| h.business.take());
        let serving = self.update_health_lifecycle(resident && !stop);
        let Some(h) = &self.health else { return };
        if let Some((epoch, at)) = committed {
            h.shared.record_business_success(epoch, at);
        }
        if serving || matches!(self.controls.drain(), Some(Drain::Pause)) {
            h.shared
                .observe_work(Instant::now(), self.business_work(sizes, events));
        }
    }

    pub(super) fn cancel_probe_round(
        &mut self,
        rid: String,
        stop: &mut bool,
        events: &mut Vec<ForwardEvent>,
        outputs: &mut Vec<StreamedOutput>,
        released: &mut Vec<String>,
    ) -> Result<(bool, usize), LoopError> {
        // No plan has been built, so there is no scheduled row to roll back.
        // Reap queued work through the ordinary tail, after older real rows.
        self.commit_down_to(0, events, outputs, released)?;
        events.push(pd_event(ForwardEventKind::Abort, &rid, -1));
        self.record_scheduler_metrics(None, &[], 0);
        self.pad_round(stop, LivenessVote::Blocked, true, false)?;
        Ok((true, 0))
    }

    /// Frozen and cancelled rounds can still owe a peer a padding forward.
    /// Allowing the gather to unlock is independent of the device copy fence.
    pub(super) fn pad_round(
        &mut self,
        stop: &mut bool,
        vote: LivenessVote,
        resident: bool,
        allow_unlock: bool,
    ) -> Result<bool, LoopError> {
        let dp = self.dp_round(None, false, stop, allow_unlock, vote, false)?;
        let padding = dp.as_ref().filter(|dp| resident && dp.idle_forward);
        if let Some(dp) = padding {
            let data_plane = &mut self.data_plane;
            if self.copies_confirmed_at.is_none() {
                ArcMutexGuard::unlocked(&mut self.scheduler, || data_plane.idle_forward(dp))?;
            } else {
                data_plane.idle_forward(dp)?;
            }
        }
        self.note_forward(padding.is_some(), dp.as_ref().is_some_and(|d| d.probe_only))?;
        Ok(padding.is_some())
    }

    pub(super) fn liveness_vote(&self, may_request: bool) -> LivenessVote {
        if self.outputs.role() != crate::output::Role::Decode
            || self.stopping
            || self.startup_origin
        {
            return LivenessVote::Blocked;
        }
        let Some(health) = &self.health else {
            return LivenessVote::Blocked;
        };
        match health.shared.snapshot().lifecycle {
            HealthLifecycle::Starting | HealthLifecycle::Fatal => LivenessVote::Blocked,
            HealthLifecycle::Serving
                if may_request && !self.health_maintenance() && health.pending_liveness() =>
            {
                LivenessVote::Probe
            }
            HealthLifecycle::Serving | HealthLifecycle::Maintenance => LivenessVote::Pad,
        }
    }

    pub(super) fn complete_liveness(&mut self, copies_clear: bool) -> Result<(), LoopError> {
        let data_plane = &mut self.data_plane;
        let completed_at = if copies_clear {
            ArcMutexGuard::unlocked(&mut self.scheduler, || data_plane.complete_idle_forward())?
        } else {
            data_plane.complete_idle_forward()?
        };
        let h = self.health.as_mut().expect("local liveness intent");
        h.record_step(true, completed_at);
        Ok(())
    }

    pub(super) fn observe_plan(&mut self, batch: Option<&ForwardBatchView>) -> ForwardEvidence {
        let (Some(batch), Some(h)) = (batch, self.health.as_mut()) else {
            return ForwardEvidence::default();
        };
        let evidence = ForwardEvidence::capture(
            &batch.request_ids,
            self.startup_origin,
            h.row(),
            h.shared.epoch(),
            self.outputs.last_admission_id(),
        );
        if evidence.probe.is_some() {
            if let Some(p) = &mut h.active {
                if p.phase == Phase::Pending {
                    p.phase = Phase::Dispatched;
                    h.trace("dispatched");
                }
            }
        }
        if evidence.has_business {
            h.shared.observe_work(Instant::now(), true);
        }
        evidence
    }

    pub(super) fn commit_with_health(
        &mut self,
        batch: &ForwardBatchView,
        logprobs: Option<&InputLogprobPlan>,
        result: &ForwardResult,
        evidence: ForwardEvidence,
        at: Instant,
    ) -> Result<Committed, LoopError> {
        let Some(h) = &mut self.health else {
            return Ok(self.outputs.commit(batch, logprobs, result)?);
        };
        // Sample before commit releases the row. Overlap can return extra
        // rows after the probe ended, just as for an ordinary request.
        let failed = evidence.probe.is_some_and(|i| {
            self.outputs.state(&batch.request_ids[i]).is_some_and(|s| {
                s.to_abort
                    || s.numerical_error_detected
                    || result
                        .nan_flags
                        .as_ref()
                        .is_some_and(|v| v.get(i).is_some_and(|&n| n != 0))
            })
        });
        let committed =
            self.outputs
                .commit_at(batch, logprobs, result, evidence.admitted_through)?;
        if let (Some(i), Some(p)) = (evidence.probe, h.row()) {
            let valid = committed.probe_success == Some(p.admission)
                && (self.outputs.role() != crate::output::Role::Prefill
                    || usize::try_from(batch.input_lengths[i])
                        .is_ok_and(|rows| rows >= h.query_shard_size));
            // The final P chunk cannot be retried after release. Record
            // missing query coverage now, before the release fence retires.
            let incomplete = !valid
                && self.outputs.role() == crate::output::Role::Prefill
                && committed.released.contains(&p.rid);
            if failed || incomplete {
                h.fail(at);
            } else if valid {
                h.record_step(i >= batch.num_extends, at);
            }
        }
        if committed.business_success {
            if matches!(self.controls.drain(), Some(Drain::Pause)) {
                // Count the last draining batch before finish_drain closes the pause.
                h.shared.record_business_success(evidence.epoch, at);
            } else {
                h.business = Some((evidence.epoch, at));
            }
        } else if committed.business_nan && self.outputs.role() == crate::output::Role::Decode {
            // A drain can commit several batches. Apply the preceding success
            // first so it cannot erase later failures from this same drain.
            if let Some((epoch, previous)) = h.business.take() {
                h.shared.record_business_success(epoch, previous);
            }
            h.shared.record_decode_nan(evidence.epoch, at);
        }
        Ok(committed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_rows_keep_batch_indices_without_counting_warmup_as_business() {
        let p = ComputeProbe {
            rid: "probe".into(),
            admission: 5,
            refused_client_add: false,
            retirement: None,
        };
        let ids = ["warmup".into(), p.rid.clone(), "client".into()];
        let startup = ForwardEvidence::capture(&ids[..1], true, None, 3, 4);
        assert!(!startup.has_business && startup.probe.is_none());
        let isolated = ForwardEvidence::capture(&ids[1..2], false, Some(&p), 3, 5);
        assert!(!isolated.has_business);
        assert_eq!(isolated.probe, Some(0));
        let mixed = ForwardEvidence::capture(&ids, false, Some(&p), 3, 6);
        assert!(mixed.has_business);
        assert_eq!(mixed.probe, Some(1));
        assert_eq!(mixed.admitted_through, 6);
    }
    #[test]
    fn dp_votes_distinguish_padding_from_probe_only_work() {
        let row = |tokens: i64, vote: LivenessVote, private: bool| {
            let [request, pad, probe] = vote.fields(private);
            [tokens, 0, 0, 0, 0, 0, 0, request, pad, probe]
        };
        let probe = row(0, LivenessVote::Probe, false);
        let pad = row(0, LivenessVote::Pad, false);
        let blocked = row(0, LivenessVote::Blocked, false);
        let client = row(1, LivenessVote::Blocked, false);
        let compute = row(1, LivenessVote::Blocked, true);
        for (rows, stop, live, private) in [
            ([probe, pad], false, true, true),
            ([probe, pad], true, false, false),
            ([pad, pad], false, false, false),
            ([blocked, probe], false, false, false),
            ([probe, client], false, false, false),
            ([compute, blocked], false, false, true),
            ([compute, client], false, false, false),
        ] {
            let any_work = rows.iter().any(|r| r[0] > 0);
            let decision = DpHealth::resolve(&rows.map(Vec::from), any_work, stop);
            assert_eq!(
                (decision.liveness_probe, decision.probe_only),
                (live, private)
            );
        }
    }

    #[test]
    fn replica_retirement_requires_all_members_and_preserves_any_failure() {
        let mut relay = HealthRelay::new(Some((true, false)));
        for row in [[1, 1], [0, 0], [1, 0]] {
            relay.merge(&mut std::iter::once(row.as_slice())).unwrap();
        }
        assert_eq!(relay.report(), Some(vec![0, 1]));
        assert!(relay.merge(&mut std::iter::empty()).is_err());
    }
}
