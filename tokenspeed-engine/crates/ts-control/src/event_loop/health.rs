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
use crate::forward_health::Probe;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LivenessVote {
    Blocked,
    Pad,
    Probe,
}

#[derive(Default)]
pub(super) struct HealthRelay {
    pub(super) all_retired: bool,
    pub(super) any_failed: bool,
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

/// Admissions follow batch order. Only probe rows need their full origin at commit.
#[derive(Default)]
pub(super) struct ForwardEvidence {
    pub(super) epoch: Option<u64>,
    admissions: Vec<u64>,
    probes: Vec<(usize, RequestOrigin)>,
    pub(super) has_business: bool,
}

impl ForwardEvidence {
    fn push(&mut self, admission: u64, origin: RequestOrigin) {
        self.has_business |= origin.is_business();
        if origin.is_probe() {
            self.probes.push((self.admissions.len(), origin));
        }
        self.admissions.push(admission);
    }

    pub(super) fn has_probe_rows(&self) -> bool {
        !self.probes.is_empty()
    }

    pub(super) fn mark_planned(
        &self,
        health: Option<&mut ForwardHealth>,
        batch: Option<&ForwardBatchView>,
    ) {
        if let (Some(health), Some(batch)) = (health, batch) {
            for &(row, origin) in &self.probes {
                health.mark_planned(&batch.request_ids[row], self.admissions[row], origin);
            }
        }
    }
}

impl<D: DataPlane, F: Frontend> EventLoop<D, F> {
    /// Publish this rank's progress to its transport. The host enters serving
    /// after warm-up and frontend registration.
    pub fn attach_health(&mut self, health: Arc<Health>) {
        self.forward_health = Some(ForwardHealth::new(
            health.clone(),
            self.ranks.mesh.rank(),
            self.outputs.role(),
        ));
        if self.outputs.role() != crate::output::Role::Decode {
            self.replay_retirements
                .get_or_insert_with(ReplayRetirements::default);
        }
        self.health = Some(health);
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
            health.mark_serving(Instant::now());
        }
        Ok(true)
    }

    pub(super) fn begin_health_maintenance(&self) {
        if let Some(health) = &self.health {
            if health.snapshot().lifecycle == HealthLifecycle::Serving {
                health.begin_maintenance();
            }
        }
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
            health.observe_work(Instant::now(), true);
        }
    }

    fn business_work(
        &self,
        reported_sizes: Option<&SchedulerSizes>,
        events: &[ForwardEvent],
    ) -> bool {
        if self
            .in_flight
            .iter()
            .any(|flight| flight.evidence.has_business)
            || !self.withheld.is_empty()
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
        if self.outputs.num_business_running() == compiling_business {
            return false;
        }
        // Remote-only waits cannot produce a local model commit. Once D
        // receives KV, the ready/decoding request counts as local work.
        // P no longer owes a forward once its final prompt chunk committed.
        if self.outputs.role() == crate::output::Role::Plain {
            return true;
        }
        let sizes = reported_sizes
            .cloned()
            .unwrap_or_else(|| self.scheduler.sizes());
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
            self.scheduler.business_waiting_size() > 0
                || self.outputs.unfinished_business_prompts()
                    > sizes.bootstrapping + self.staged.len() + compiling_business
        }
    }

    /// Lifecycle snapshots change before work that may wait on the device.
    /// Only completed restoration starts a new generation with empty evidence.
    pub(super) fn update_health_lifecycle(&self, memory_resident: bool) {
        let Some(health) = &self.forward_health else {
            return;
        };
        let available = memory_resident
            && !self.startup_origin
            && !self.stopping
            && !self.controls.admit_blocked()
            && !self.controls.releasing_or_released()
            && !self.collective_resume_pending
            && self.cache_clear_started.is_none();
        match (health.health.snapshot().lifecycle, available) {
            (HealthLifecycle::Serving, false) => health.health.begin_maintenance(),
            (HealthLifecycle::Maintenance, true) => {
                health.health.mark_serving(Instant::now());
            }
            _ => {}
        }
    }

    /// Prepare or cancel an internal admission at a replica-identical boundary.
    /// A cancellation suppresses this round's forwards and feeds Abort through
    /// the ordinary tail after older dispatched rows have committed.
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
        let Some(health) = self.forward_health.as_mut() else {
            return Err(LoopError::Control(
                "replica health configuration differs across ranks".to_owned(),
            ));
        };
        match command {
            HealthCommand::Liveness { id, epoch } => {
                health.begin_liveness(id, epoch);
                Ok(None)
            }
            HealthCommand::Cancel { id } => {
                let Some(probe) = health.cancel(id) else {
                    return Ok(None);
                };
                let rid = probe.rid.clone();
                if let Some(state) = self.outputs.state(&rid) {
                    let expected_origin = RequestOrigin::Probe {
                        id: probe.id,
                        epoch: probe.epoch,
                    };
                    if state.admission != probe.admission || state.origin != expected_origin {
                        return Err(LoopError::Control(
                            "a private probe routing key changed admission before retirement"
                                .to_owned(),
                        ));
                    }
                    self.outputs.mark_abort(&rid, false);
                    let committed = self.outputs.reap_unscheduled(&rid);
                    released.extend(committed.released);
                }
                Ok(Some(rid))
            }
            HealthCommand::Start { id, epoch } => {
                let mut proceed = !owner || (!busy && health.claim(id, epoch));
                let snapshot = health.health.snapshot();
                let available = proceed
                    && snapshot.lifecycle == HealthLifecycle::Serving
                    && snapshot.epoch == epoch
                    && !self.startup_origin
                    && !self.stopping
                    && self.cache_clear_started.is_none()
                    && !self.controls.admit_blocked()
                    && !self.controls.releasing_or_released()
                    && !self.collective_resume_pending;
                let replica = &self.ranks.replica;
                // Output state may be gone before the device releases a rejected
                // request at the round tail. An early client abort also owns its
                // key until the matching Add arrives or the abort expires.
                let mut attempt = 0_u64;
                let (probe, admission) = loop {
                    let mut probe = Probe::new(id, epoch);
                    if attempt != 0 {
                        probe.rid = format!("{}_{attempt}", probe.rid);
                    }
                    let rid = &probe.rid;
                    let mut ready =
                        available && (attempt == 0 || !owner || health.permit_start_round());
                    let mut free = ready
                        && !released.contains(rid)
                        && self.outputs.state(rid).is_none()
                        && !self.outputs.has_pending_abort(rid)
                        && self.scheduler.request_token_size(rid) < 0;
                    let admission = if free {
                        let admission = ForwardHealth::admission(
                            &probe,
                            &self.config.limits,
                            self.outputs.role(),
                        );
                        ready = admission.is_some();
                        admission
                    } else {
                        None
                    };
                    // Vote before acquiring a row. A collision on any member
                    // retries the same check everywhere, under its original deadline.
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
                        break (probe, None);
                    }
                    if free {
                        break (probe, admission);
                    }
                    attempt += 1;
                };
                health.begin(probe);
                let Some(mut admission) = admission else {
                    health.reject_admission();
                    return Ok(None);
                };
                self.outputs.assign_admission(&mut admission.state);
                admission.spec.admission_id = admission.state.admission;
                health.assign_admission(admission.state.admission);
                self.data_plane.admit(std::slice::from_ref(&admission))?;
                let rid = admission.rid.clone();
                self.outputs
                    .register(rid.clone(), admission.state, &admission.sampling_params);
                let submitted = match self.outputs.role() {
                    crate::output::Role::Plain => self.scheduler.submit_requests(&[admission.spec]),
                    crate::output::Role::Prefill => self
                        .scheduler
                        .submit_local_probe(&admission.spec, LocalProbePlan::Prefill),
                    crate::output::Role::Decode => unreachable!("D uses an idle forward"),
                };
                if let Err(error) = submitted {
                    let failed = self.outputs.fail_unscheduled(
                        &rid,
                        &format!("Local probe admission failed: {}", error.what()),
                        None,
                    );
                    released.extend(failed.released);
                    health.fail_submission();
                } else {
                    health.note_admitted();
                }
                Ok(None)
            }
        }
    }

    /// Before planning an unstarted probe, let every replica member finish
    /// admission and the round's blocking head work. The owner then checks its
    /// native deadline and broadcasts an irrevocable permission for this round.
    /// If the scheduler does not select the probe, the next round needs another
    /// permission. Normal DP and device-queue delays after selection belong to
    /// that submitted round and keep its ordinary retirement ownership.
    pub(super) fn permit_probe_round(
        &mut self,
        released: &mut Vec<String>,
    ) -> Result<Option<String>, LoopError> {
        let Some(health) = self
            .forward_health
            .as_ref()
            .filter(|health| health.needs_start_permission())
        else {
            return Ok(None);
        };
        let id = health
            .active
            .as_ref()
            .map(|probe| probe.id)
            .or_else(|| health.liveness.as_ref().map(|probe| probe.id))
            .expect("a pending probe has an id");
        // A scheduler may reject a request after the shared preflight. Keep
        // that member in the vote so no peer can dispatch the rejected row.
        let member_ready = health.active.as_ref().is_none_or(|probe| !probe.failed)
            && health
                .liveness
                .as_ref()
                .is_none_or(|probe| health.health.liveness_available(probe.epoch));
        let replica = &self.ranks.replica;
        let members_ready = if replica.size() > 1 {
            // Probe-only readiness, before the owner's monotonic decision: a
            // slow follower must not inherit a permit chosen while it was still
            // preparing its admission, gate, storage, or shared-L2 work.
            self.ranks
                .mesh
                .all_gather(replica, &[u8::from(member_ready)])?
                .iter()
                .all(|row| row.as_slice() == [1])
        } else {
            member_ready
        };
        let owner = self.owns_frontend();
        let permitted = owner
            && members_ready
            && self
                .forward_health
                .as_ref()
                .expect("configured above")
                .permit_start_round();
        let permitted = if replica.size() == 1 {
            permitted
        } else {
            let payload = if owner {
                vec![u8::from(permitted)]
            } else {
                Vec::new()
            };
            let payload = self.ranks.mesh.broadcast(replica, 0, payload)?;
            let [permitted] = payload.as_slice() else {
                return Err(RelayError::Truncated.into());
            };
            *permitted != 0
        };
        if permitted {
            return Ok(None);
        }
        self.apply_health_command(Some(HealthCommand::Cancel { id }), released)
    }

    /// Scheduler ownership, old rows and forward-queue release all have to
    /// retire. The normal replica relay intersects this observation.
    pub(super) fn health_retirement_status(&self) -> Option<(bool, bool)> {
        let health = self.forward_health.as_ref()?;
        if let Some(probe) = &health.liveness {
            return Some((
                probe.completed || probe.cancelled,
                probe.cancelled || !health.health.liveness_available(probe.epoch),
            ));
        }
        let probe = health.active.as_ref()?;
        if probe.admission == 0 {
            return Some((probe.released, true));
        }
        let rows_pending = self.in_flight.iter().any(|flight| {
            flight.evidence.probes.iter().any(|(_, origin)| {
                *origin
                    == RequestOrigin::Probe {
                        id: probe.id,
                        epoch: probe.epoch,
                    }
            })
        });
        let fence_completed = probe
            .retirement
            .zip(self.replay_retirements.as_ref())
            .is_some_and(|(id, fences)| fences.completed >= id);
        let ready = probe.released
            && fence_completed
            && !rows_pending
            && self.outputs.state(&probe.rid).is_none()
            && self.scheduler.request_token_size(&probe.rid) < 0;
        let completed = match self.outputs.role() {
            crate::output::Role::Plain => probe.prefill_completed && probe.decode_completed,
            crate::output::Role::Prefill => probe.prefill_completed,
            crate::output::Role::Decode => unreachable!("D liveness has no request rows"),
        };
        Some((ready, probe.failed || !completed))
    }

    pub(super) fn finish_health_round(
        &mut self,
        stop: bool,
        memory_resident: bool,
        reported_sizes: Option<&SchedulerSizes>,
        events: &[ForwardEvent],
    ) {
        if let Some(health) = &self.health {
            let now = Instant::now();
            // The owner already sampled these counts while publishing load.
            debug_assert_eq!(reported_sizes.is_some(), self.owns_frontend());
            let committed = self.committed_business_success.take();
            // Read-ahead can observe shutdown before this round agrees to exit.
            if stop || self.stopping || !memory_resident || self.health_maintenance() {
                self.begin_health_maintenance();
            } else {
                if health.snapshot().lifecycle == HealthLifecycle::Maintenance {
                    health.mark_serving(now);
                }
                if let Some((epoch, completed_at)) = committed {
                    health.record_business_success(epoch, completed_at);
                }
                health.observe_work(now, self.business_work(reported_sizes, events));
            }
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
        let dp = self.dp_round(None, false, stop, false, LivenessVote::Blocked)?;
        let forwarded = dp.as_ref().is_some_and(|dp| dp.idle_forward);
        if let Some(dp) = dp.filter(|dp| dp.idle_forward) {
            if self.copies_confirmed_at.is_none() {
                let data_plane = &mut self.data_plane;
                ArcMutexGuard::unlocked(&mut self.scheduler, || data_plane.idle_forward(&dp))?;
            } else {
                self.data_plane.idle_forward(&dp)?;
            }
        }
        self.note_forward(forwarded)?;

        Ok((true, 0))
    }

    pub(super) fn liveness_vote(&self, may_request: bool) -> LivenessVote {
        if self.outputs.role() != crate::output::Role::Decode
            || self.stopping
            || self.startup_origin
        {
            return LivenessVote::Blocked;
        }
        let Some(health) = &self.forward_health else {
            return LivenessVote::Blocked;
        };
        match health.health.snapshot().lifecycle {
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
        self.forward_health
            .as_mut()
            .expect("local liveness intent")
            .complete_liveness(completed_at);

        Ok(())
    }

    // An older eager-grammar commit can remove these RIDs before dispatch.
    pub(super) fn capture_forward_evidence(
        &self,
        batch: Option<&ForwardBatchView>,
    ) -> ForwardEvidence {
        let mut evidence = ForwardEvidence::default();
        if let Some(batch) = batch {
            evidence.admissions.reserve(batch.request_ids.len());
            for rid in &batch.request_ids {
                let (admission, origin) = self
                    .outputs
                    .state(rid)
                    .map_or((0, RequestOrigin::Business), |s| (s.admission, s.origin));
                evidence.push(admission, origin);
            }
        }
        evidence
    }

    pub(super) fn commit_with_health(
        &mut self,
        batch: &ForwardBatchView,
        input_logprobs: Option<&InputLogprobPlan>,
        result: &ForwardResult,
        evidence: ForwardEvidence,
        completed_at: Instant,
    ) -> Result<Committed, LoopError> {
        // Commit can remove output state. Inspect cancellation and NaN flags first.
        let failed_probe_rows: Vec<usize> = evidence
            .probes
            .iter()
            .filter_map(|&(row, _)| {
                let failed = result
                    .nan_flags
                    .as_ref()
                    .is_some_and(|flags| flags.get(row).is_some_and(|flag| *flag != 0))
                    || self
                        .outputs
                        .state(&batch.request_ids[row])
                        .is_some_and(|state| state.numerical_error_detected || state.to_abort);
                failed.then_some(row)
            })
            .collect();

        let admissions = if evidence.epoch.is_some() {
            evidence.admissions.as_slice()
        } else {
            &[]
        };
        let (committed, business_success) =
            self.outputs
                .commit_with_evidence(batch, input_logprobs, result, admissions)?;
        if let Some(coordinator) = self.forward_health.as_mut() {
            for (row, origin) in evidence.probes {
                let valid = admissions.get(row).is_some_and(|admission| {
                    *admission != 0
                        && committed
                            .successful_rows
                            .iter()
                            .any(|fact| fact.row == row && fact.admission == *admission)
                }) && (self.outputs.role() != crate::output::Role::Prefill
                    || usize::try_from(batch.input_lengths[row])
                        .is_ok_and(|rows| rows >= self.config.limits.probe_prefill_tokens));
                coordinator.record_row(
                    origin,
                    valid,
                    failed_probe_rows.contains(&row),
                    row >= batch.num_extends,
                    completed_at,
                );
            }
        }
        if business_success {
            self.committed_business_success = evidence.epoch.map(|epoch| (epoch, completed_at));
        }
        Ok(committed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_rows_keep_batch_indices_without_counting_warmup_as_business() {
        let mut evidence = ForwardEvidence::default();
        let probe = RequestOrigin::Probe { id: 7, epoch: 3 };
        evidence.push(4, RequestOrigin::Startup);
        assert!(!evidence.has_probe_rows());
        evidence.push(5, probe);
        assert!(!evidence.has_business);
        evidence.push(6, RequestOrigin::Business);
        assert!(evidence.has_business);
        assert!(evidence.has_probe_rows());
        assert_eq!(evidence.admissions, [4, 5, 6]);
        assert_eq!(evidence.probes, [(1, probe)]);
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
