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

//! Replica-local probe ownership and ordinary request preparation.
//!
//! The owner alone uses its monotonic deadline. Start/cancel commands and
//! retirement observations ride the existing replica relay; clocks never do.

use std::{sync::Arc, time::Instant};

use ts_wire::{SamplingParams, TokenizedGenerateReqInput};

use crate::{
    codec::{Reader, Writer},
    health::{Health, HealthEpoch, ProbeIntent, ProbeMode},
    ingress::{self, Admission, Admitted, IngressLimits},
    output::Role,
    relay::RelayError,
    request::RequestOrigin,
};

/// Private replica control metadata; never decoded from frontend frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Command {
    /// Compute candidate. The owner claims it only after processing these inputs.
    Start {
        id: u64,
        epoch: HealthEpoch,
    },
    Cancel {
        id: u64,
    },
    Liveness {
        id: u64,
        epoch: HealthEpoch,
    },
}

pub(crate) fn encode(command: Option<Command>) -> Vec<u8> {
    let mut out = Writer::new();
    match command {
        None => out.u8(0),
        Some(Command::Start { id, epoch }) => {
            out.u8(1);
            out.u64(id);
            out.u64(epoch);
        }
        Some(Command::Liveness { id, epoch }) => {
            out.u8(3);
            out.u64(id);
            out.u64(epoch);
        }
        Some(Command::Cancel { id }) => {
            out.u8(2);
            out.u64(id);
        }
    }
    out.finish()
}

pub(crate) fn decode(bytes: &[u8]) -> Result<Option<Command>, RelayError> {
    let mut reader = Reader::new(bytes);
    let command = (|| match reader.u8()? {
        0 => Some(None),
        1 => Some(Some(Command::Start {
            id: reader.u64()?,
            epoch: reader.u64()?,
        })),
        2 => Some(Some(Command::Cancel { id: reader.u64()? })),
        3 => Some(Some(Command::Liveness {
            id: reader.u64()?,
            epoch: reader.u64()?,
        })),
        _ => None,
    })()
    .ok_or(RelayError::Truncated)?;
    reader.finish(command).ok_or(RelayError::Truncated)
}

pub(crate) struct Probe {
    pub id: u64,
    pub epoch: HealthEpoch,
    pub rid: String,
    pub admission: u64,
    pub failed: bool,
    pub cancelled: bool,
    /// Selected into an authorized ordinary scheduling round, not merely claimed.
    pub started: bool,
    pub prefill_completed: bool,
    pub decode_completed: bool,
    pub retirement: Option<u64>,
    pub released: bool,
    /// A colliding client Add was refused during this reservation. A later
    /// Abort for that submission must not follow the key past retirement.
    pub refused_client_add: bool,
    compute_observed: bool,
}

/// One synchronized idle round, with no scheduler admission or release fence.
pub(crate) struct Liveness {
    pub id: u64,
    pub epoch: HealthEpoch,
    pub completed: bool,
    pub cancelled: bool,
}

/// One active probe per replica. Only the frontend owner holds an intent.
pub(crate) struct ForwardHealth {
    pub health: Arc<Health>,
    pub active: Option<Probe>,
    pub liveness: Option<Liveness>,
    intent: Option<ProbeIntent>,
    rank: usize,
    role: Role,
}

impl Probe {
    pub fn new(id: u64, epoch: HealthEpoch) -> Self {
        Self {
            id,
            epoch,
            // This is a routing key only. Provenance is the explicit admission field.
            rid: format!("__ts_local_health_{}_{}", epoch, id),
            admission: 0,
            failed: false,
            cancelled: false,
            started: false,
            prefill_completed: false,
            decode_completed: false,
            retirement: None,
            released: false,
            refused_client_add: false,
            compute_observed: false,
        }
    }
}

impl ForwardHealth {
    pub fn is_idle(&self) -> bool {
        self.active.is_none() && self.liveness.is_none()
    }

    pub fn requires_retirement(&self, released: &[String]) -> bool {
        self.active
            .as_ref()
            .is_some_and(|probe| released.contains(&probe.rid))
    }

    /// Only an admitted compute probe has scheduler work to cancel.
    pub fn cancel(&mut self, id: u64) -> Option<&Probe> {
        if let Some(probe) = self.liveness.as_mut().filter(|probe| probe.id == id) {
            probe.cancelled = true;
            return None;
        }
        let probe = self.active.as_mut().filter(|probe| probe.id == id)?;
        probe.failed = true;
        probe.cancelled = true;
        (probe.admission != 0).then_some(probe)
    }

    pub fn assign_admission(&mut self, id: u64) {
        self.active.as_mut().expect("started probe").admission = id;
    }

    pub fn fail_submission(&mut self) {
        self.active.as_mut().expect("started probe").failed = true;
        self.note_admission_failed();
    }

    pub fn reject_admission(&mut self) {
        let probe = self.active.as_mut().expect("started probe");
        probe.failed = true;
        probe.released = true;
        self.note_admission_failed();
    }

    pub fn new(health: Arc<Health>, rank: usize, role: Role) -> Self {
        health.set_probe_mode(if role == Role::Decode {
            ProbeMode::Liveness
        } else {
            ProbeMode::Compute
        });
        Self {
            health,
            active: None,
            liveness: None,
            intent: None,
            rank,
            role,
        }
    }

    /// Called only by the frontend owner, before the replica's normal relay.
    pub fn command(&mut self) -> Option<Command> {
        if let Some((id, cancelled)) = self
            .active
            .as_ref()
            .map(|probe| (probe.id, probe.cancelled))
            .or_else(|| {
                self.liveness
                    .as_ref()
                    .map(|probe| (probe.id, probe.cancelled))
            })
        {
            if !cancelled
                && self
                    .intent
                    .is_some_and(|intent| self.health.probe_expired(intent))
            {
                return Some(Command::Cancel { id });
            }
            return None;
        }
        let ProbeIntent { id, epoch, .. } = self.health.pending_probe()?;
        if self.role == Role::Decode {
            // D needs no scheduler row. Its idle vote already yields to local work.
            self.claim(id, epoch)
                .then_some(Command::Liveness { id, epoch })
        } else {
            // The relay precedes input validation. Only propose a compute
            // probe until this round's local work is known.
            Some(Command::Start { id, epoch })
        }
    }

    pub fn claim(&mut self, id: u64, epoch: HealthEpoch) -> bool {
        debug_assert!(self.is_idle() && self.intent.is_none());
        self.intent = self.health.claim_probe_if(Some((id, epoch)));
        self.intent.is_some()
    }

    pub fn begin_liveness(&mut self, id: u64, epoch: HealthEpoch) {
        debug_assert!(self.active.is_none() && self.liveness.is_none());
        self.liveness = Some(Liveness {
            id,
            epoch,
            completed: false,
            cancelled: false,
        });
    }

    pub fn pending_liveness(&self) -> bool {
        self.liveness
            .as_ref()
            .is_some_and(|probe| !probe.completed && !probe.cancelled)
    }

    pub fn complete_liveness(&mut self, completed_at: Instant) {
        let probe = self
            .liveness
            .as_mut()
            .expect("idle forward has a local intent");
        probe.completed = true;
        if let Some(intent) = self.intent {
            self.health
                .note_probe_compute_finished_at(intent, completed_at);
        }
    }

    pub fn begin(&mut self, probe: Probe) {
        assert!(
            self.active.is_none(),
            "a replica already owns a health probe"
        );
        let (id, epoch) = (probe.id, probe.epoch);
        self.active = Some(probe);
        tracing::info!(rank = self.rank, role = ?self.role, probe_id = id,
            epoch,
            stage = "created_replica", "forward health probe");
    }

    /// Registration in the ordinary scheduler succeeded on this replica member.
    pub fn note_admitted(&self) {
        if let Some(intent) = self.intent {
            self.health.note_probe_admitted(intent);
        }
        if let Some(probe) = &self.active {
            tracing::info!(rank = self.rank, role = ?self.role, probe_id = probe.id,
                epoch = probe.epoch,
                stage = "admitted", "forward health probe");
        }
    }

    /// Record a local preparation or scheduler rejection without changing ownership.
    pub fn note_admission_failed(&self) {
        if let Some(intent) = self.intent {
            self.health.note_probe_failure(intent);
        }
        if let Some(probe) = &self.active {
            tracing::warn!(rank = self.rank, role = ?self.role, probe_id = probe.id,
                epoch = probe.epoch,
                stage = "admission_failed", "forward health probe");
        }
    }

    /// The private routing key belongs to this admission until every queued
    /// forward and release fence has retired, even after output state is gone.
    /// A failed preparation with no admission owns no key of a business request.
    pub fn reserved_probe(&mut self, rid: &str) -> Option<&mut Probe> {
        self.active
            .as_mut()
            .filter(|probe| probe.admission != 0 && probe.rid == rid)
    }

    /// A claim only owns resources. An unstarted request needs fresh permission
    /// in every scheduling round until the scheduler actually selects it.
    pub fn needs_start_permission(&self) -> bool {
        self.pending_liveness()
            || self
                .active
                .as_ref()
                .is_some_and(|probe| probe.admission != 0 && !probe.cancelled && !probe.started)
    }

    /// Called by the owner after every replica member reached the pre-plan
    /// boundary. This locked deadline read is the round's start linearization.
    pub fn permit_start_round(&self) -> bool {
        let intent = self
            .intent
            .expect("only the frontend owner authorizes probe rounds");
        !self.health.probe_expired(intent)
    }

    pub fn mark_planned(&mut self, rid: &str, admission: u64, origin: RequestOrigin) {
        if let Some(probe) = self.active.as_mut() {
            let was_started = probe.started;
            probe.started |= probe.rid == rid
                && probe.admission == admission
                && origin
                    == (RequestOrigin::Probe {
                        id: probe.id,
                        epoch: probe.epoch,
                    });
            if !was_started && probe.started {
                if let Some(intent) = self.intent {
                    self.health.note_probe_dispatched(intent);
                }
                tracing::info!(rank = self.rank, role = ?self.role, probe_id = probe.id,
                    epoch = probe.epoch,
                    stage = "dispatched", "forward health probe");
            }
        }
    }

    /// Role-specific preparation; all actual compute uses ordinary forward plans.
    pub fn admission(probe: &Probe, limits: &IngressLimits, role: Role) -> Option<Admission> {
        if limits.vocab_size <= 0 {
            return None;
        }
        let prompt_tokens = if role == Role::Prefill {
            limits.probe_prefill_tokens
        } else {
            1
        };
        let prompt_len = i64::try_from(prompt_tokens).ok()?;
        if prompt_len == 0
            || prompt_len > limits.max_req_input_len
            || prompt_len >= limits.max_model_len
        {
            return None;
        }
        let mut limits = limits.clone();
        limits.requires_bootstrap = false;
        let mut request = TokenizedGenerateReqInput::new(
            &probe.rid,
            SamplingParams {
                max_new_tokens: Some(if role == Role::Plain { 2 } else { 1 }),
                min_new_tokens: if role == Role::Plain { 2 } else { 0 },
                ignore_eos: role == Role::Plain,
                ..Default::default()
            },
        );
        // Zero is valid in every nonempty vocabulary. Text-only input also works
        // on multimodal models without invoking their vision or audio towers.
        request.input_ids = Some(vec![0; prompt_tokens]);
        let Some(Admitted::Run(mut admission)) = ingress::admit(request, &limits) else {
            return None;
        };
        if role == Role::Prefill {
            // Query-sharded P ranks each need real new query rows. A prefix hit
            // may otherwise collapse the short probe to one recomputed token.
            // Publication and later cache teardown still use the ordinary path.
            admission.spec.max_cached_prefix_tokens = 0;
        }
        admission.state.origin = RequestOrigin::Probe {
            id: probe.id,
            epoch: probe.epoch,
        };
        Some(*admission)
    }

    pub fn record_row(
        &mut self,
        origin: RequestOrigin,
        valid: bool,
        failed: bool,
        decode: bool,
        completed_at: Instant,
    ) {
        let Some(probe) = &mut self.active else {
            return;
        };
        if origin
            != (RequestOrigin::Probe {
                id: probe.id,
                epoch: probe.epoch,
            })
        {
            return;
        }
        // An overlapped row may land after the ordinary commit removed its
        // finished request. It owes no new success and is not itself a failure.
        probe.failed |= failed;
        if valid {
            if decode {
                probe.decode_completed = true;
            } else {
                probe.prefill_completed = true;
            }
        }
        if valid || failed {
            tracing::info!(rank = self.rank, role = ?self.role, probe_id = probe.id,
                epoch = probe.epoch,
                stage = "commit", valid, failed, decode, "forward health probe");
        }
        if failed {
            if let Some(intent) = self.intent {
                self.health.note_probe_failure(intent);
            }
        }
        let completed = match self.role {
            Role::Plain => probe.prefill_completed && probe.decode_completed,
            Role::Prefill => probe.prefill_completed,
            Role::Decode => unreachable!("D liveness has no request rows"),
        };
        if completed && !probe.failed && !probe.compute_observed {
            probe.compute_observed = true;
            if let Some(intent) = self.intent {
                self.health
                    .note_probe_compute_finished_at(intent, completed_at);
            }
        }
    }

    pub fn released(&mut self, rids: &[String], retirement: Option<u64>) {
        let Some(probe) = &mut self.active else {
            return;
        };
        // The active admission reserves this key through the fence, so no
        // public admission can contribute a same-RID release in this interval.
        if rids.contains(&probe.rid) {
            probe.released = true;
            probe.retirement = retirement;
            tracing::info!(rank = self.rank, role = ?self.role, probe_id = probe.id,
                epoch = probe.epoch,
                stage = "release_requested", retirement, "forward health probe");
        }
    }

    pub fn finish(&mut self, all_retired: bool, any_failed: bool, role: Role) {
        if !all_retired {
            return;
        }
        if let Some(probe) = self.liveness.take() {
            if let Some(intent) = self.intent.take() {
                self.health
                    .retire_probe(intent, probe.completed && !probe.cancelled && !any_failed);
            }
            return;
        }
        let Some(probe) = self.active.take() else {
            return;
        };
        let completed = match role {
            Role::Plain => probe.prefill_completed && probe.decode_completed,
            Role::Prefill => probe.prefill_completed,
            Role::Decode => unreachable!("D liveness has no request rows"),
        };
        let success = completed && !probe.failed && !any_failed;
        tracing::info!(rank = self.rank, role = ?self.role, probe_id = probe.id,
            epoch = probe.epoch,
            stage = "retired_replica", success, "forward health probe");
        if let Some(intent) = self.intent.take() {
            self.health.retire_probe(intent, success);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[tokio::test]
    async fn delayed_probe_row_keeps_the_original_compute_time() {
        let timeout = Duration::from_secs(1);
        let started = Instant::now() - Duration::from_millis(500);
        let health = Arc::new(Health::new(timeout, started));
        health.mark_serving(started);
        let check = tokio::spawn({
            let health = health.clone();
            async move { health.check_forward().await }
        });
        let mut coordinator = ForwardHealth::new(health.clone(), 0, Role::Prefill);
        let command = tokio::time::timeout(Duration::from_millis(200), async {
            loop {
                if let Some(command) = coordinator.command() {
                    break command;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the native check must create its private intent");
        let Command::Start { id, epoch } = command else {
            panic!("expected a probe start");
        };
        assert!(coordinator.claim(id, epoch));
        coordinator.begin(Probe::new(id, epoch));
        let completed_at = Instant::now();
        assert!(completed_at < started + timeout);
        tokio::time::sleep(Duration::from_millis(650)).await;
        let callback_at = Instant::now();
        assert!(callback_at >= started + timeout);
        let deadline = coordinator.intent.unwrap().deadline;
        assert!(callback_at < deadline);
        health.heartbeat(callback_at);
        coordinator.record_row(
            RequestOrigin::Probe { id, epoch },
            true,
            false,
            false,
            completed_at,
        );
        coordinator.finish(true, false, Role::Prefill);
        assert!(
            Instant::now() < deadline,
            "retirement must still be within the original check budget"
        );
        assert!(
            !check.await.unwrap(),
            "row publication at {callback_at:?} must preserve compute time {completed_at:?}"
        );
        assert!(health.snapshot().last_business_success.is_none());
    }
}
