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
    health::{Health, HealthEpoch, ProbeIntent, ProbeMode},
    ingress::{self, Admission, Admitted, IngressLimits},
    output::Role,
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

/// A check has one execution phase. Only compute probes have an admitted
/// row, which remains reserved even after cancellation or a failed forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Pending,
    Dispatched,
    Prefilled,
    Complete,
    Cancelled,
}

pub(crate) struct ComputeProbe {
    pub rid: String,
    pub admission: u64,
    pub refused_client_add: bool,
    pub retirement: Option<u64>,
}

pub(crate) struct Probe {
    pub id: u64,
    pub epoch: HealthEpoch,
    pub phase: Phase,
    // A local submission failure still joins the next replica vote.
    pub failed: bool,
    pub row: Option<ComputeProbe>,
}

impl Probe {
    pub fn new(id: u64, epoch: HealthEpoch) -> Self {
        Self {
            id,
            epoch,
            phase: Phase::Pending,
            failed: false,
            row: None,
        }
    }
    pub fn origin(&self) -> RequestOrigin {
        RequestOrigin::Probe {
            id: self.id,
            epoch: self.epoch,
        }
    }
}

/// Only the owner keeps a deadline. All peers receive the same operation
/// through the existing input relay and retire it through the report relay.
pub(crate) struct ForwardHealth {
    pub shared: Arc<Health>,
    pub active: Option<Probe>,
    pub business: Option<(HealthEpoch, Instant)>,
    intent: Option<ProbeIntent>,
    rank: usize,
    role: Role,
    pub query_shard_size: usize,
}

impl ForwardHealth {
    pub fn new(health: Arc<Health>, rank: usize, role: Role, query_shard_size: usize) -> Self {
        health.set_probe_mode(if role == Role::Decode {
            ProbeMode::Liveness
        } else {
            ProbeMode::Compute
        });
        Self {
            shared: health,
            rank,
            role,
            query_shard_size,
            active: None,
            intent: None,
            business: None,
        }
    }

    pub fn command(&mut self) -> Option<Command> {
        if let Some(p) = &self.active {
            return (p.phase != Phase::Cancelled && !self.permit_start_round())
                .then_some(Command::Cancel { id: p.id });
        }
        let ProbeIntent { id, epoch, .. } = self.shared.pending_probe()?;
        if self.role == Role::Decode {
            self.claim(id, epoch)
                .then_some(Command::Liveness { id, epoch })
        } else {
            Some(Command::Start { id, epoch })
        }
    }

    pub fn claim(&mut self, id: u64, epoch: HealthEpoch) -> bool {
        self.intent = self.shared.claim_probe_if(Some((id, epoch)));
        self.intent.is_some()
    }

    pub fn begin(&mut self, p: Probe) {
        debug_assert!(self.active.is_none());
        self.active = Some(p);
        self.trace("created_replica");
    }

    pub fn trace(&self, stage: &'static str) {
        if let Some(p) = &self.active {
            tracing::info!(rank=self.rank,role=?self.role,probe_id=p.id,epoch=p.epoch,stage,"forward health probe");
        }
    }

    pub fn permit_start_round(&self) -> bool {
        self.intent.is_some_and(|i| !self.shared.probe_expired(i))
    }

    pub fn pending_liveness(&self) -> bool {
        self.role == Role::Decode
            && self
                .active
                .as_ref()
                .is_some_and(|p| p.phase == Phase::Pending)
    }

    pub fn row(&self) -> Option<&ComputeProbe> {
        self.active.as_ref()?.row.as_ref()
    }

    pub fn requires_retirement(&self, rids: &[String]) -> bool {
        self.row().is_some_and(|row| rids.contains(&row.rid))
    }

    pub fn released(&mut self, rids: &[String], retirement: Option<u64>) {
        if let Some(row) = self
            .active
            .as_mut()
            .and_then(|p| p.row.as_mut())
            .filter(|row| rids.contains(&row.rid))
        {
            row.retirement = retirement;
            self.trace("release_requested");
        }
    }

    pub fn fail(&mut self) {
        if let Some(p) = &mut self.active {
            p.failed = true;
        }
        if let Some(i) = self.intent {
            self.shared.note_probe_failure(i);
        }
    }

    pub fn record_step(&mut self, decode: bool, at: Instant) {
        let Some(p) = self.active.as_mut() else {
            return;
        };
        if p.failed {
            return;
        }
        match (p.phase, self.role, decode) {
            (Phase::Cancelled | Phase::Complete, _, _) => return,
            (_, Role::Plain, false) => p.phase = Phase::Prefilled,
            (Phase::Prefilled, Role::Plain, true)
            | (_, Role::Decode, true)
            | (_, Role::Prefill, false) => {
                p.phase = Phase::Complete;
                if let Some(i) = self.intent {
                    self.shared.note_probe_compute_finished_at(i, at);
                }
            }
            _ => return,
        }
        self.trace("commit");
    }

    pub fn finish(&mut self, retired: bool, failed: bool) {
        if !retired {
            return;
        }
        let Some(p) = self.active.take() else { return };
        let success = p.phase == Phase::Complete && !p.failed && !failed;
        tracing::info!(rank=self.rank,role=?self.role,probe_id=p.id,epoch=p.epoch,stage="retired_replica",success,"forward health probe");
        if let Some(i) = self.intent.take() {
            self.shared.retire_probe(i, success);
        }
    }
    /// Role-specific preparation; all actual compute uses ordinary forward plans.
    pub fn admission(&self, rid: &str, limits: &IngressLimits) -> Option<Admission> {
        let role = self.role;
        if limits.vocab_size <= 0 {
            return None;
        }
        let prompt_tokens = if role == Role::Prefill {
            // The first query shard cycle gives one new row to each rank.
            self.query_shard_size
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
            rid,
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
        Some(*admission)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn neither_a_late_step_nor_cancellation_can_rescue_a_failed_probe() {
        let health = Arc::new(Health::new(Duration::from_secs(1), Instant::now()));
        let mut h = ForwardHealth::new(health, 0, Role::Plain, 1);
        h.begin(Probe::new(1, 1));
        h.record_step(false, Instant::now());
        assert_eq!(h.active.as_ref().unwrap().phase, Phase::Prefilled);
        h.fail();
        h.record_step(true, Instant::now());
        assert_ne!(h.active.as_ref().unwrap().phase, Phase::Complete);
        h.finish(true, false);
        let mut p = Probe::new(2, 1);
        p.phase = Phase::Cancelled;
        h.begin(p);
        h.record_step(false, Instant::now());
        h.record_step(true, Instant::now());
        assert_eq!(h.active.as_ref().unwrap().phase, Phase::Cancelled);
    }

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
        let mut coordinator = ForwardHealth::new(health.clone(), 0, Role::Prefill, 1);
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
        coordinator.record_step(false, completed_at);
        coordinator.finish(true, false);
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
