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

//! Peer control and its scheduler handoff.
use super::*;

/// The protocol owner and its control-loop handoff.
pub struct Peer {
    reads: Arc<Mutex<super::read::Reads>>,
    control: Arc<Mutex<super::coordinated::Control>>,
    window: Option<super::progress::Progress>,
    scheduler: Arc<Mutex<Scheduler>>,
    // Only an independent Host reader may publish outside a replica round.
    async_host: bool,
    gate_backlog: Option<PeerRound>,
    epoch: u64,
    device_pin_gate: Arc<servicer::DevicePinGate>,
    port: Option<u16>,
    published: PublishedLayout,
    registration: Option<Box<dyn Registration>>,
    unregister_started: bool,
    fence: PeerFence,
    origin: Instant,
    member: usize,
    metrics: Option<Arc<ts_metrics::PeerMetrics>>,
    physical_metrics: Option<Arc<ts_metrics::PeerMetrics>>,
    pusher: Arc<dyn super::push::PagePusher>,
    push_disk_read_bytes: u64,
    next_push_sample_us: i64,
    next_sample_us: i64,
    previous_totals: [u64; 2],
}

impl Peer {
    /// Start the configured protocol owner.
    pub fn start(
        settings: PeerSettings,
        member: usize,
        layout: Arc<registered::Replica>,
        listener: Option<PeerListener>,
        scheduler: Arc<Mutex<Scheduler>>,
        transfers: PeerTransfers,
        retirement_bound_ms: u32,
    ) -> Result<Self, PeerError> {
        if member >= layout.members.len() {
            return Err(PeerError::Topology);
        }
        if listener.is_some() != (member == 0) {
            return Err(PeerError::Listener);
        }
        let origin = Instant::now();
        let generation = v1::Generation {
            name: normalize_peer_holder(&settings.name).to_owned(),
            incarnation: settings.incarnation,
            epoch: 1,
        };
        let port = listener.as_ref().map(PeerListener::port);
        let published = Arc::new(Mutex::new(Some((generation.clone(), layout.clone()))));
        let channel = listener
            .map(|l| start_endpoint(l, published.clone()))
            .transpose()?;
        let device_pin_gate = Arc::default();
        let (mut control, fence) = coordinated::Control::new(
            origin,
            layout,
            member,
            generation,
            channel,
            Arc::clone(&device_pin_gate),
            transfers.pusher.clone(),
            retirement_bound_ms,
            settings.timeouts.quarantine_us.max(0),
            Duration::from_micros(settings.timeouts.push_us.max(0) as u64),
        );
        let async_host = control.reader() && control.layout.members.len() == 1;
        if async_host {
            let mut sched = scheduler.lock();
            if !sched.enable_async_host_peer() {
                return Err(PeerError::Configuration(
                    "a registered reader requires peer exports",
                ));
            }
            control.async_host = true;
        }
        let reads = read::Reads::start(
            transfers.reader,
            transfers.pusher.clone(),
            READ_CONCURRENCY,
            Duration::from_millis(retirement_bound_ms.into()),
        )?;
        Ok(Self {
            reads: Arc::new(Mutex::new(reads)),
            control: Arc::new(Mutex::new(control)),
            window: None,
            scheduler,
            async_host,
            gate_backlog: None,
            epoch: 0,
            device_pin_gate,
            port,
            published,
            registration: None,
            unregister_started: false,
            fence,
            origin,
            member,
            metrics: None,
            physical_metrics: None,
            pusher: transfers.pusher,
            push_disk_read_bytes: 0,
            next_push_sample_us: 0,
            next_sample_us: 0,
            previous_totals: [0; 2],
        })
    }

    pub(crate) fn lends_scheduler(&self) -> bool {
        self.window.is_some()
    }

    /// Report this member's votes to the replica.
    pub fn report(&mut self) -> Vec<u8> {
        self.control.lock().report()
    }

    /// Start progress on a mesh reserved for this replica's peer protocol.
    pub fn start_versioned_progress(
        &mut self,
        mesh: Option<(Mesh, Group)>,
    ) -> Result<(), PeerError> {
        let control = self.control.clone();
        let reads = Some(self.reads.clone());
        self.window = Some(super::progress::Progress::start(
            mesh,
            control,
            self.scheduler.clone(),
            reads,
            self.origin,
        )?);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn set_test_results(
        &mut self,
        results: mpsc::Receiver<Result<PeerRound, PeerError>>,
    ) {
        self.window = Some(super::progress::Progress::from_results(results));
    }

    pub(crate) fn cache_window(
        &self,
        phase: super::progress::CacheWait,
        forward: u64,
    ) -> Option<super::progress::Window<'_>> {
        self.window
            .as_ref()
            .map(|w| w.open(self.epoch, phase, forward))
    }

    /// Apply source votes under the same scheduler lock that protects cache writes.
    pub fn agree_with_scheduler(
        &mut self,
        reports: &[Vec<u8>],
        scheduler: &mut Scheduler,
    ) -> Result<PeerRound, PeerError> {
        self.epoch = self
            .epoch
            .checked_add(1)
            .expect("peer round counter exhausted");
        let reports = coordinated::Control::unpack(reports)?;
        let mut round = self.gate_backlog.take().unwrap_or_default();
        round.now_us = round
            .now_us
            .max(reports.first().ok_or(PeerError::Report)?.now_us);
        if let Some(w) = &self.window {
            w.drain(&mut round)?;
        }
        self.control
            .lock()
            .advance(reports, scheduler, Some(&self.reads.lock()), &mut round)?;
        Ok(round)
    }
    /// Called with the scheduler guard reacquired after the control window.
    /// Only publish a complete batch of already agreed successful reader
    /// completions. Do not split a batch, run expiry or vote again.
    pub(crate) fn gate_landings(&mut self, now_us: i64) -> Result<Option<PeerRound>, PeerError> {
        let Some(w) = &self.window else {
            return Ok(None);
        };
        // Never pass feedback deferred by a previous window.
        if !self.async_host || self.gate_backlog.is_some() {
            return Ok(None);
        }
        let mut batch = PeerRound {
            now_us,
            ..PeerRound::default()
        };
        w.drain(&mut batch)?;
        if !batch.has_feedback() {
            return Ok(None);
        }
        if batch.only_landings() {
            // The single-member reader and its worker share this time origin.
            // A success can have sat in the channel throughout the collective.
            batch.now_us = batch
                .now_us
                .max(i64::try_from(self.origin.elapsed().as_micros()).unwrap_or(i64::MAX));
            return Ok(Some(batch));
        }
        self.gate_backlog = Some(batch);
        Ok(None)
    }

    /// Hand off outgoing lookup attempts once.
    pub fn dispatch(
        &mut self,
        fetches: Vec<PeerFetchView>,
        lookups: Vec<PeerLookupView>,
        now_us: i64,
    ) {
        self.control.lock().dispatch(fetches, lookups, now_us);
    }
    /// The port of this replica member.
    pub fn port(&self) -> Option<u16> {
        self.port
    }
    /// Gate new Device pins immediately, including when the protocol runs in the background.
    pub fn block_device_pins(&self, blocked: bool) {
        self.device_pin_gate.block(blocked);
    }
    /// The data-plane fence endpoint.
    pub fn fence(&self) -> PeerFence {
        self.fence.clone()
    }
    /// Attempts which still own progress or await consumption.
    pub fn num_landings(&self) -> usize {
        self.control.lock().len()
    }
    /// Supply native registration ownership for coordinated KV memory transitions.
    pub fn enable_memory_transitions(&mut self, registration: Box<dyn Registration>) {
        self.control.lock().require_retirement = true;
        self.reads.lock().require_retirement();
        self.registration = Some(registration);
    }

    pub(crate) fn follows_memory(&self) -> bool {
        self.registration.is_some()
    }

    pub(crate) fn pause_for_memory(&mut self) {
        let mut control = self.control.lock();
        self.published.lock().take();
        control.pause_admission();
    }

    pub(crate) fn cancel_memory_drain(&mut self) {
        // Before deregistration the old mapped arena and published weight
        // version are still valid. A failed or partial deregistration must
        // leave discovery closed until a new layout is unanimously installed.
        if !self.unregister_started {
            self.publish_registration();
        }
    }

    pub(crate) fn memory_drained(&self, scheduler: &Scheduler) -> bool {
        let control = self.control.lock();
        let stats = scheduler.peer_stats();
        control.len() == 0
            && stats.leases == 0
            && stats.frozen_targets == 0
            && self.reads.lock().idle()
    }

    pub(crate) fn release_registration(&mut self) -> Result<(), String> {
        self.unregister_started = true;
        self.registration.as_mut().expect("memory peer").release()
    }

    pub(crate) fn prepare_registration(
        &mut self,
        geometry: RegistrationGeometry,
    ) -> Result<Arc<registered::Replica>, String> {
        self.registration
            .as_mut()
            .expect("memory peer")
            .prepare(geometry)
    }

    pub(crate) fn preconnect(&mut self, mesh: &mut Mesh, domain: &Group) -> Result<(), String> {
        self.registration
            .as_mut()
            .expect("memory peer")
            .preconnect(mesh, domain)
    }

    pub(crate) fn install_registration(&mut self, layout: Arc<registered::Replica>) {
        self.reads.lock().reset_sessions();
        self.control.lock().install_layout(layout);
        self.unregister_started = false;
    }

    pub(crate) fn publish_registration(&mut self) {
        let mut control = self.control.lock();
        *self.published.lock() = Some(control.resume_admission());
    }

    /// Update logical and per-rank observations.
    pub fn set_metrics(
        &mut self,
        logical: Option<Arc<ts_metrics::PeerMetrics>>,
        physical: Option<Arc<ts_metrics::PeerMetrics>>,
    ) {
        self.metrics = logical.clone();
        self.physical_metrics = physical.clone();
        let mut control = self.control.lock();
        control.logical_meter = logical;
        control.meter = physical;
    }
    /// Seal a cancelled request while its lease drains independently.
    pub fn cancel_request(&mut self, rid: &str) {
        self.control.lock().cancel_request(rid);
    }
    /// Stop admitting remote cache from the previous weight generation.
    pub fn invalidate(&mut self) {
        self.control.lock().invalidate();
    }
    /// The native counters survive gaps between scrapes; gauges are sampled once per second.
    pub fn sample_scheduler(&mut self, scheduler: &Scheduler, now_us: i64) {
        if let Some(metrics) = &self.physical_metrics {
            if now_us >= self.next_push_sample_us {
                self.next_push_sample_us = now_us.saturating_add(1_000_000);
                let stats = self.pusher.push_stats();
                metrics.increment(
                    "push_disk_read_bytes",
                    stats
                        .physical_disk_read_bytes
                        .saturating_sub(self.push_disk_read_bytes),
                );
                self.push_disk_read_bytes = stats.physical_disk_read_bytes;
            }
        }
        let Some(metrics) = self.metrics.as_ref().filter(|_| self.member == 0) else {
            return;
        };
        if now_us < self.next_sample_us {
            return;
        }
        self.next_sample_us = now_us.saturating_add(1_000_000);
        let stats = scheduler.peer_stats();
        for (name, n) in [
            ("leases", stats.leases),
            ("pinned_blocks", stats.pinned_blocks),
            ("looking_requests", stats.looking_requests),
            ("landing_requests", stats.landing_requests),
            ("frozen_blocks", stats.frozen_blocks),
        ] {
            metrics.snapshot(name, n);
        }
        let totals = [stats.landed_tokens, stats.failed_landings];
        for (i, name) in ["landed_tokens", "failed_landings"].iter().enumerate() {
            metrics.increment(name, totals[i].saturating_sub(self.previous_totals[i]));
        }
        self.previous_totals = totals;
    }
}

pub(super) fn fallback(lease: ts_scheduler::PeerLeaseView) -> PeerEventView {
    PeerEventView {
        kind: PeerEventKind::LookupAnswered,
        lease,
        ..empty_event()
    }
}
