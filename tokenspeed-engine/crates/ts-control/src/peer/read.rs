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

//! A member's reads of its holder's shard (`docs/rfcs/0004-peer-prefix-sharing.md`):
//! one-sided reads into the member's own pages, and the push of the holder's
//! Disk pages into them (`docs/rfcs/0006-disk-tier.md`), run off the control
//! thread, each job reporting once all of it retired.

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};
use ts_wire::peer::{transfer_timeout, MAX_WINDOW_ROWS};

use crate::peer::{
    geometry::Spans,
    push::{PagePusher, PushOutcome, PushTarget},
    v1::Generation,
};

/// What moves a read's bytes.
pub trait PageReader: Send + Sync {
    /// Retain native registrations after an unretired transfer.
    fn quarantine(&self) {}

    /// Whether transport session mappings survive an in-place KV remap.
    fn supports_in_place_session_remap(&self) -> bool {
        false
    }

    /// Copy `spans` from the memory registered under `session`; returns once
    /// every copy retired, or the failure. May be called concurrently for
    /// separate jobs, as the transfer engine's entry points allow.
    fn read(&self, session: &str, spans: &Spans) -> Result<(), String>;
}

/// The transfer engine's one-sided READs.
pub struct EngineReader(pub Arc<ts_mooncake::Engine>);

impl PageReader for EngineReader {
    fn quarantine(&self) {
        self.0.quarantine();
    }

    fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
        self.0
            .read(session, &spans.sources, &spans.destinations, &spans.lengths)
            .map_err(|error| error.to_string())
    }

    fn supports_in_place_session_remap(&self) -> bool {
        self.0.supports_in_place_session_remap()
    }
}

/// One member's evidence for closing a versioned landing.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadRetirement {
    /// All submitted batches retired successfully (includes an empty plan).
    Complete,
    /// Submission was sealed and all previously submitted batches retired.
    Aborted,
    /// Fence the landing until the last-access bound. Abort permits source KV reuse.
    Unknown(String),
}

/// Owned by the lease controller even if its business request goes away.
/// Sealing requests cancellation; only the retirement result can release pages.
pub struct MemberRead {
    sealed: Arc<AtomicBool>,
    cancelling: Arc<AtomicBool>,
    result: mpsc::Receiver<ReadRetirement>,
}

impl MemberRead {
    #[cfg(test)]
    pub(super) fn pending_for_test() -> (Self, mpsc::Sender<ReadRetirement>) {
        let (tx, result) = mpsc::channel();
        (
            Self {
                sealed: Default::default(),
                cancelling: Default::default(),
                result,
            },
            tx,
        )
    }

    /// Stop claiming new batches. A batch claimed just before seal remains in flight.
    pub fn seal(&self) {
        self.sealed.store(true, Ordering::SeqCst);
    }

    /// Whether a Disk push cancellation is retrying in the background past its
    /// short grace period, so the landing should freeze early and fall back.
    pub fn is_cancelling(&self) -> bool {
        self.cancelling.load(Ordering::Acquire)
    }

    /// Take the single retirement result. A disconnected worker cannot certify retirement.
    pub fn try_retirement(&self) -> Result<ReadRetirement, mpsc::TryRecvError> {
        self.result.try_recv()
    }
}

#[derive(Default)]
struct ActiveState {
    count: usize,
    next_id: u64,
    sealed: HashMap<u64, Arc<AtomicBool>>,
    shutting_down: bool,
    require_retirement: bool,
    unknown_until: Option<Instant>,
    unknown_permanent: bool,
}

enum UnknownRetirement {
    None,
    Until(Instant),
    Permanent,
}

struct ActiveTracker {
    state: Mutex<ActiveState>,
    idle: Condvar,
    retirement_bound: Duration,
}

impl ActiveTracker {
    fn new(retirement_bound: Duration) -> Self {
        Self {
            state: Mutex::new(ActiveState::default()),
            idle: Condvar::new(),
            retirement_bound,
        }
    }

    fn require_retirement(&self) {
        self.state.lock().require_retirement = true;
    }

    fn start(self: &Arc<Self>, sealed: Arc<AtomicBool>, reader: Arc<dyn PageReader>) -> ActiveJob {
        let mut state = self.state.lock();
        state.count += 1;
        state.next_id += 1;
        let id = state.next_id;
        if state.shutting_down {
            sealed.store(true, Ordering::SeqCst);
        }
        state.sealed.insert(id, sealed);
        ActiveJob {
            id,
            tracker: Arc::clone(self),
            _reader: reader,
            resolved: false,
        }
    }

    fn is_idle(&self) -> bool {
        self.state.lock().count == 0
    }

    fn begin_shutdown(&self) {
        let mut state = self.state.lock();
        state.shutting_down = true;
        for sealed in state.sealed.values() {
            sealed.store(true, Ordering::SeqCst);
        }
    }

    fn note_unknown(&self) {
        let mut state = self.state.lock();
        if state.require_retirement || self.retirement_bound.is_zero() {
            state.unknown_permanent = true;
        } else {
            let until = Instant::now() + self.retirement_bound;
            state.unknown_until = Some(state.unknown_until.map_or(until, |prev| prev.max(until)));
        }
    }

    fn unknown_retirement(&self) -> UnknownRetirement {
        let state = self.state.lock();
        if state.unknown_permanent {
            UnknownRetirement::Permanent
        } else if let Some(until) = state.unknown_until {
            UnknownRetirement::Until(until)
        } else {
            UnknownRetirement::None
        }
    }

    fn wait_idle(&self, deadline: Instant) -> bool {
        let mut state = self.state.lock();
        while state.count > 0 {
            if self.idle.wait_until(&mut state, deadline).timed_out() {
                return state.count == 0;
            }
        }
        true
    }
}

// Keep the queue entry and destination landing registration visible to memory
// drain and shutdown until both local READs and remote Disk pushes retire.
struct ActiveJob {
    id: u64,
    tracker: Arc<ActiveTracker>,
    _reader: Arc<dyn PageReader>,
    resolved: bool,
}

impl ActiveJob {
    fn finish(mut self) {
        self.resolved = true;
    }
}

impl Drop for ActiveJob {
    fn drop(&mut self) {
        if !self.resolved {
            self.tracker.note_unknown();
        }
        let mut state = self.tracker.state.lock();
        state.sealed.remove(&self.id);
        state.count -= 1;
        if state.count == 0 {
            self.tracker.idle.notify_all();
        }
    }
}

struct MemberJob {
    active: ActiveJob,
    submit_until: Instant,
    push_budget: Duration,
    push_bytes: u64,
    batches: Vec<(String, Spans, Option<ts_metrics::QueuedPeerRead>)>,
    pushes: Vec<PushTarget>,
    push_observation: Option<ts_metrics::QueuedPeerRead>,
    sealed: Arc<AtomicBool>,
    cancelling: Arc<AtomicBool>,
    done: mpsc::Sender<ReadRetirement>,
    #[cfg(test)]
    clock: Option<Arc<Mutex<Instant>>>,
}

fn run_member_reads(
    batches: Vec<(String, Spans, Option<ts_metrics::QueuedPeerRead>)>,
    submit_until: Instant,
    sealed: &AtomicBool,
    reader: &dyn PageReader,
    now: &dyn Fn() -> Instant,
) -> ReadRetirement {
    for (session, spans, observation) in batches {
        if sealed.load(Ordering::SeqCst) || now() >= submit_until {
            return ReadRetirement::Aborted;
        }
        if !spans.is_empty() {
            let start = Instant::now();
            let mut result = Ok(());
            let mut aborted = false;
            for offset in (0..spans.lengths.len()).step_by(MAX_WINDOW_ROWS) {
                if sealed.load(Ordering::SeqCst) || now() >= submit_until {
                    aborted = true;
                    break;
                }
                let end = spans.lengths.len().min(offset + MAX_WINDOW_ROWS);
                let window = if offset == 0 && end == spans.lengths.len() {
                    &spans
                } else {
                    &Spans {
                        sources: spans.sources[offset..end].to_vec(),
                        destinations: spans.destinations[offset..end].to_vec(),
                        lengths: spans.lengths[offset..end].to_vec(),
                        // The observation reads Host bytes from the entire batch.
                        host_bytes: 0,
                    }
                };
                result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reader.read(&session, window)
                })) {
                    Ok(res) => res,
                    Err(_) => Err("peer read panicked".to_owned()),
                };
                if result.is_err() {
                    break;
                }
            }
            if let Some(observation) = observation {
                observation.finish(
                    start,
                    start.elapsed(),
                    spans.host_bytes,
                    0,
                    !aborted && result.is_ok(),
                );
            }
            if aborted {
                return ReadRetirement::Aborted;
            }
            if let Err(error) = result {
                sealed.store(true, Ordering::SeqCst);
                return ReadRetirement::Unknown(error);
            }
        }
    }
    if sealed.load(Ordering::SeqCst) {
        ReadRetirement::Aborted
    } else {
        ReadRetirement::Complete
    }
}

fn finish_push_outcome(
    outcome: PushOutcome,
    start: Instant,
    disk_bytes: u64,
    sealed: &AtomicBool,
    observation: Option<ts_metrics::QueuedPeerRead>,
) -> ReadRetirement {
    let ok = matches!(outcome, PushOutcome::Complete);
    if let Some(observation) = observation {
        observation.finish(start, start.elapsed(), 0, disk_bytes, ok);
    }
    match outcome {
        PushOutcome::Complete => {
            if sealed.load(Ordering::SeqCst) {
                ReadRetirement::Aborted
            } else {
                ReadRetirement::Complete
            }
        }
        PushOutcome::Aborted(reason) => {
            sealed.store(true, Ordering::SeqCst);
            tracing::debug!(%reason, "versioned peer disk push aborted");
            ReadRetirement::Aborted
        }
        PushOutcome::Unknown(error) => {
            sealed.store(true, Ordering::SeqCst);
            ReadRetirement::Unknown(error)
        }
    }
}

fn combine_retirements(
    a: ReadRetirement,
    b: ReadRetirement,
    sealed: &AtomicBool,
) -> ReadRetirement {
    match (a, b) {
        (ReadRetirement::Unknown(error), _) | (_, ReadRetirement::Unknown(error)) => {
            ReadRetirement::Unknown(error)
        }
        (ReadRetirement::Aborted, _) | (_, ReadRetirement::Aborted) => ReadRetirement::Aborted,
        (ReadRetirement::Complete, ReadRetirement::Complete) => {
            if sealed.load(Ordering::SeqCst) {
                ReadRetirement::Aborted
            } else {
                ReadRetirement::Complete
            }
        }
    }
}

struct CombineState {
    read: Option<ReadRetirement>,
    push: Option<ReadRetirement>,
    sealed: Arc<AtomicBool>,
    done: Option<mpsc::Sender<ReadRetirement>>,
    active: Option<ActiveJob>,
}

impl CombineState {
    fn resolve(&mut self) -> Option<ActiveJob> {
        if self.read.is_some() && self.push.is_some() {
            let read = self.read.take().unwrap();
            let push = self.push.take().unwrap();
            let combined = combine_retirements(read, push, &self.sealed);
            let mut active = self.active.take();
            if let Some(active) = active.as_mut() {
                if matches!(combined, ReadRetirement::Unknown(_)) {
                    active.tracker.note_unknown();
                }
                active.resolved = true;
            }
            if let Some(done) = self.done.take() {
                let _ = done.send(combined);
            }
            return active;
        }
        None
    }
}

impl Drop for CombineState {
    fn drop(&mut self) {
        if let Some(active) = self.active.take() {
            // Unresolved combine means a push callback dropped without reporting
            // remote write retirement; retain unknown retirement evidence.
            active.tracker.note_unknown();
            drop(active);
        }
    }
}

impl MemberJob {
    fn run(self, reader: &dyn PageReader, pusher: &dyn PagePusher) {
        let MemberJob {
            active,
            submit_until,
            push_budget,
            push_bytes,
            batches,
            pushes,
            push_observation,
            sealed,
            cancelling,
            done,
            #[cfg(test)]
            clock,
        } = self;
        #[cfg(test)]
        let now = || clock.as_ref().map_or_else(Instant::now, |c| *c.lock());
        #[cfg(not(test))]
        let now = Instant::now;
        if pushes.is_empty() {
            let result = if !batches.is_empty() {
                run_member_reads(batches, submit_until, &sealed, reader, &now)
            } else if sealed.load(Ordering::SeqCst) {
                ReadRetirement::Aborted
            } else {
                ReadRetirement::Complete
            };
            if matches!(result, ReadRetirement::Unknown(_)) {
                active.tracker.note_unknown();
            }
            let _ = done.send(result);
            active.finish();
            return;
        }
        // Start Disk pushes non-blockingly so this read worker can run local
        // one-sided READs immediately and return to the pool without waiting on
        // multi-second NVMe pushes or background Cancel retries. Retain `active`
        // (and its landing registration) inside `CombineState` until both legs
        // retire so shutdown and memory drain wait for remote WRITEs.
        let has_reads = !batches.is_empty();
        let combine = Arc::new(Mutex::new(CombineState {
            read: (!has_reads).then_some(ReadRetirement::Complete),
            push: None,
            sealed: sealed.clone(),
            done: Some(done),
            active: Some(active),
        }));
        let start = Instant::now();
        let combine_push = combine.clone();
        let sealed_push = sealed.clone();
        pusher.start_push_many(
            pushes,
            push_budget,
            submit_until,
            sealed.clone(),
            cancelling,
            Box::new(move |outcome| {
                let ret =
                    finish_push_outcome(outcome, start, push_bytes, &sealed_push, push_observation);
                let finished = {
                    let mut state = combine_push.lock();
                    state.push = Some(ret);
                    state.resolve()
                };
                drop(finished);
            }),
        );
        if has_reads {
            let read_ret = run_member_reads(batches, submit_until, &sealed, reader, &now);
            let finished = {
                let mut state = combine.lock();
                state.read = Some(read_ret);
                state.resolve()
            };
            drop(finished);
        }
    }
}

/// The member's bounded read workers: jobs in, outcomes out.
pub struct Reads {
    reader: Arc<dyn PageReader>,
    pusher: Arc<dyn PagePusher>,
    active: Arc<ActiveTracker>,
    jobs: Option<mpsc::Sender<MemberJob>>,
    workers: Vec<thread::JoinHandle<()>>,
    /// Owners whose address may already be cached by the current native engine.
    session_owners: Mutex<HashMap<String, Generation>>,
    allow_same_incarnation_epoch_advance: bool,
    #[cfg(test)]
    clock: Option<Arc<Mutex<Instant>>>,
}

impl Reads {
    /// Run at most `concurrency` reads at once over `reader`, and their
    /// pushes through `pusher`. Queued reads keep their landing's
    /// destinations held until their outcome arrives, and any `Unknown`
    /// retirement holds teardown for `retirement_bound` (or quarantines when
    /// shutdown cannot wait that long).
    pub fn start(
        reader: Arc<dyn PageReader>,
        pusher: Arc<dyn PagePusher>,
        concurrency: NonZeroUsize,
        retirement_bound: Duration,
    ) -> std::io::Result<Self> {
        let (jobs, incoming) = mpsc::channel::<MemberJob>();
        let incoming = Arc::new(Mutex::new(incoming));
        // Own each worker as soon as it starts, so a later spawn failure
        // closes the queue and joins the workers that already started.
        let mut reads = Self {
            reader: reader.clone(),
            pusher: pusher.clone(),
            active: Arc::new(ActiveTracker::new(retirement_bound)),
            jobs: Some(jobs),
            workers: Vec::with_capacity(concurrency.get()),
            session_owners: Mutex::new(HashMap::new()),
            allow_same_incarnation_epoch_advance: reader.supports_in_place_session_remap(),
            #[cfg(test)]
            clock: None,
        };
        for index in 0..concurrency.get() {
            let (reader, pusher, incoming) = (reader.clone(), pusher.clone(), incoming.clone());
            let worker = thread::Builder::new()
                .name(format!("ts-peer-read-{index}"))
                .spawn(move || loop {
                    // Release the queue lock before the blocking transfer.
                    let Ok(job) = incoming.lock().recv() else {
                        return;
                    };
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        job.run(reader.as_ref(), pusher.as_ref());
                    }))
                    .is_err()
                    {
                        tracing::error!("peer read worker caught panic");
                    }
                })?;
            reads.workers.push(worker);
        }
        Ok(reads)
    }

    pub(super) fn require_retirement(&self) {
        self.active.require_retirement();
    }

    pub(super) fn idle(&self) -> bool {
        self.active.is_idle()
    }

    pub(super) fn claim_sessions(&self, holder: &Generation, batches: &[(String, Spans)]) -> bool {
        let mut owners = self.session_owners.lock();
        for (session, _) in batches {
            if let Some(owner) = owners.get(session) {
                let same_incarnation =
                    owner.name == holder.name && owner.incarnation == holder.incarnation;
                let allowed = owner == holder
                    || (self.allow_same_incarnation_epoch_advance
                        && same_incarnation
                        && holder.epoch >= owner.epoch);
                if !allowed {
                    tracing::debug!(%session, ?owner, ?holder, "peer transport address reused");
                    return false;
                }
            }
        }
        for (session, _) in batches {
            let owner = owners
                .entry(session.clone())
                .or_insert_with(|| holder.clone());
            if self.allow_same_incarnation_epoch_advance
                && owner.name == holder.name
                && owner.incarnation == holder.incarnation
                && holder.epoch >= owner.epoch
            {
                *owner = holder.clone();
            }
        }
        true
    }

    /// The old native engine and all its reads have retired.
    pub(super) fn reset_sessions(&mut self) {
        debug_assert!(self.idle());
        self.session_owners.get_mut().clear();
    }

    /// Queue this member's entire negotiated plan after its destination fence.
    /// Every queue entry owns exactly one completion sender regardless of the
    /// number of holder sessions. None means nothing was queued.
    pub fn submit_member(&self, batches: Vec<(String, Spans)>) -> Option<MemberRead> {
        self.submit_member_observed(
            batches,
            Vec::new(),
            Duration::ZERO,
            Instant::now() + super::v1::MAX_SUBMIT_WINDOW,
            None,
        )
    }

    pub(super) fn submit_member_observed(
        &self,
        batches: Vec<(String, Spans)>,
        pushes: Vec<PushTarget>,
        push_budget: Duration,
        submit_until: Instant,
        metrics: Option<(&Arc<ts_metrics::PeerMetrics>, &str, usize)>,
    ) -> Option<MemberRead> {
        let (done, result) = mpsc::channel();
        let sealed = Arc::new(AtomicBool::new(false));
        let cancelling = Arc::new(AtomicBool::new(false));
        let mut total_bytes = 0u64;
        let batches = batches
            .into_iter()
            .map(|(session, spans)| {
                let bytes = spans.total_bytes().ok()?;
                total_bytes = total_bytes.checked_add(bytes)?;
                let observation =
                    metrics.map(|(m, holder, rank)| m.queue_read(holder.into(), rank, bytes));
                Some((session, spans, observation))
            })
            .collect::<Option<Vec<_>>>()?;
        let push_bytes = pushes.iter().try_fold(0u64, |total, target| {
            total.checked_add(target.bytes().ok()?)
        })?;
        let _ = total_bytes.checked_add(push_bytes)?;
        let push_budget = if push_budget.is_zero() {
            Duration::ZERO
        } else {
            transfer_timeout(push_bytes, push_budget)
        };
        let push_observation = if pushes.is_empty() {
            None
        } else {
            metrics.map(|(m, holder, rank)| m.queue_read(holder.into(), rank, push_bytes))
        };
        self.jobs
            .as_ref()?
            .send(MemberJob {
                active: self.active.start(sealed.clone(), self.reader.clone()),
                submit_until,
                push_budget,
                push_bytes,
                batches,
                pushes,
                push_observation,
                sealed: sealed.clone(),
                cancelling: cancelling.clone(),
                done,
                #[cfg(test)]
                clock: self.clock.clone(),
            })
            .ok()?;
        Some(MemberRead {
            sealed,
            cancelling,
            result,
        })
    }
}

impl Reads {
    pub(super) fn shutdown(&mut self, deadline: Instant) -> bool {
        self.jobs.take();
        // Seal active and queued work immediately so workers stop claiming new
        // windows and outgoing Disk pushes start cancelling before joining.
        self.active.begin_shutdown();
        self.pusher.wake_outgoing();
        let mut clean = true;
        for worker in self.workers.drain(..) {
            clean &= super::join_before(worker, deadline);
        }
        clean &= self.active.wait_idle(deadline);
        if clean {
            match self.active.unknown_retirement() {
                UnknownRetirement::None => {}
                UnknownRetirement::Permanent => {
                    clean = false;
                }
                UnknownRetirement::Until(until) => {
                    if until > deadline {
                        clean = false;
                    } else {
                        let remaining = until.saturating_duration_since(Instant::now());
                        if !remaining.is_zero() {
                            thread::sleep(remaining);
                        }
                    }
                }
            }
        }
        if !clean {
            self.reader.quarantine();
        }
        clean
    }
}

impl Drop for Reads {
    fn drop(&mut self) {
        // `ts-host` seals and drains active peer reads prior to dropping `Reads`;
        // this bounded shutdown is a safety backstop (2 s vs. 1 s cancel-freeze
        // grace) that quarantines the native reader if work is still unretired.
        self.shutdown(Instant::now() + super::SHUTDOWN_BUDGET);
    }
}

/// Memory that test replicas share: an address is an offset into it, and
/// a read copies within it. Nothing outside tests uses it.
#[derive(Clone, Default)]
pub struct Arena(Arc<std::sync::Mutex<Vec<u8>>>);

impl Arena {
    /// An arena of `bytes` zero bytes.
    pub fn new(bytes: usize) -> Self {
        Self(Arc::new(std::sync::Mutex::new(vec![0; bytes])))
    }

    /// Write `bytes` at `address`.
    pub fn write(&self, address: u64, bytes: &[u8]) {
        let mut memory = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let start = address as usize;
        memory[start..start + bytes.len()].copy_from_slice(bytes);
    }

    /// The `len` bytes at `address`.
    pub fn read_bytes(&self, address: u64, len: usize) -> Vec<u8> {
        let memory = self.0.lock().unwrap_or_else(|e| e.into_inner());
        memory[address as usize..address as usize + len].to_vec()
    }
}

impl PageReader for Arena {
    fn read(&self, _session: &str, spans: &Spans) -> Result<(), String> {
        let mut memory = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for ((&source, &destination), &length) in spans
            .sources
            .iter()
            .zip(&spans.destinations)
            .zip(&spans.lengths)
        {
            let (source, destination, length) =
                (source as usize, destination as usize, length as usize);
            if source + length > memory.len() || destination + length > memory.len() {
                return Err("a span outside the arena".into());
            }
            memory.copy_within(source..source + length, destination);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::peer::push::PushItem;
    use parking_lot::Condvar;

    use super::*;

    struct Failing;

    /// A member without pushes: a push fails.
    struct NoPushes;

    impl PagePusher for NoPushes {
        fn push(
            &self,
            _: (u64, u64, u64),
            _: &str,
            _: &str,
            _: Duration,
            _: Vec<PushItem>,
        ) -> Result<(), String> {
            Err("no pushes".into())
        }
    }

    impl PageReader for Failing {
        fn read(&self, _: &str, _: &Spans) -> Result<(), String> {
            Err("down".into())
        }
    }

    struct PausedReader {
        arena: Arena,
        started: mpsc::Sender<String>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl PageReader for PausedReader {
        fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
            self.started.send(session.to_owned()).unwrap();
            if session == "paused" {
                let (released, changed) = &*self.gate;
                let mut released = released.lock();
                while !*released {
                    changed.wait(&mut released);
                }
            }
            self.arena.read(session, spans)
        }
    }

    // Declared after Reads, so failed assertions unblock the transfers before
    // the worker pool joins them during unwinding.
    struct ReleaseReads(Arc<(Mutex<bool>, Condvar)>);

    impl Drop for ReleaseReads {
        fn drop(&mut self) {
            *self.0 .0.lock() = true;
            self.0 .1.notify_all();
        }
    }

    fn spans(destination: u64) -> Spans {
        Spans {
            sources: vec![0],
            destinations: vec![destination],
            lengths: vec![8],
            host_bytes: 0,
        }
    }

    const TEST_BOUND: Duration = Duration::from_secs(300);

    #[test]
    fn member_seal_waits_for_the_claimed_read_and_skips_later_sessions() {
        let arena = Arena::new(64);
        let (started, incoming) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let reader = Arc::new(PausedReader {
            arena,
            started,
            gate: gate.clone(),
        });
        let reads =
            Reads::start(reader, Arc::new(NoPushes), NonZeroUsize::MIN, TEST_BOUND).unwrap();
        let release = ReleaseReads(gate);
        let spans = spans(16);
        let job = reads
            .submit_member(vec![
                ("paused".into(), spans.clone()),
                ("skipped".into(), spans),
            ])
            .unwrap();
        assert_eq!(
            incoming.recv_timeout(Duration::from_secs(5)).unwrap(),
            "paused"
        );
        job.seal();
        assert_eq!(job.try_retirement(), Err(mpsc::TryRecvError::Empty));
        drop(release);
        assert_eq!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Aborted
        );
        assert!(incoming.try_recv().is_err());
    }

    #[test]
    fn expired_queue_entry_skips_native_submission() {
        let reads = Reads::start(
            Arc::new(Failing),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let job = reads
            .submit_member_observed(
                vec![("unreachable".into(), spans(16))],
                Vec::new(),
                Duration::ZERO,
                Instant::now(),
                None,
            )
            .unwrap();
        assert_eq!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Aborted
        );
    }

    #[test]
    fn member_empty_read_votes_and_native_failure_has_unknown_retirement() {
        let reads = Reads::start(
            Arc::new(Failing),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let empty = reads.submit_member(Vec::new()).unwrap();
        assert_eq!(
            empty.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
        let job = reads
            .submit_member(vec![("failed".into(), spans(16))])
            .unwrap();
        assert!(matches!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Unknown(_)
        ));
    }

    #[test]
    fn a_slow_holder_does_not_block_a_read_from_another_holder() {
        let arena = Arena::new(64);
        arena.write(0, &[7; 8]);
        let (started, incoming) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let reader = Arc::new(PausedReader {
            arena: arena.clone(),
            started,
            gate: gate.clone(),
        });
        let reads = Reads::start(
            reader,
            Arc::new(NoPushes),
            NonZeroUsize::new(2).unwrap(),
            TEST_BOUND,
        )
        .unwrap();
        let release = ReleaseReads(gate);
        let slow = reads
            .submit_member(vec![("paused".into(), spans(16))])
            .unwrap();
        assert_eq!(
            incoming.recv_timeout(Duration::from_secs(5)).unwrap(),
            "paused"
        );
        let fast = reads
            .submit_member(vec![("ready".into(), spans(32))])
            .unwrap();
        assert_eq!(
            fast.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(arena.read_bytes(32, 8), vec![7; 8]);
        assert_eq!(arena.read_bytes(16, 8), vec![0; 8]);
        drop(release);
        assert_eq!(
            slow.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(arena.read_bytes(16, 8), vec![7; 8]);
    }

    #[test]
    fn read_concurrency_is_bounded_and_drop_drains_queued_jobs() {
        let arena = Arena::new(64);
        arena.write(0, &[7; 8]);
        let (started, incoming) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let reader = Arc::new(PausedReader {
            arena: arena.clone(),
            started,
            gate: gate.clone(),
        });
        let reads = Reads::start(
            reader,
            Arc::new(NoPushes),
            NonZeroUsize::new(2).unwrap(),
            TEST_BOUND,
        )
        .unwrap();
        let release = ReleaseReads(gate);
        let jobs: Vec<_> = (1..=4)
            .map(|index| {
                reads
                    .submit_member(vec![("paused".into(), spans(index * 8))])
                    .unwrap()
            })
            .collect();
        for _ in 0..2 {
            incoming.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(matches!(
            incoming.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(release);
        for job in jobs {
            assert_eq!(
                job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
                ReadRetirement::Complete
            );
        }
        drop(reads);
        assert_eq!(arena.read_bytes(8, 32), vec![7; 32]);
    }

    #[test]
    fn member_job_overlaps_reads_and_pushes_and_propagates_retirements() {
        use std::sync::Barrier;

        struct BarrierReader {
            barrier: Option<Arc<Barrier>>,
            fail: bool,
        }
        impl PageReader for BarrierReader {
            fn read(&self, _: &str, _: &Spans) -> Result<(), String> {
                if let Some(b) = &self.barrier {
                    b.wait();
                }
                if self.fail {
                    Err("read fault".into())
                } else {
                    Ok(())
                }
            }
        }

        struct MockPusher {
            barrier: Option<Arc<Barrier>>,
            outcome: PushOutcome,
        }
        impl PagePusher for MockPusher {
            fn push(
                &self,
                _: (u64, u64, u64),
                _: &str,
                _: &str,
                _: Duration,
                _: Vec<PushItem>,
            ) -> Result<(), String> {
                unreachable!()
            }
            fn start_push_many(
                &self,
                _: Vec<PushTarget>,
                _: Duration,
                _: Instant,
                _: Arc<AtomicBool>,
                _: Arc<AtomicBool>,
                finish: Box<dyn FnOnce(PushOutcome) + Send>,
            ) {
                let outcome = self.outcome.clone();
                if let Some(b) = self.barrier.clone() {
                    thread::spawn(move || {
                        b.wait();
                        finish(outcome);
                    });
                } else {
                    finish(outcome);
                }
            }
        }

        let sample_push = || {
            vec![PushTarget {
                endpoint: "holder:7200".into(),
                session: "reader".into(),
                holder_incarnation: 1,
                holder_epoch: 1,
                offer_id: 1,
                items: vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: Vec::new(),
                }],
            }]
        };
        let sample_batch = || vec![("h".into(), spans(16))];

        // 1. Both READ and Disk push run concurrently on a single worker via scope.
        let barrier = Arc::new(Barrier::new(2));
        let reads = Reads::start(
            Arc::new(BarrierReader {
                barrier: Some(barrier.clone()),
                fail: false,
            }),
            Arc::new(MockPusher {
                barrier: Some(barrier),
                outcome: PushOutcome::Complete,
            }),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let job = reads
            .submit_member_observed(
                sample_batch(),
                sample_push(),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(5),
                None,
            )
            .unwrap();
        assert_eq!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );

        // 2. Clean push abort yields Aborted even if READ succeeded.
        let reads = Reads::start(
            Arc::new(BarrierReader {
                barrier: None,
                fail: false,
            }),
            Arc::new(MockPusher {
                barrier: None,
                outcome: PushOutcome::Aborted("queue full".into()),
            }),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let job = reads
            .submit_member_observed(
                sample_batch(),
                sample_push(),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(5),
                None,
            )
            .unwrap();
        assert_eq!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Aborted
        );

        // 3. Unknown push retirement dominates clean READ; Unknown READ dominates
        //    concurrent clean push (when the READ has already been submitted).
        for (read_fail, push_outcome) in [
            (false, PushOutcome::Unknown("write fault".into())),
            (true, PushOutcome::Aborted("sealed".into())),
            (true, PushOutcome::Complete),
        ] {
            let sync = Some(Arc::new(Barrier::new(2)));
            let reads = Reads::start(
                Arc::new(BarrierReader {
                    barrier: sync.clone(),
                    fail: read_fail,
                }),
                Arc::new(MockPusher {
                    barrier: sync,
                    outcome: push_outcome,
                }),
                NonZeroUsize::MIN,
                TEST_BOUND,
            )
            .unwrap();
            let job = reads
                .submit_member_observed(
                    sample_batch(),
                    sample_push(),
                    Duration::from_secs(1),
                    Instant::now() + Duration::from_secs(5),
                    None,
                )
                .unwrap();
            assert!(matches!(
                job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
                ReadRetirement::Unknown(_)
            ));
        }

        // 4. Pure-Disk landing (empty READ batches) succeeds and propagates outcomes.
        let reads = Reads::start(
            Arc::new(Failing),
            Arc::new(MockPusher {
                barrier: None,
                outcome: PushOutcome::Complete,
            }),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let job = reads
            .submit_member_observed(
                Vec::new(),
                sample_push(),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(5),
                None,
            )
            .unwrap();
        assert_eq!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
    }

    #[test]
    fn disk_push_wait_does_not_block_rdma_read_workers() {
        type PushFinish = Box<dyn FnOnce(PushOutcome) + Send>;
        struct DeferredPusher {
            finish: Mutex<Option<PushFinish>>,
            started: mpsc::Sender<()>,
        }
        impl PagePusher for DeferredPusher {
            fn push(
                &self,
                _: (u64, u64, u64),
                _: &str,
                _: &str,
                _: Duration,
                _: Vec<PushItem>,
            ) -> Result<(), String> {
                unreachable!()
            }
            fn start_push_many(
                &self,
                _: Vec<PushTarget>,
                _: Duration,
                _: Instant,
                _: Arc<AtomicBool>,
                _: Arc<AtomicBool>,
                finish: Box<dyn FnOnce(PushOutcome) + Send>,
            ) {
                *self.finish.lock() = Some(finish);
                let _ = self.started.send(());
            }
        }
        let arena = Arena::new(64);
        arena.write(0, &[5; 8]);
        let (tx, rx) = mpsc::channel();
        let pusher = Arc::new(DeferredPusher {
            finish: Mutex::new(None),
            started: tx,
        });
        // Single read worker: if Disk push occupied it, the second RDMA READ would deadlock.
        let reads = Reads::start(
            Arc::new(arena.clone()),
            pusher.clone(),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let disk_job = reads
            .submit_member_observed(
                Vec::new(),
                vec![PushTarget {
                    endpoint: "holder:7200".into(),
                    session: "reader".into(),
                    holder_incarnation: 1,
                    holder_epoch: 1,
                    offer_id: 1,
                    items: vec![PushItem {
                        slot_gen: 1,
                        group: 0,
                        block: 1,
                        spans: Vec::new(),
                    }],
                }],
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(10),
                None,
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(disk_job.try_retirement(), Err(mpsc::TryRecvError::Empty));

        let fast_read = reads.submit_member(vec![("h".into(), spans(24))]).unwrap();
        assert_eq!(
            fast_read
                .result
                .recv_timeout(Duration::from_secs(5))
                .unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(arena.read_bytes(24, 8), vec![5; 8]);

        // Now complete the deferred Disk push.
        let cb = pusher.finish.lock().take().unwrap();
        cb(PushOutcome::Complete);
        assert_eq!(
            disk_job
                .result
                .recv_timeout(Duration::from_secs(5))
                .unwrap(),
            ReadRetirement::Complete
        );
    }

    #[test]
    fn shutdown_drains_or_quarantines_in_flight_outgoing_disk_push() {
        type PushFinish = Box<dyn FnOnce(PushOutcome) + Send>;
        struct TrackingReader {
            quarantined: AtomicBool,
        }
        impl PageReader for TrackingReader {
            fn quarantine(&self) {
                self.quarantined.store(true, Ordering::SeqCst);
            }
            fn read(&self, _: &str, _: &Spans) -> Result<(), String> {
                Ok(())
            }
        }
        struct DeferredPusher {
            finish: Mutex<Option<PushFinish>>,
            started: mpsc::Sender<()>,
            sealed: Mutex<Option<Arc<AtomicBool>>>,
            woken: AtomicBool,
            on_wake: Mutex<Option<PushOutcome>>,
        }
        impl PagePusher for DeferredPusher {
            fn push(
                &self,
                _: (u64, u64, u64),
                _: &str,
                _: &str,
                _: Duration,
                _: Vec<PushItem>,
            ) -> Result<(), String> {
                unreachable!()
            }
            fn start_push_many(
                &self,
                _: Vec<PushTarget>,
                _: Duration,
                _: Instant,
                sealed: Arc<AtomicBool>,
                _: Arc<AtomicBool>,
                finish: Box<dyn FnOnce(PushOutcome) + Send>,
            ) {
                *self.sealed.lock() = Some(sealed);
                *self.finish.lock() = Some(finish);
                let _ = self.started.send(());
            }
            fn wake_outgoing(&self) {
                self.woken.store(true, Ordering::SeqCst);
                if let Some(outcome) = self.on_wake.lock().take() {
                    if let Some(cb) = self.finish.lock().take() {
                        thread::spawn(move || cb(outcome));
                    }
                }
            }
        }
        let sample_push = || {
            vec![PushTarget {
                endpoint: "holder:7200".into(),
                session: "reader".into(),
                holder_incarnation: 1,
                holder_epoch: 1,
                offer_id: 1,
                items: vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: Vec::new(),
                }],
            }]
        };

        // 1. Outgoing Disk push still in flight past shutdown deadline:
        //    shutdown seals & wakes the pusher, returns false, quarantines
        //    the landing reader, and keeps the reader alive until the callback.
        let reader = Arc::new(TrackingReader {
            quarantined: AtomicBool::new(false),
        });
        let (tx, rx) = mpsc::channel();
        let pusher = Arc::new(DeferredPusher {
            finish: Mutex::new(None),
            started: tx,
            sealed: Mutex::new(None),
            woken: AtomicBool::new(false),
            on_wake: Mutex::new(None),
        });
        let mut reads = Reads::start(
            reader.clone(),
            pusher.clone(),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let _job = reads
            .submit_member_observed(
                Vec::new(),
                sample_push(),
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(10),
                None,
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!reads.idle());

        let clean = reads.shutdown(Instant::now() + Duration::from_millis(40));
        assert!(!clean);
        assert!(pusher.woken.load(Ordering::SeqCst));
        assert!(pusher
            .sealed
            .lock()
            .as_ref()
            .unwrap()
            .load(Ordering::SeqCst));
        assert!(reader.quarantined.load(Ordering::SeqCst));
        // The outgoing callback still holds the landing registration owner.
        let refs_before_cb = Arc::strong_count(&reader);
        let cb = pusher.finish.lock().take().unwrap();
        cb(PushOutcome::Aborted("cancelled".into()));
        assert!(reads.idle());
        assert_eq!(Arc::strong_count(&reader), refs_before_cb - 1);

        // 2. Outgoing Disk push cancels cleanly before shutdown deadline:
        //    shutdown waits for retirement and does NOT quarantine.
        let reader = Arc::new(TrackingReader {
            quarantined: AtomicBool::new(false),
        });
        let (tx, rx) = mpsc::channel();
        let pusher = Arc::new(DeferredPusher {
            finish: Mutex::new(None),
            started: tx,
            sealed: Mutex::new(None),
            woken: AtomicBool::new(false),
            on_wake: Mutex::new(Some(PushOutcome::Aborted("cancelled".into()))),
        });
        let mut reads = Reads::start(
            reader.clone(),
            pusher.clone(),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let _job = reads
            .submit_member_observed(
                Vec::new(),
                sample_push(),
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(10),
                None,
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(reads.shutdown(Instant::now() + Duration::from_secs(2)));
        assert!(reads.idle());
        assert!(!reader.quarantined.load(Ordering::SeqCst));

        // 3. Outgoing Disk push retires as Unknown during shutdown:
        //    shutdown quarantines because remote WRITE retirement is unproven.
        let reader = Arc::new(TrackingReader {
            quarantined: AtomicBool::new(false),
        });
        let (tx, rx) = mpsc::channel();
        let pusher = Arc::new(DeferredPusher {
            finish: Mutex::new(None),
            started: tx,
            sealed: Mutex::new(None),
            woken: AtomicBool::new(false),
            on_wake: Mutex::new(Some(PushOutcome::Unknown("holder unreachable".into()))),
        });
        let mut reads = Reads::start(
            reader.clone(),
            pusher.clone(),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let _job = reads
            .submit_member_observed(
                Vec::new(),
                sample_push(),
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(10),
                None,
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!reads.shutdown(Instant::now() + Duration::from_secs(2)));
        assert!(reads.idle());
        assert!(reader.quarantined.load(Ordering::SeqCst));
    }

    #[test]
    fn unknown_before_shutdown_waits_for_bound_or_quarantines_if_past_deadline() {
        struct FailingTrackedReader {
            quarantined: AtomicBool,
        }
        impl PageReader for FailingTrackedReader {
            fn quarantine(&self) {
                self.quarantined.store(true, Ordering::SeqCst);
            }
            fn read(&self, _: &str, _: &Spans) -> Result<(), String> {
                Err("transport fault".into())
            }
        }

        // 1. Unknown completes BEFORE shutdown() with bound > deadline:
        //    shutdown must NOT treat the transfer as retired; it quarantines immediately.
        let reader = Arc::new(FailingTrackedReader {
            quarantined: AtomicBool::new(false),
        });
        let mut reads = Reads::start(
            reader.clone(),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            Duration::from_secs(300),
        )
        .unwrap();
        let job = reads
            .submit_member(vec![("holder".into(), spans(16))])
            .unwrap();
        assert!(matches!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Unknown(_)
        ));
        // The result is sent before the worker drops its active-job guard.
        assert!(reads
            .active
            .wait_idle(Instant::now() + Duration::from_secs(5)));
        assert!(reads.idle());
        let start = Instant::now();
        assert!(!reads.shutdown(Instant::now() + Duration::from_millis(50)));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(reader.quarantined.load(Ordering::SeqCst));

        // 2. Unknown completes BEFORE shutdown() with bound <= deadline:
        //    shutdown waits until the retirement bound elapses and does NOT quarantine.
        let reader = Arc::new(FailingTrackedReader {
            quarantined: AtomicBool::new(false),
        });
        let bound = Duration::from_millis(40);
        let mut reads =
            Reads::start(reader.clone(), Arc::new(NoPushes), NonZeroUsize::MIN, bound).unwrap();
        let job = reads
            .submit_member(vec![("holder".into(), spans(16))])
            .unwrap();
        assert!(matches!(
            job.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Unknown(_)
        ));
        assert!(reads
            .active
            .wait_idle(Instant::now() + Duration::from_secs(5)));
        let UnknownRetirement::Until(until) = reads.active.unknown_retirement() else {
            panic!("the failed read must retain its retirement bound");
        };
        assert!(reads.shutdown(Instant::now() + Duration::from_secs(2)));
        // Scheduling may consume part of the bound before shutdown begins.
        assert!(Instant::now() >= until);
        assert!(!reader.quarantined.load(Ordering::SeqCst));
    }

    #[test]
    fn unknown_during_worker_join_seals_queued_work_and_quarantines() {
        struct GatedFailingReader {
            started: mpsc::Sender<String>,
            release: Mutex<mpsc::Receiver<()>>,
            quarantined: AtomicBool,
        }
        impl PageReader for GatedFailingReader {
            fn quarantine(&self) {
                self.quarantined.store(true, Ordering::SeqCst);
            }
            fn read(&self, session: &str, _: &Spans) -> Result<(), String> {
                let _ = self.started.send(session.to_owned());
                if session == "blocked" {
                    let _ = self.release.lock().recv_timeout(Duration::from_secs(5));
                    return Err("rdma timeout during join".into());
                }
                Ok(())
            }
        }

        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let reader = Arc::new(GatedFailingReader {
            started: started_tx,
            release: Mutex::new(release_rx),
            quarantined: AtomicBool::new(false),
        });
        let mut reads = Reads::start(
            reader.clone(),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            Duration::from_secs(300),
        )
        .unwrap();
        // Job 1 blocks in worker; Job 2 waits in queue and must be sealed before join.
        let first = reads
            .submit_member(vec![
                ("blocked".into(), spans(16)),
                ("second_batch".into(), spans(32)),
            ])
            .unwrap();
        let queued = reads
            .submit_member(vec![("queued_job".into(), spans(48))])
            .unwrap();
        assert_eq!(
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "blocked"
        );
        // Release the blocked read shortly after shutdown begins joining workers.
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            let _ = release_tx.send(());
        });
        let clean = reads.shutdown(Instant::now() + Duration::from_secs(2));
        releaser.join().unwrap();
        assert!(!clean);
        assert!(reader.quarantined.load(Ordering::SeqCst));
        assert!(matches!(
            first.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Unknown(_)
        ));
        assert_eq!(
            queued.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Aborted
        );
        // Neither the second batch nor the queued job should have started.
        assert!(started_rx.try_recv().is_err());
    }

    #[test]
    fn queued_read_outlasting_push_timeout_completes_within_negotiated_window() {
        struct GatedReader {
            started: mpsc::Sender<String>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl PageReader for GatedReader {
            fn read(&self, session: &str, _: &Spans) -> Result<(), String> {
                let _ = self.started.send(session.to_owned());
                if session == "blocker" {
                    let _ = self.release.lock().recv_timeout(Duration::from_secs(5));
                }
                Ok(())
            }
        }

        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let reader = Arc::new(GatedReader {
            started: started_tx,
            release: Mutex::new(release_rx),
        });
        let mut reads = Reads::start(
            reader,
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            Duration::from_secs(1),
        )
        .unwrap();
        let base = Instant::now();
        let clock = Arc::new(Mutex::new(base));
        reads.clock = Some(clock.clone());
        let negotiated_until = base + Duration::from_secs(30);
        let expired_until = base + Duration::from_secs(10);
        // Tiny push_budget must NOT truncate the negotiated submit_until window
        // (even past the old transfer_timeout floor of 2s + ceil(bytes / 256MiB)
        // and the default 10s push_timeout_s).
        let tiny_push_budget = Duration::from_millis(20);
        let first = reads
            .submit_member_observed(
                vec![("blocker".into(), spans(16))],
                Vec::new(),
                tiny_push_budget,
                negotiated_until,
                None,
            )
            .unwrap();
        let queued = reads
            .submit_member_observed(
                vec![("queued_after_push_budget".into(), spans(32))],
                Vec::new(),
                tiny_push_budget,
                negotiated_until,
                None,
            )
            .unwrap();
        let expired = reads
            .submit_member_observed(
                vec![("expired_past_negotiated".into(), spans(32))],
                Vec::new(),
                tiny_push_budget,
                expired_until,
                None,
            )
            .unwrap();
        assert_eq!(
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "blocker"
        );
        // Advance the test clock by 15s while queued: well past both
        // tiny_push_budget and the 3s transfer_timeout floor, still inside
        // negotiated_until (30s), and past expired_until (10s).
        *clock.lock() = base + Duration::from_secs(15);
        release_tx.send(()).unwrap();
        assert_eq!(
            first.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(
            queued.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(
            expired.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Aborted
        );
        assert_eq!(
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "queued_after_push_budget"
        );
        assert!(started_rx.try_recv().is_err());
        assert!(reads.shutdown(Instant::now() + Duration::from_secs(2)));
    }

    #[test]
    fn panicking_page_reader_marks_unknown_quarantines_on_shutdown_and_keeps_worker_alive() {
        struct PanickingOnceReader {
            quarantined: AtomicBool,
            ok_reads: std::sync::atomic::AtomicUsize,
        }
        impl PageReader for PanickingOnceReader {
            fn quarantine(&self) {
                self.quarantined.store(true, Ordering::SeqCst);
            }
            fn read(&self, session: &str, _: &Spans) -> Result<(), String> {
                if session == "panic" {
                    panic!("simulated FFI read panic");
                }
                self.ok_reads.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let reader = Arc::new(PanickingOnceReader {
            quarantined: AtomicBool::new(false),
            ok_reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut reads = Reads::start(
            reader.clone(),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            Duration::from_secs(300),
        )
        .unwrap();
        let bad = reads
            .submit_member(vec![("panic".into(), spans(16))])
            .unwrap();
        assert!(matches!(
            bad.result.recv_timeout(Duration::from_secs(5)).unwrap(),
            ReadRetirement::Unknown(ref msg) if msg.contains("panicked")
        ));
        // The single read worker must still be alive to serve subsequent reads.
        let followup = reads.submit_member(vec![("ok".into(), spans(16))]).unwrap();
        assert_eq!(
            followup
                .result
                .recv_timeout(Duration::from_secs(5))
                .unwrap(),
            ReadRetirement::Complete
        );
        assert_eq!(reader.ok_reads.load(Ordering::SeqCst), 1);
        // Unknown retirement from the panicked read must quarantine on shutdown.
        let clean = reads.shutdown(Instant::now() + Duration::from_secs(1));
        assert!(!clean);
        assert!(reader.quarantined.load(Ordering::SeqCst));
    }

    #[test]
    fn mid_batch_abort_records_failed_read_observation() {
        struct SealAfterFirstWindowReader {
            calls: std::sync::atomic::AtomicUsize,
            seal_ready: Mutex<mpsc::Receiver<Arc<AtomicBool>>>,
        }
        impl PageReader for SealAfterFirstWindowReader {
            fn read(&self, _session: &str, _spans: &Spans) -> Result<(), String> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    let flag = self
                        .seal_ready
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                    flag.store(true, Ordering::SeqCst);
                }
                Ok(())
            }
        }

        let prom_dir = tempfile::tempdir().unwrap();
        let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
            prometheus_dir: Some(prom_dir.path().to_path_buf()),
            relay_endpoint: None,
        })
        .unwrap();
        let metrics = Arc::new(ts_metrics::PeerMetrics::new(
            &exporter,
            &ts_metrics::EngineLabels {
                model_name: "test".into(),
                app_key: String::new(),
                dp_rank: 0,
            },
        ));
        let (seal_tx, seal_rx) = mpsc::channel();
        let reader = Arc::new(SealAfterFirstWindowReader {
            calls: std::sync::atomic::AtomicUsize::new(0),
            seal_ready: Mutex::new(seal_rx),
        });
        let mut reads = Reads::start(
            reader.clone(),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            Duration::from_secs(1),
        )
        .unwrap();
        // Construct > MAX_WINDOW_ROWS spans so run_member_reads executes two windows.
        let rows = MAX_WINDOW_ROWS + 4;
        let big = Spans {
            sources: (0..rows).map(|i| (i as u64) * 64).collect(),
            destinations: (0..rows).map(|i| (i as u64) * 64).collect(),
            lengths: vec![64; rows],
            host_bytes: (rows * 64) as u64,
        };
        let member = reads
            .submit_member_observed(
                vec![("multi-window".into(), big)],
                Vec::new(),
                Duration::from_secs(10),
                Instant::now() + Duration::from_secs(30),
                Some((&metrics, "holder-0", 0)),
            )
            .unwrap();
        seal_tx.send(member.sealed.clone()).unwrap();
        let outcome = member.result.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(outcome, ReadRetirement::Aborted);
        assert_eq!(reader.calls.load(Ordering::SeqCst), 1);
        assert!(reads.shutdown(Instant::now() + Duration::from_secs(2)));
        let rust_root = prom_dir.path().join("rust");
        let mut saw_failed_read_metric = false;
        for subdir in std::fs::read_dir(&rust_root).unwrap() {
            for entry in std::fs::read_dir(subdir.unwrap().path()).unwrap() {
                let path = entry.unwrap().path();
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("histogram_"))
                {
                    let bytes = std::fs::read(&path).unwrap();
                    let text = String::from_utf8_lossy(&bytes);
                    if text.contains("\"read\"") && text.contains("\"error\"") {
                        saw_failed_read_metric = true;
                    }
                }
            }
        }
        assert!(
            saw_failed_read_metric,
            "expected failed physical read histogram sample after mid-batch abort"
        );
    }

    #[test]
    fn claim_sessions_is_atomic_across_multi_batch_plans() {
        let reads = Reads::start(
            Arc::new(Arena::new(64)),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let gen1 = Generation {
            name: "h1".into(),
            incarnation: 1,
            epoch: 1,
        };
        let gen2 = Generation {
            name: "h1".into(),
            incarnation: 1,
            epoch: 2,
        };
        let gen3 = Generation {
            name: "h2".into(),
            incarnation: 2,
            epoch: 1,
        };
        let s = spans(16);
        assert!(reads.claim_sessions(&gen1, &[("sess-a".into(), s.clone())]));
        // Same generation may re-claim its own session.
        assert!(reads.claim_sessions(&gen1, &[("sess-a".into(), s.clone())]));
        // Conflict on the second batch must not leave the first batch claimed.
        assert!(!reads.claim_sessions(
            &gen2,
            &[("sess-b".into(), s.clone()), ("sess-a".into(), s.clone())],
        ));
        // Because the conflicting claim rolled back atomically, gen3 can claim "sess-b".
        assert!(reads.claim_sessions(&gen3, &[("sess-b".into(), s)]));
    }

    #[test]
    fn in_place_session_claims_advance_epochs_but_fence_identity_changes_atomically() {
        struct InPlaceArena(Arena);

        impl PageReader for InPlaceArena {
            fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
                self.0.read(session, spans)
            }

            fn supports_in_place_session_remap(&self) -> bool {
                true
            }
        }

        let reads = Reads::start(
            Arc::new(InPlaceArena(Arena::new(64))),
            Arc::new(NoPushes),
            NonZeroUsize::MIN,
            TEST_BOUND,
        )
        .unwrap();
        let generation = |name: &str, incarnation: u64, epoch: u64| Generation {
            name: name.into(),
            incarnation,
            epoch,
        };
        let spans = spans(16);
        assert!(reads.claim_sessions(
            &generation("holder", 7, 1),
            &[("session".into(), spans.clone())],
        ));
        assert!(reads.claim_sessions(
            &generation("holder", 7, 2),
            &[("session".into(), spans.clone())],
        ));
        assert!(reads.claim_sessions(
            &generation("holder", 7, 3),
            &[("session".into(), spans.clone())],
        ));
        assert!(!reads.claim_sessions(
            &generation("holder", 7, 2),
            &[("session".into(), spans.clone())],
        ));

        assert!(!reads.claim_sessions(
            &generation("other", 7, 4),
            &[
                ("new-session".into(), spans.clone()),
                ("session".into(), spans.clone()),
            ],
        ));
        assert!(reads.claim_sessions(
            &generation("holder", 7, 4),
            &[("new-session".into(), spans.clone())],
        ));
        assert!(!reads.claim_sessions(&generation("holder", 8, 4), &[("session".into(), spans)],));
    }
}
