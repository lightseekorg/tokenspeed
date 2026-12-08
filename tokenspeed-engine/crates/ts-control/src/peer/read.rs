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
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use crate::peer::{
    geometry::Spans,
    push::{PagePusher, PushOutcome, PushTarget},
    v1::Generation,
};

/// What moves a read's bytes.
pub trait PageReader: Send + Sync {
    /// Copy `spans` from the memory registered under `session`; returns once
    /// every copy retired, or the failure. May be called concurrently for
    /// separate jobs, as the transfer engine's entry points allow.
    fn read(&self, session: &str, spans: &Spans) -> Result<(), String>;
}

/// The transfer engine's one-sided READs.
pub struct EngineReader(pub Arc<ts_mooncake::Engine>);

impl PageReader for EngineReader {
    fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
        self.0
            .read(session, &spans.sources, &spans.destinations, &spans.lengths)
            .map_err(|error| error.to_string())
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

// Keep the queue entry visible to the memory drain even if the protocol
// retired its lease using the last-access bound while the native call runs.
struct ActiveJob(Arc<AtomicUsize>);

impl ActiveJob {
    fn start(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(count.clone())
    }
}

impl Drop for ActiveJob {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct MemberJob {
    active: ActiveJob,
    submit_until: Instant,
    push_budget: Duration,
    batches: Vec<(String, Spans, Option<ts_metrics::QueuedPeerRead>)>,
    pushes: Vec<PushTarget>,
    push_observation: Option<ts_metrics::QueuedPeerRead>,
    sealed: Arc<AtomicBool>,
    cancelling: Arc<AtomicBool>,
    done: mpsc::Sender<ReadRetirement>,
}

fn run_member_reads(
    batches: Vec<(String, Spans, Option<ts_metrics::QueuedPeerRead>)>,
    submit_until: Instant,
    sealed: &AtomicBool,
    reader: &dyn PageReader,
) -> ReadRetirement {
    for (session, spans, observation) in batches {
        if sealed.load(Ordering::SeqCst) || Instant::now() >= submit_until {
            return ReadRetirement::Aborted;
        }
        if !spans.is_empty() {
            let start = Instant::now();
            let result = reader.read(&session, &spans);
            if let Some(observation) = observation {
                observation.finish(start, start.elapsed(), spans.host_bytes, 0, result.is_ok());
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
}

impl CombineState {
    fn resolve(&mut self) {
        if self.read.is_some() && self.push.is_some() {
            let read = self.read.take().unwrap();
            let push = self.push.take().unwrap();
            if let Some(done) = self.done.take() {
                let _ = done.send(combine_retirements(read, push, &self.sealed));
            }
        }
    }
}

impl MemberJob {
    fn run(self, reader: &dyn PageReader, pusher: &dyn PagePusher) {
        let MemberJob {
            active: _active,
            submit_until,
            push_budget,
            batches,
            pushes,
            push_observation,
            sealed,
            cancelling,
            done,
        } = self;
        if pushes.is_empty() {
            let result = if !batches.is_empty() {
                run_member_reads(batches, submit_until, &sealed, reader)
            } else if sealed.load(Ordering::SeqCst) {
                ReadRetirement::Aborted
            } else {
                ReadRetirement::Complete
            };
            let _ = done.send(result);
            return;
        }
        // Start Disk pushes non-blockingly so this read worker can run local
        // one-sided READs immediately and return to the pool without waiting on
        // multi-second NVMe pushes or background Cancel retries.
        let has_reads = !batches.is_empty();
        let combine = Arc::new(Mutex::new(CombineState {
            read: (!has_reads).then_some(ReadRetirement::Complete),
            push: None,
            sealed: sealed.clone(),
            done: Some(done),
        }));
        let disk_bytes: u64 = pushes.iter().map(PushTarget::bytes).sum();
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
                    finish_push_outcome(outcome, start, disk_bytes, &sealed_push, push_observation);
                let mut state = combine_push.lock();
                state.push = Some(ret);
                state.resolve();
            }),
        );
        if has_reads {
            let read_ret = run_member_reads(batches, submit_until, &sealed, reader);
            let mut state = combine.lock();
            state.read = Some(read_ret);
            state.resolve();
        }
    }
}

/// The member's bounded read workers: jobs in, outcomes out.
pub struct Reads {
    active: Arc<AtomicUsize>,
    jobs: Option<mpsc::Sender<MemberJob>>,
    workers: Vec<thread::JoinHandle<()>>,
    /// Owners whose address may already be cached by the current native engine.
    session_owners: Mutex<HashMap<String, Generation>>,
}

impl Reads {
    /// Run at most `concurrency` reads at once over `reader`, and their
    /// pushes through `pusher`. Queued reads keep their landing's
    /// destinations held until their outcome arrives.
    pub fn start(
        reader: Arc<dyn PageReader>,
        pusher: Arc<dyn PagePusher>,
        concurrency: NonZeroUsize,
    ) -> std::io::Result<Self> {
        let (jobs, incoming) = mpsc::channel::<MemberJob>();
        let incoming = Arc::new(Mutex::new(incoming));
        // Own each worker as soon as it starts, so a later spawn failure
        // closes the queue and joins the workers that already started.
        let mut reads = Self {
            active: Arc::default(),
            jobs: Some(jobs),
            workers: Vec::with_capacity(concurrency.get()),
            session_owners: Mutex::new(HashMap::new()),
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
                    job.run(reader.as_ref(), pusher.as_ref());
                })?;
            reads.workers.push(worker);
        }
        Ok(reads)
    }

    pub(super) fn idle(&self) -> bool {
        self.active.load(Ordering::Acquire) == 0
    }

    pub(super) fn claim_sessions(&self, holder: &Generation, batches: &[(String, Spans)]) -> bool {
        let mut owners = self.session_owners.lock();
        for (session, _) in batches {
            if let Some(owner) = owners.get(session) {
                if owner != holder {
                    tracing::debug!(%session, ?owner, ?holder, "peer transport address reused");
                    return false;
                }
            } else {
                owners.insert(session.clone(), holder.clone());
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
            Instant::now() + super::v1::SUBMIT_WINDOW,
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
        let batches = batches
            .into_iter()
            .map(|(session, spans)| {
                let observation = metrics.map(|(m, holder, rank)| {
                    m.queue_read(holder.into(), rank, spans.total_bytes())
                });
                (session, spans, observation)
            })
            .collect();
        let push_bytes: u64 = pushes.iter().map(PushTarget::bytes).sum();
        let push_observation = if pushes.is_empty() {
            None
        } else {
            metrics.map(|(m, holder, rank)| m.queue_read(holder.into(), rank, push_bytes))
        };
        self.jobs
            .as_ref()?
            .send(MemberJob {
                active: ActiveJob::start(&self.active),
                submit_until,
                push_budget,
                batches,
                pushes,
                push_observation,
                sealed: sealed.clone(),
                cancelling: cancelling.clone(),
                done,
            })
            .ok()?;
        Some(MemberRead {
            sealed,
            cancelling,
            result,
        })
    }
}

impl Drop for Reads {
    fn drop(&mut self) {
        // Drain queued reads and retire every transfer before releasing the
        // reader and the registered memory it owns.
        self.jobs.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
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
            _: (u64, u64),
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
        let reads = Reads::start(reader, Arc::new(NoPushes), NonZeroUsize::MIN).unwrap();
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
        let reads = Reads::start(Arc::new(Failing), Arc::new(NoPushes), NonZeroUsize::MIN).unwrap();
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
        let reads = Reads::start(Arc::new(Failing), Arc::new(NoPushes), NonZeroUsize::MIN).unwrap();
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
        let reads =
            Reads::start(reader, Arc::new(NoPushes), NonZeroUsize::new(2).unwrap()).unwrap();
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
        let reads =
            Reads::start(reader, Arc::new(NoPushes), NonZeroUsize::new(2).unwrap()).unwrap();
        let release = ReleaseReads(gate);
        for index in 1..=4 {
            reads
                .submit_member(vec![("paused".into(), spans(index * 8))])
                .unwrap();
        }
        for _ in 0..2 {
            incoming.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(matches!(
            incoming.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(release);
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
                _: (u64, u64),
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
                offer_id: 1,
                items: vec![PushItem {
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
                _: (u64, u64),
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
        let reads =
            Reads::start(Arc::new(arena.clone()), pusher.clone(), NonZeroUsize::MIN).unwrap();
        let disk_job = reads
            .submit_member_observed(
                Vec::new(),
                vec![PushTarget {
                    endpoint: "holder:7200".into(),
                    session: "reader".into(),
                    holder_incarnation: 1,
                    offer_id: 1,
                    items: vec![PushItem {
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
}
