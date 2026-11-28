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
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use crate::peer::{
    geometry::Spans,
    push::{PagePusher, PushItem, PushOutcome, PushTarget},
};

/// Completion and native retirement are separate facts. An error after submission
/// need not mean that the NIC stopped writing the destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOutcome {
    /// All copies completed and retired.
    Complete,
    /// No successful prefix, but no native access can remain.
    FailedRetired,
    /// Native access may still be in flight; destinations must stay owned.
    Unretired,
}

impl ReadOutcome {
    /// Whether every requested byte was copied successfully.
    pub fn succeeded(self) -> bool {
        self == Self::Complete
    }
    /// Whether native accesses are known to have stopped.
    pub fn retired(self) -> bool {
        self != Self::Unretired
    }
}

/// What moves a read's bytes.
pub trait PageReader: Send + Sync {
    /// Copy `spans` from memory registered under `session`. Success proves all
    /// copies retired; an error alone carries no retirement guarantee. May be called concurrently for
    /// separate jobs, as the transfer engine's entry points allow.
    fn read(&self, session: &str, spans: &Spans) -> Result<(), String>;

    /// A backend may report a retired failure only with an actual retirement
    /// guarantee. The native bridge currently proves retirement on success only.
    fn read_outcome(&self, session: &str, spans: &Spans) -> ReadOutcome {
        match self.read(session, spans) {
            Ok(()) => ReadOutcome::Complete,
            Err(error) => {
                tracing::warn!(%error, "native read retirement is unproven");
                ReadOutcome::Unretired
            }
        }
    }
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

/// One read to run: the landing it serves, the holder's session and the
/// spans, and the push of the holder's Disk pages, if any.
pub struct ReadJob {
    /// The landing request.
    pub request_id: String,
    /// Real source sessions and their spans. Storage objects can live at more
    /// than one provider; the member reports once for the whole landing.
    pub sources: Vec<(String, Spans)>,
    /// Optional Disk pages pushed by the same holder.
    pub push: Option<PushJob>,
}

/// A push the holder rank runs for a read (`push`).
pub struct PushJob {
    /// The holder rank's push endpoint.
    pub endpoint: String,
    /// This member's transfer session, which the holder writes into.
    pub session: String,
    /// How long the holder may take.
    pub budget: Duration,
    /// The blocks.
    pub items: Vec<PushItem>,
}

impl PushJob {
    /// The bytes it lands.
    pub fn bytes(&self) -> u64 {
        self.items
            .iter()
            .flat_map(|item| &item.spans)
            .map(|span| span.length)
            .sum()
    }
}

/// One member's evidence for closing a versioned landing.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadRetirement {
    /// All submitted batches retired successfully (includes an empty plan).
    Complete,
    /// Submission was sealed and all previously submitted batches retired.
    Aborted,
    /// A transport failure did not establish retirement. Keep both endpoints pinned.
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

struct MemberJob {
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

enum Work {
    Legacy(Box<ReadJob>, Option<ts_metrics::QueuedPeerRead>),
    Member(MemberJob),
}

/// The member's bounded read workers: jobs in, outcomes out.
pub struct Reads {
    jobs: Option<mpsc::Sender<Work>>,
    outcomes: mpsc::Receiver<(String, ReadOutcome)>,
    workers: Vec<thread::JoinHandle<()>>,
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
        let (jobs, incoming) = mpsc::channel::<Work>();
        let (done, outcomes) = mpsc::channel();
        let incoming = Arc::new(Mutex::new(incoming));
        // Own each worker as soon as it starts, so a later spawn failure
        // closes the queue and joins the workers that already started.
        let mut reads = Self {
            jobs: Some(jobs),
            outcomes,
            workers: Vec::with_capacity(concurrency.get()),
        };
        for index in 0..concurrency.get() {
            let (reader, pusher, incoming, done) = (
                reader.clone(),
                pusher.clone(),
                incoming.clone(),
                done.clone(),
            );
            let worker = thread::Builder::new()
                .name(format!("ts-peer-read-{index}"))
                .spawn(move || {
                    loop {
                        // Release the queue lock before the blocking transfer.
                        let job = incoming.lock().recv();
                        let (job, observation) = match job {
                            Ok(Work::Member(member)) => {
                                member.run(reader.as_ref(), pusher.as_ref());
                                continue;
                            }
                            Ok(Work::Legacy(job, observation)) => (job, observation),
                            Err(_) => return,
                        };
                        let started = std::time::Instant::now();
                        let host_bytes =
                            job.sources.iter().map(|(_, spans)| spans.host_bytes).sum();
                        let disk_bytes = job.push.as_ref().map_or(0, PushJob::bytes);
                        let read = || {
                            for (session, spans) in &job.sources {
                                if spans.is_empty() {
                                    continue;
                                }
                                let outcome = reader.read_outcome(session, spans);
                                if !outcome.succeeded() {
                                    return outcome;
                                }
                            }
                            ReadOutcome::Complete
                        };
                        // Start both transfers before waiting, and join both before
                        // reporting. A failure without retirement keeps destinations held.
                        let outcome = if let Some(push) = job.push {
                            thread::scope(|scope| {
                                let pushed = scope.spawn(|| {
                                    pusher.push(
                                        &push.endpoint,
                                        &push.session,
                                        push.budget,
                                        push.items,
                                    )
                                });
                                let outcome = read();
                                match pushed.join() {
                                    Ok(Ok(())) => outcome,
                                    _ => ReadOutcome::Unretired,
                                }
                            })
                        } else {
                            read()
                        };
                        if let Some(observation) = observation {
                            observation.finish(
                                started,
                                started.elapsed(),
                                host_bytes,
                                disk_bytes,
                                outcome.succeeded(),
                            );
                        }
                        tracing::debug!(
                            request = job.request_id,
                            ?outcome,
                            elapsed_us = started.elapsed().as_micros() as u64,
                            "peer read ended"
                        );
                        if done.send((job.request_id, outcome)).is_err() {
                            return;
                        }
                    }
                })?;
            reads.workers.push(worker);
        }
        Ok(reads)
    }

    /// Queue a read.
    pub fn submit(&self, job: ReadJob) {
        self.submit_observed(job, None);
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
            .send(Work::Member(MemberJob {
                submit_until,
                push_budget,
                batches,
                pushes,
                push_observation,
                sealed: sealed.clone(),
                cancelling: cancelling.clone(),
                done,
            }))
            .ok()?;
        Some(MemberRead {
            sealed,
            cancelling,
            result,
        })
    }

    pub(super) fn submit_observed(
        &self,
        job: ReadJob,
        observation: Option<ts_metrics::QueuedPeerRead>,
    ) {
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(Work::Legacy(Box::new(job), observation));
        }
    }

    /// The reads that ended since the last poll, by landing request.
    pub fn poll(&self) -> Vec<(String, ReadOutcome)> {
        self.outcomes.try_iter().collect()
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
    fn read_outcome(&self, session: &str, spans: &Spans) -> ReadOutcome {
        // Synchronous CPU copies leave no native work on either result.
        if self.read(session, spans).is_ok() {
            ReadOutcome::Complete
        } else {
            ReadOutcome::FailedRetired
        }
    }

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

    use parking_lot::Condvar;

    use super::*;

    struct Failing;

    /// A member without pushes: a push fails.
    struct NoPushes;

    impl PagePusher for NoPushes {
        fn push(&self, _: &str, _: &str, _: Duration, _: Vec<PushItem>) -> Result<(), String> {
            Err("no pushes".into())
        }
    }

    /// Records the pushes it is asked for and lands them.
    struct Pushes(std::sync::Mutex<Vec<(String, usize)>>);

    impl PagePusher for Pushes {
        fn push(
            &self,
            endpoint: &str,
            _: &str,
            _: Duration,
            items: Vec<PushItem>,
        ) -> Result<(), String> {
            self.0
                .lock()
                .unwrap()
                .push((endpoint.to_owned(), items.len()));
            Ok(())
        }
    }

    impl PageReader for Failing {
        fn read(&self, _: &str, _: &Spans) -> Result<(), String> {
            Err("down".into())
        }
    }

    fn wait_for(reads: &Reads) -> Vec<(String, ReadOutcome)> {
        let start = Instant::now();
        loop {
            let polled = reads.poll();
            if !polled.is_empty() || start.elapsed() > Duration::from_secs(5) {
                return polled;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_read_copies_its_spans_and_reports_once_done() {
        let arena = Arena::new(64);
        arena.write(4, &[7; 8]);
        let reads = Reads::start(
            Arc::new(arena.clone()),
            Arc::new(NoPushes),
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        reads.submit(ReadJob {
            request_id: "r".into(),
            sources: vec![(
                "s".into(),
                Spans {
                    sources: vec![4],
                    destinations: vec![32],
                    lengths: vec![8],
                    host_bytes: 0,
                },
            )],
            push: None,
        });
        assert_eq!(
            wait_for(&reads),
            vec![("r".to_owned(), ReadOutcome::Complete)]
        );
        assert_eq!(arena.read_bytes(32, 8), vec![7; 8]);
        assert_eq!(arena.read_bytes(40, 8), vec![0; 8]);
    }

    #[test]
    fn a_job_reports_once_its_reads_and_its_push_ended() {
        let arena = Arena::new(64);
        arena.write(4, &[7; 8]);
        let push = || PushJob {
            endpoint: "holder:7200".into(),
            session: "reader".into(),
            budget: Duration::from_secs(1),
            items: vec![PushItem {
                group: 0,
                block: 3,
                spans: Vec::new(),
            }],
        };
        let pushes = Arc::new(Pushes(Default::default()));
        let reads = Reads::start(
            Arc::new(arena.clone()),
            pushes.clone(),
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        reads.submit(ReadJob {
            request_id: "r".into(),
            sources: vec![(
                "s".into(),
                Spans {
                    sources: vec![4],
                    destinations: vec![32],
                    lengths: vec![8],
                    host_bytes: 0,
                },
            )],
            push: Some(push()),
        });
        assert_eq!(
            wait_for(&reads),
            vec![("r".to_owned(), ReadOutcome::Complete)]
        );
        assert_eq!(
            *pushes.0.lock().unwrap(),
            vec![("holder:7200".to_owned(), 1)]
        );
        // A failed push fails the read it rides with.
        let reads = Reads::start(
            Arc::new(arena),
            Arc::new(NoPushes),
            NonZeroUsize::new(1).unwrap(),
        )
        .unwrap();
        reads.submit(ReadJob {
            request_id: "r".into(),
            sources: vec![("s".into(), Spans::default())],
            push: Some(push()),
        });
        assert_eq!(
            wait_for(&reads),
            vec![("r".to_owned(), ReadOutcome::Unretired)]
        );
    }

    #[test]
    fn push_and_read_overlap_concurrently() {
        use std::sync::Barrier;
        struct BReader {
            arena: Arena,
            barrier: Arc<Barrier>,
            calls: std::sync::Mutex<Vec<usize>>,
        }
        impl PageReader for BReader {
            fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
                self.calls.lock().unwrap().push(spans.lengths.len());
                self.barrier.wait();
                self.arena.read(session, spans)
            }
        }
        struct BPusher {
            barrier: Arc<Barrier>,
            fail: bool,
        }
        impl PagePusher for BPusher {
            fn push(&self, _: &str, _: &str, _: Duration, _: Vec<PushItem>) -> Result<(), String> {
                self.barrier.wait();
                if self.fail {
                    Err("push failed".into())
                } else {
                    Ok(())
                }
            }
        }
        let arena = Arena::new(64);
        arena.write(0, &[9; 8]);
        arena.write(8, &[4; 8]);
        let push = || PushJob {
            endpoint: "holder:7200".into(),
            session: "r".into(),
            budget: Duration::from_secs(1),
            items: vec![PushItem {
                group: 0,
                block: 1,
                spans: Vec::new(),
            }],
        };
        for (fail, want) in [
            (false, ReadOutcome::Complete),
            (true, ReadOutcome::Unretired),
        ] {
            let barrier = Arc::new(Barrier::new(2));
            let reader = Arc::new(BReader {
                arena: arena.clone(),
                barrier: barrier.clone(),
                calls: Default::default(),
            });
            let reads = Reads::start(
                reader.clone(),
                Arc::new(BPusher { barrier, fail }),
                NonZeroUsize::new(1).unwrap(),
            )
            .unwrap();
            reads.submit(ReadJob {
                request_id: "j".into(),
                sources: vec![(
                    "s".into(),
                    Spans {
                        sources: vec![0, 8],
                        destinations: vec![24, 32],
                        lengths: vec![8, 8],
                        host_bytes: 0,
                    },
                )],
                push: Some(push()),
            });
            assert_eq!(wait_for(&reads), vec![("j".into(), want)]);
            assert_eq!(*reader.calls.lock().unwrap(), vec![2]);
        }
        assert_eq!(arena.read_bytes(24, 8), vec![9; 8]);
        assert_eq!(arena.read_bytes(32, 8), vec![4; 8]);
    }

    #[test]
    fn a_failed_read_reports_its_failure() {
        for (reader, outcome) in [
            (
                Arc::new(Failing) as Arc<dyn PageReader>,
                ReadOutcome::Unretired,
            ),
            (Arc::new(Arena::new(4)), ReadOutcome::FailedRetired),
        ] {
            let reads =
                Reads::start(reader, Arc::new(NoPushes), NonZeroUsize::new(2).unwrap()).unwrap();
            reads.submit(ReadJob {
                request_id: "r".into(),
                sources: vec![(
                    "s".into(),
                    Spans {
                        sources: vec![1],
                        destinations: vec![2],
                        lengths: vec![8],
                        host_bytes: 0,
                    },
                )],
                push: None,
            });
            assert_eq!(wait_for(&reads), vec![("r".to_owned(), outcome)]);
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

    fn read_job(request: &str, session: &str, destination: u64) -> ReadJob {
        ReadJob {
            request_id: request.into(),
            sources: vec![(
                session.into(),
                Spans {
                    sources: vec![0],
                    destinations: vec![destination],
                    lengths: vec![8],
                    host_bytes: 0,
                },
            )],
            push: None,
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
        let spans = read_job("r", "unused", 16).sources.remove(0).1;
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
                vec![(
                    "unreachable".into(),
                    read_job("r", "unused", 16).sources.remove(0).1,
                )],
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
            .submit_member(vec![(
                "failed".into(),
                read_job("r", "unused", 16).sources.remove(0).1,
            )])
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
        reads.submit(read_job("slow", "paused", 16));
        assert_eq!(
            incoming.recv_timeout(Duration::from_secs(5)).unwrap(),
            "paused"
        );
        reads.submit(read_job("fast", "ready", 32));
        assert_eq!(
            wait_for(&reads),
            vec![("fast".to_owned(), ReadOutcome::Complete)]
        );
        assert_eq!(arena.read_bytes(32, 8), vec![7; 8]);
        assert_eq!(arena.read_bytes(16, 8), vec![0; 8]);
        drop(release);
        assert_eq!(
            wait_for(&reads),
            vec![("slow".to_owned(), ReadOutcome::Complete)]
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
            reads.submit(read_job(&format!("r{index}"), "paused", index * 8));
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
            fn push(&self, _: &str, _: &str, _: Duration, _: Vec<PushItem>) -> Result<(), String> {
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
        let sample_batch = || read_job("r", "h", 16).sources;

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
            fn push(&self, _: &str, _: &str, _: Duration, _: Vec<PushItem>) -> Result<(), String> {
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

        let fast_read = reads.submit_member(read_job("r", "h", 24).sources).unwrap();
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
