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

//! A storage source broker using the ordinary peer lookup/admission protocol.
//!
//! Metadata queries and preparation use independent workers. Lookup
//! returns metadata only; PIN prepares and exposes registered source addresses
//! after the reader's ordinary admission. No Device or Host cache page lives here.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use ts_scheduler::{PeerAnswerKind, PeerAnswerView, PeerLeaseView, PeerPageSlotView, PeerPageView};

use crate::peer::{
    read::ReadOutcome,
    storage::{
        self, Backend, Completion, Error, Limits, PreparedSource, ReadingPrefix, SourceBudget,
    },
    wire::{Prompt, Reply, Request, Stamp},
};

/// Planner callbacks inspect scheduler metadata only. The source worker must
/// release any scheduler guard before invoking the backend.
/// Complete prefix dependency plans for the specified identity contract.
pub type Planner = Arc<
    dyn Fn(&Prompt, &str, &[PeerPageSlotView]) -> Result<storage::LookupPlan, Error> + Send + Sync,
>;
/// The reader's actual all-group local match; holds no pages or source lease.
pub type LocalPrefix = Arc<dyn Fn(&Prompt) -> Result<i32, Error> + Send + Sync>;

/// Explicit broker limits. The endpoint is not a hot-cache inventory publisher.
#[derive(Clone)]
pub struct Settings {
    /// Same deployment and weight identity as the reader; a new incarnation per startup.
    pub stamp: Stamp,
    /// Persistent object weight generation, passed to the metadata planner.
    pub weight_version: String,
    /// Reader replica members whose dependencies each plan includes.
    pub members: usize,
    /// Source query and preparation budgets per lookup.
    pub limits: Limits,
    /// Bounded source preparations/reads; metadata waiting is independent.
    pub max_records: usize,
    /// Independent metadata query workers.
    pub query_workers: usize,
    /// Queue wait and metadata query share this soft deadline.
    pub query_timeout: Duration,
    /// Minimum complete prefix extension worth querying and preparing.
    pub min_extra_tokens: i32,
    /// Maximum time a record is retained without a reader message.
    pub record_lifetime: Duration,
}

enum State<P: PreparedSource> {
    Queried(storage::Hit),
    Reading(ReadingPrefix<P::Reading>),
}
struct Record<P: PreparedSource> {
    prompt: Prompt,
    reused_pages: Vec<PeerPageSlotView>,
    destinations: Option<Vec<PeerPageSlotView>>,
    boundary: i32,
    state: State<P>,
}

// Storage-only metadata stays inside this process; hot-peer wire messages
// and deployed providers do not need a protocol change.
struct Command {
    request: Request,
    reused_pages: Vec<PeerPageSlotView>,
    destinations: Option<Vec<PeerPageSlotView>>,
    enqueued: Instant,
}

// A preparation slot is independent of metadata queue depth.
struct ReadCredit(Arc<AtomicUsize>);
impl Drop for ReadCredit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
struct Slot<P: PreparedSource> {
    identity: String,
    records: HashMap<PeerLeaseView, Record<P>>,
    credit: Option<ReadCredit>,
    touched: Instant,
}
struct Shared<B: Backend> {
    settings: Mutex<Settings>,
    // Only the map lookup holds this mutex. Network work holds a per-lease lock.
    slots: Mutex<HashMap<PeerLeaseView, Arc<Mutex<Slot<B::Prepared>>>>>,
    active: Arc<AtomicUsize>,
    queued: Arc<AtomicUsize>,
    cancelled: Mutex<HashMap<PeerLeaseView, Instant>>,
    metrics: Mutex<Option<Arc<ts_metrics::PeerMetrics>>>,
    backend: B,
    planner: Planner,
    local_prefix: LocalPrefix,
    budget: SourceBudget,
}
impl<B: Backend> Shared<B> {
    fn prune(&self) {
        let lifetime = self.settings.lock().unwrap().record_lifetime;
        self.slots.lock().unwrap().retain(|_, slot| {
            slot.try_lock()
                .map_or(true, |s| s.touched.elapsed() < lifetime)
        });
    }
    fn process(&self, command: Command) -> Option<Reply> {
        let settings = self.settings.lock().unwrap().clone();
        let lookup = matches!(command.request, Request::Lookup { .. });
        if lookup {
            self.queued.fetch_sub(1, Ordering::AcqRel);
        }
        let waited = command.enqueued.elapsed();
        if lookup {
            if let Some(metrics) = self.metrics.lock().unwrap().as_ref() {
                metrics.stage(
                    "l3_query_queue",
                    if waited >= settings.query_timeout {
                        "expired"
                    } else {
                        "ok"
                    },
                    waited.as_secs_f64(),
                );
            }
            if waited >= settings.query_timeout {
                if let Request::Lookup { lease, .. } = command.request {
                    return Some(answer(&settings, lease, PeerAnswerKind::Lookup, 0, false).1);
                }
            }
        }
        let lease = match &command.request {
            Request::Layout { .. } => {
                return Some(
                    handle(
                        command,
                        &settings,
                        &self.planner,
                        &self.local_prefix,
                        &self.backend,
                        &self.budget,
                        &mut HashMap::new(),
                    )
                    .1,
                )
            }
            Request::Lookup { lease, .. }
            | Request::Pin { lease }
            | Request::Reading { lease }
            | Request::Release { lease, .. } => lease.clone(),
            Request::CheckpointPin { checkpoint, .. } => checkpoint.lease.clone(),
        };
        {
            let mut cancelled = self.cancelled.lock().unwrap();
            cancelled.retain(|_, when| when.elapsed() < settings.record_lifetime);
            if lookup && cancelled.contains_key(&lease) {
                return None;
            }
        }
        let slot = {
            let mut slots = self.slots.lock().unwrap();
            slots.retain(|_, slot| {
                slot.try_lock()
                    .map_or(true, |s| s.touched.elapsed() < settings.record_lifetime)
            });
            slots
                .entry(lease.clone())
                .or_insert_with(|| {
                    Arc::new(Mutex::new(Slot {
                        identity: settings.stamp.identity.clone(),
                        records: HashMap::new(),
                        credit: None,
                        touched: Instant::now(),
                    }))
                })
                .clone()
        };
        let mut slot = slot.lock().unwrap();
        if slot.identity != settings.stamp.identity {
            slot.records.clear();
            slot.credit = None;
            slot.identity.clone_from(&settings.stamp.identity);
        }
        slot.touched = Instant::now();
        if matches!(command.request, Request::Pin { .. }) && slot.credit.is_none() {
            if self
                .active
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                    (n < settings.max_records).then_some(n + 1)
                })
                .is_err()
            {
                return Some(answer(&settings, lease, PeerAnswerKind::Pin, 0, false).1);
            }
            slot.credit = Some(ReadCredit(self.active.clone()));
        }
        let started = Instant::now();
        let reply = handle(
            command,
            &settings,
            &self.planner,
            &self.local_prefix,
            &self.backend,
            &self.budget,
            &mut slot.records,
        )
        .1;
        if !slot
            .records
            .values()
            .any(|r| matches!(r.state, State::Reading(_)))
        {
            slot.credit = None;
        }
        if lookup {
            if let Some(metrics) = self.metrics.lock().unwrap().as_ref() {
                metrics.stage("l3_query", "completed", started.elapsed().as_secs_f64());
            }
        }
        if lookup && self.cancelled.lock().unwrap().contains_key(&lease) {
            return None;
        }
        let current = self.settings.lock().unwrap();
        (current.stamp.identity == settings.stamp.identity
            && current.weight_version == settings.weight_version)
            .then_some(reply)
    }
}

/// Metadata query pool and independent source-preparation worker.
pub struct Service {
    stop: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
    budget: SourceBudget,
    name: String,
    queries: mpsc::Sender<Command>,
    queued: Arc<AtomicUsize>,
    cancel: Box<dyn Fn(&PeerLeaseView) + Send + Sync>,
    requests: mpsc::Sender<Command>,
    replies: mpsc::Receiver<Reply>,
    // Erased closures keep the public service independent of its backend type.
    namespace: Box<dyn Fn(String, String) + Send + Sync>,
    observe: Box<dyn Fn(Option<Arc<ts_metrics::PeerMetrics>>) + Send + Sync>,
}

impl Service {
    /// Metadata has an unbounded queue; preparation has independent workers and credits.
    pub fn start<B: Backend + 'static>(
        settings: Settings,
        planner: Planner,
        local_prefix: LocalPrefix,
        backend: B,
        budget: SourceBudget,
    ) -> Result<Self, Error> {
        if settings.members == 0
            || settings.members > 1024
            || settings.max_records == 0
            || settings.max_records > 1024
            || settings.query_workers == 0
            || settings.query_workers > 128
            || settings.query_timeout.is_zero()
            || settings.min_extra_tokens <= 0
            || settings.record_lifetime.is_zero()
            || settings.stamp.name.is_empty()
            || settings.stamp.identity.is_empty()
        {
            return Err(Error("invalid storage worker settings".into()));
        }
        let name = settings.stamp.name.clone();
        let query_workers = settings.query_workers;
        let shared = Arc::new(Shared {
            settings: Mutex::new(settings),
            slots: Mutex::new(HashMap::new()),
            active: Arc::new(AtomicUsize::new(0)),
            queued: Arc::new(AtomicUsize::new(0)),
            cancelled: Mutex::new(HashMap::new()),
            metrics: Mutex::new(None),
            backend,
            planner,
            local_prefix,
            budget: budget.clone(),
        });
        let (queries, query_rx) = mpsc::channel::<Command>();
        let (requests, request_rx) = mpsc::channel::<Command>();
        let query_rx = Arc::new(Mutex::new(query_rx));
        let request_rx = Arc::new(Mutex::new(request_rx));
        let (outgoing, replies) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for index in 0..=query_workers {
            let incoming = if index < query_workers {
                query_rx.clone()
            } else {
                request_rx.clone()
            };
            let shared = shared.clone();
            let stopped = stop.clone();
            let outgoing = outgoing.clone();
            let worker = thread::Builder::new()
                .name(format!("ts-storage-{index}"))
                .spawn(move || {
                    while !stopped.load(Ordering::Acquire) {
                        let command = {
                            incoming
                                .lock()
                                .unwrap()
                                .recv_timeout(Duration::from_millis(20))
                        };
                        match command {
                            Ok(command) => {
                                if let Some(reply) = shared.process(command) {
                                    if outgoing.send(reply).is_err() {
                                        break;
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                shared.prune();
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                });
            match worker {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    stop.store(true, Ordering::Release);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(Error(error.to_string()));
                }
            }
        }
        let updates = shared.clone();
        let metrics = shared.clone();
        let cancels = shared.clone();
        let queued = shared.queued.clone();
        Ok(Self {
            stop,
            workers,
            budget,
            name,
            queries,
            queued,
            requests,
            replies,
            cancel: Box::new(move |lease| {
                cancels
                    .cancelled
                    .lock()
                    .unwrap()
                    .insert(lease.clone(), Instant::now());
                cancels.slots.lock().unwrap().remove(lease);
            }),
            namespace: Box::new(move |identity, version| {
                let mut settings = updates.settings.lock().unwrap();
                settings.stamp.identity = identity;
                settings.weight_version = version;
                updates.slots.lock().unwrap().clear();
            }),
            observe: Box::new(move |observer| {
                if let Some(observer) = &observer {
                    observer.snapshot("l3_query_queued", metrics.queued.load(Ordering::Acquire));
                    observer.snapshot("l3_active_prepares", metrics.active.load(Ordering::Acquire));
                }
                let mut previous = metrics.metrics.lock().unwrap();
                let changed = match (&*previous, &observer) {
                    (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                    (None, None) => false,
                    _ => true,
                };
                if changed {
                    metrics
                        .backend
                        .observe_queries(observer.clone().map(|metrics| {
                            Arc::new(move |stage: &str, seconds| {
                                let stage = match stage {
                                    "discovery" => "l3_discovery",
                                    "connect" => "l3_connect",
                                    _ => "l3_rpc",
                                };
                                metrics.stage(stage, "ok", seconds);
                            }) as ts_mooncake::offload::QueryObserver
                        }));
                    *previous = observer;
                }
            }),
        })
    }
    /// Logical local storage holder.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Submit a control command without waiting for storage I/O.
    pub fn request(&self, request: Request) -> Result<(), Error> {
        if let Request::Lookup { lease, prompt } = request {
            return self.lookup(lease, prompt, Vec::new());
        }
        self.requests
            .send(Command {
                request,
                reused_pages: Vec::new(),
                destinations: None,
                enqueued: Instant::now(),
            })
            .map_err(|e| Error(e.to_string()))
    }
    /// Queue metadata only, independently of source memory credits.
    pub fn lookup(
        &self,
        lease: PeerLeaseView,
        prompt: Prompt,
        reused_pages: Vec<PeerPageSlotView>,
    ) -> Result<(), Error> {
        self.queued.fetch_add(1, Ordering::AcqRel);
        self.queries
            .send(Command {
                request: Request::Lookup { lease, prompt },
                reused_pages,
                destinations: None,
                enqueued: Instant::now(),
            })
            .map_err(|e| {
                self.queued.fetch_sub(1, Ordering::AcqRel);
                Error(e.to_string())
            })
    }
    /// Cancel metadata work without interfering with an admitted read.
    pub fn cancel_lookup(&self, lease: &PeerLeaseView) {
        (self.cancel)(lease);
    }
    /// Prepare only after ordinary destination admission.
    pub fn prepare(&self, lease: PeerLeaseView, pages: &[PeerPageView]) -> Result<(), Error> {
        self.requests
            .send(Command {
                request: Request::Pin { lease },
                reused_pages: Vec::new(),
                destinations: Some(
                    pages
                        .iter()
                        .map(|p| PeerPageSlotView {
                            group_id: p.group_id,
                            slot: p.slot,
                        })
                        .collect(),
                ),
                enqueued: Instant::now(),
            })
            .map_err(|e| Error(e.to_string()))
    }
    /// Poll without blocking the scheduler.
    pub fn poll(&self) -> impl Iterator<Item = Reply> + '_ {
        self.replies.try_iter()
    }
    /// Atomically change the query namespace; old replies retain their old identity.
    pub fn set_namespace(&self, identity: String, version: String) {
        (self.namespace)(identity, version);
    }
    /// Observe metadata queue and source work independently.
    pub fn set_metrics(&self, metrics: Option<Arc<ts_metrics::PeerMetrics>>) {
        (self.observe)(metrics);
    }
    /// Reserved and quarantined source bytes.
    pub fn source_usage(&self) -> (u64, u64) {
        self.budget.usage()
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn answer(
    settings: &Settings,
    lease: PeerLeaseView,
    kind: PeerAnswerKind,
    num_tokens: i32,
    held: bool,
) -> (String, Reply) {
    (
        lease.reader.clone(),
        Reply::Answer {
            stamp: settings.stamp.clone(),
            answer: PeerAnswerView {
                lease,
                kind,
                num_tokens,
                held,
                pages: Vec::new(),
            },
        },
    )
}

fn handle<B: Backend>(
    command: Command,
    settings: &Settings,
    planner: &Planner,
    local_prefix: &LocalPrefix,
    backend: &B,
    budget: &SourceBudget,
    records: &mut HashMap<PeerLeaseView, Record<B::Prepared>>,
) -> (String, Reply) {
    let Command {
        request,
        reused_pages,
        destinations,
        enqueued,
    } = command;
    match request {
        Request::Layout { reply_to } => (
            reply_to,
            Reply::StorageLayout {
                stamp: settings.stamp.clone(),
                members: settings.members as u32,
            },
        ),
        Request::Lookup { lease, prompt } => {
            if let Some(record) = records.get(&lease) {
                // Retransmission is idempotent. Reusing a live id for another
                // prompt must never replace a source underneath its reader.
                let boundary = if record.prompt == prompt && record.reused_pages == reused_pages {
                    record.boundary
                } else {
                    0
                };
                return answer(settings, lease, PeerAnswerKind::Lookup, boundary, false);
            }
            let queried = (|| {
                let local = local_prefix(&prompt)?;
                if local < 0 || local > prompt.max_tokens {
                    return Err(Error("invalid local prefix".into()));
                }
                if prompt.max_tokens - local < settings.min_extra_tokens {
                    return Ok(None);
                }
                let plan = planner(&prompt, &settings.weight_version, &reused_pages)?;
                let Some(hit) = storage::query_inventory(
                    backend,
                    plan,
                    &reused_pages,
                    settings.limits,
                    enqueued + settings.query_timeout,
                )?
                else {
                    return Ok(None);
                };
                if hit.num_tokens() - local < settings.min_extra_tokens
                    || hit.bytes() > budget.available()
                {
                    return Ok(None);
                }
                Ok(Some(hit))
            })();
            let boundary = match queried {
                Ok(Some(hit)) => {
                    let boundary = hit.num_tokens();
                    records.insert(
                        lease.clone(),
                        Record {
                            prompt,
                            reused_pages,
                            destinations: None,
                            boundary,
                            state: State::Queried(hit),
                        },
                    );
                    boundary
                }
                Ok(None) => 0,
                Err(error) => {
                    tracing::warn!(%error, "L3 metadata lookup unavailable");
                    0
                }
            };
            answer(settings, lease, PeerAnswerKind::Lookup, boundary, false)
        }
        Request::Pin { lease } => {
            let Some(mut record) = records.remove(&lease) else {
                return answer(settings, lease, PeerAnswerKind::Pin, 0, false);
            };
            if matches!(record.state, State::Reading(_)) && record.destinations != destinations {
                // An idempotent retry cannot change sources beneath a read.
                records.insert(lease.clone(), record);
                return answer(settings, lease, PeerAnswerKind::Pin, 0, false);
            }
            let reading = match record.state {
                State::Queried(hit) => match destinations.as_ref() {
                    Some(pages) => hit.restrict_to(pages),
                    None => Ok(hit),
                }
                .and_then(|hit| storage::prepare(backend, hit, settings.limits, budget))
                .and_then(|ready| ready.ok_or_else(|| Error("L3 source budget unavailable".into())))
                .and_then(|ready| ready.begin_read()),
                State::Reading(reading) => Ok(reading),
            };
            let Ok(reading) = reading else {
                return answer(settings, lease, PeerAnswerKind::Pin, 0, false);
            };
            let ranks = (0..settings.members)
                .map(|rank| reading.objects(rank))
                .collect::<Result<Vec<_>, _>>();
            let Ok(ranks) = ranks else {
                // A duplicate PIN may mean the reader already started. Do not
                // manufacture retirement on malformed descriptors; keep TTL.
                return answer(settings, lease, PeerAnswerKind::Pin, 0, false);
            };
            record.state = State::Reading(reading);
            record.destinations = destinations;
            let boundary = record.boundary;
            records.insert(lease.clone(), record);
            (
                lease.reader.clone(),
                Reply::Prepared {
                    stamp: settings.stamp.clone(),
                    lease,
                    num_tokens: boundary,
                    ranks,
                },
            )
        }
        Request::CheckpointPin { checkpoint, .. } => {
            // Storage preparation uses admitted destinations, not a hot-cache checkpoint.
            answer(settings, checkpoint.lease, PeerAnswerKind::Pin, 0, false)
        }
        Request::Reading { lease } => answer(settings, lease, PeerAnswerKind::Pin, 0, false),
        Request::Release { lease, demote } => {
            let complete = match records.remove(&lease).map(|r| r.state) {
                Some(State::Reading(reading)) => {
                    // The reader sends release only after all members proved
                    // retirement; false means some retired read was unsuccessful.
                    let outcome = if demote {
                        ReadOutcome::Complete
                    } else {
                        ReadOutcome::FailedRetired
                    };
                    reading.finish(&vec![outcome; settings.members]) == Completion::Complete
                }
                _ => false,
            };
            answer(settings, lease, PeerAnswerKind::Release, 0, complete)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::AtomicUsize, Condvar};
    use ts_mooncake::offload::{Ready, Replica};

    #[derive(Default)]
    struct Gate {
        opened: Mutex<bool>,
        wake: Condvar,
    }
    impl Gate {
        fn wait(&self) {
            let mut open = self.opened.lock().unwrap();
            while !*open {
                open = self.wake.wait(open).unwrap();
            }
        }
        fn open(&self) {
            *self.opened.lock().unwrap() = true;
            self.wake.notify_all();
        }
    }
    struct Provider {
        query_gate: Arc<Gate>,
        prepare_gate: Arc<Gate>,
        entered: mpsc::Sender<&'static str>,
        calls: Arc<AtomicUsize>,
    }
    struct Source(Ready);
    impl PreparedSource for Source {
        type Reading = Self;
        fn begin_read(self) -> Result<Self, Error> {
            Ok(self)
        }
    }
    impl storage::ReadingSource for Source {
        fn source(&self) -> &Ready {
            &self.0
        }
        fn release_retired(self) -> Result<bool, Error> {
            Ok(true)
        }
    }
    impl Backend for Provider {
        type Prepared = Source;
        fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            self.entered.send("query").unwrap();
            self.query_gate.wait();
            Ok(keys
                .iter()
                .map(|_| {
                    vec![Replica {
                        endpoint: "provider:1".into(),
                        bytes: 16,
                        generation: [1, 2],
                    }]
                })
                .collect())
        }
        fn prepare(
            &self,
            _: &str,
            keys: &[String],
            _: &[u64],
            _: &[[u64; 2]],
        ) -> Result<Source, Error> {
            self.entered.send("prepare").unwrap();
            self.prepare_gate.wait();
            Ok(Source(Ready {
                batch_id: 1,
                addresses: vec![1; keys.len()],
                session: "provider".into(),
                ttl_ms: 15000,
            }))
        }
    }
    struct Fixture {
        service: Service,
        query: Arc<Gate>,
        prepare: Arc<Gate>,
        entered: mpsc::Receiver<&'static str>,
        calls: Arc<AtomicUsize>,
    }
    impl Fixture {
        fn new(workers: usize, timeout: Duration) -> Self {
            let query = Arc::new(Gate::default());
            let prepare = Arc::new(Gate::default());
            let (sender, entered) = mpsc::channel();
            let calls = Arc::new(AtomicUsize::new(0));
            let service = Service::start(
                Settings {
                    stamp: Stamp {
                        name: "l3@reader".into(),
                        incarnation: 1,
                        identity: "model/v1".into(),
                    },
                    weight_version: "v1".into(),
                    members: 1,
                    limits: Limits {
                        max_query_keys: 64,
                        max_candidates: 1,
                        max_prepare_bytes: 1024,
                        max_source_batch_bytes: 1024,
                        max_source_batches: 1,
                    },
                    max_records: 1,
                    query_workers: workers,
                    query_timeout: timeout,
                    min_extra_tokens: 1,
                    record_lifetime: Duration::from_secs(15),
                },
                Arc::new(|prompt, _, _| {
                    Ok(vec![storage::PrefixPlan {
                        num_tokens: prompt.max_tokens,
                        members: 1,
                        objects: vec![storage::Object {
                            key: "kv".into(),
                            rank: 0,
                            group_id: 0,
                            slot: 0,
                            bytes: 16,
                            fragments: Arc::from([]),
                        }],
                    }]
                    .into())
                }),
                Arc::new(|_| Ok(0)),
                Provider {
                    query_gate: query.clone(),
                    prepare_gate: prepare.clone(),
                    entered: sender,
                    calls: calls.clone(),
                },
                SourceBudget::new(1024).unwrap(),
            )
            .unwrap();
            Self {
                service,
                query,
                prepare,
                entered,
                calls,
            }
        }
        fn lookup(&self, id: u64) {
            self.service
                .lookup(
                    lease(id),
                    Prompt {
                        prefix_hashes: vec!["a".repeat(64)],
                        tokens: vec![1; 128],
                        max_tokens: 128,
                    },
                    vec![],
                )
                .unwrap();
        }
        fn reply(&self) -> Reply {
            let until = Instant::now() + Duration::from_secs(3);
            loop {
                if let Some(reply) = self.service.poll().next() {
                    return reply;
                }
                assert!(Instant::now() < until, "query never completed");
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            self.query.open();
            self.prepare.open();
        }
    }
    fn lease(id: u64) -> PeerLeaseView {
        PeerLeaseView {
            reader: "reader".into(),
            id,
        }
    }

    #[test]
    fn queries_exceed_the_old_queue_and_record_limits_with_two_workers() {
        let fixture = Fixture::new(2, Duration::from_secs(5));
        for id in 1..=128 {
            fixture.lookup(id);
        }
        assert_eq!(
            fixture
                .entered
                .recv_timeout(Duration::from_secs(1))
                .unwrap(),
            "query"
        );
        assert_eq!(
            fixture
                .entered
                .recv_timeout(Duration::from_secs(1))
                .unwrap(),
            "query"
        );
        assert!(fixture
            .entered
            .recv_timeout(Duration::from_millis(20))
            .is_err());
        fixture.query.open();
        for _ in 1..=128 {
            match fixture.reply() {
                Reply::Answer { answer, .. } => assert_eq!(answer.num_tokens, 128),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(fixture.calls.load(Ordering::Acquire), 128);
        assert_eq!(
            fixture.service.source_usage(),
            (0, 0),
            "metadata holds no source buffers"
        );
    }

    #[test]
    fn expired_queued_queries_never_call_storage() {
        let fixture = Fixture::new(1, Duration::from_millis(100));
        fixture.lookup(1);
        fixture
            .entered
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        for id in 2..=33 {
            fixture.lookup(id);
        }
        thread::sleep(Duration::from_millis(140));
        fixture.query.open();
        for _ in 1..=33 {
            let _ = fixture.reply();
        }
        assert_eq!(fixture.calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn cancelled_queued_lookup_never_calls_storage() {
        let fixture = Fixture::new(1, Duration::from_secs(5));
        fixture.lookup(1);
        fixture
            .entered
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        fixture.lookup(2);
        fixture.service.cancel_lookup(&lease(2));
        fixture.query.open();
        let _ = fixture.reply();
        thread::sleep(Duration::from_millis(30));
        assert_eq!(fixture.calls.load(Ordering::Acquire), 1);
        assert_eq!(fixture.service.poll().count(), 0);
    }

    #[test]
    fn slow_preparation_does_not_block_metadata_queries() {
        let fixture = Fixture::new(2, Duration::from_secs(5));
        fixture.query.open();
        fixture.lookup(1);
        let _ = fixture.reply();
        fixture
            .entered
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        fixture
            .service
            .request(Request::Pin { lease: lease(1) })
            .unwrap();
        assert_eq!(
            fixture
                .entered
                .recv_timeout(Duration::from_secs(1))
                .unwrap(),
            "prepare"
        );
        fixture.lookup(2);
        match fixture.reply() {
            Reply::Answer { answer, .. } => assert_eq!(answer.lease.id, 2),
            other => panic!("unexpected {other:?}"),
        }
        fixture.prepare.open();
        assert!(matches!(fixture.reply(), Reply::Prepared { .. }));
    }
    #[test]
    fn metadata_waiting_does_not_bypass_preparation_credits() {
        let fixture = Fixture::new(2, Duration::from_secs(5));
        fixture.query.open();
        fixture.prepare.open();
        fixture.lookup(1);
        let _ = fixture.reply();
        fixture
            .service
            .request(Request::Pin { lease: lease(1) })
            .unwrap();
        assert!(matches!(fixture.reply(), Reply::Prepared { .. }));
        fixture.lookup(2);
        let _ = fixture.reply();
        fixture
            .service
            .request(Request::Pin { lease: lease(2) })
            .unwrap();
        match fixture.reply() {
            Reply::Answer { answer, .. } => assert_eq!(answer.num_tokens, 0),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(fixture.service.source_usage(), (16, 0));
        fixture
            .service
            .request(Request::Release {
                lease: lease(1),
                demote: true,
            })
            .unwrap();
        let _ = fixture.reply();
        assert_eq!(fixture.service.source_usage(), (0, 0));
        fixture
            .service
            .request(Request::Pin { lease: lease(2) })
            .unwrap();
        assert!(matches!(fixture.reply(), Reply::Prepared { .. }));
        fixture
            .service
            .request(Request::Release {
                lease: lease(2),
                demote: true,
            })
            .unwrap();
        let _ = fixture.reply();
    }

    #[test]
    fn a_namespace_update_discards_inflight_query_results() {
        let fixture = Fixture::new(2, Duration::from_secs(5));
        fixture.lookup(1);
        fixture
            .entered
            .recv_timeout(Duration::from_secs(1))
            .unwrap();
        fixture
            .service
            .set_namespace("model/v2".into(), "v2".into());
        fixture.query.open();
        fixture.lookup(2);
        match fixture.reply() {
            Reply::Answer { stamp, answer } => {
                assert_eq!(stamp.identity, "model/v2");
                assert_eq!(answer.lease.id, 2);
            }
            other => panic!("unexpected {other:?}"),
        }
        thread::sleep(Duration::from_millis(20));
        assert_eq!(fixture.service.poll().count(), 0);
    }
}
