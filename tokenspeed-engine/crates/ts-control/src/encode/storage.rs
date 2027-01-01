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

//! Optional shared embedding storage. Only the leader queries and publishes.
//! Each rank reads the same complete object into its own Host pages.

use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU64,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use sha2::{Digest, Sha256};
use ts_l3::{Executor, ExecutorError, Operation, StorageKey, StoragePressure};
use ts_wire::MultimodalDataItem;

use super::{cache::HostEntry, CacheDecision, CachePlan, EmbeddingCache, EncodedRows};

/// Layout of the tower's output and the encoder's asynchronous I/O budgets.
pub struct StorageConfig {
    /// Main and deepstack elements per output row.
    pub widths: (i64, i64),
    /// Output scalar type, as in the send ring.
    pub dtype: String,
    /// Size of one scalar in bytes.
    pub element_bytes: u64,
    /// Bounds for a pending lookup and a completed read awaiting dispatch.
    pub timeouts_us: (u64, u64),
    /// Maximum pages held by storage transfers.
    pub max_host_blocks: usize,
    /// Stop issuing work at high pressure and resume below the low mark.
    pub pressure_high: StoragePressure,
    /// Low watermark.
    pub pressure_low: StoragePressure,
}

#[derive(Clone, Debug)]
pub(super) struct Object {
    pub key: u64,
    digest: String,
    rows: i64,
    bytes: u64,
    count: usize,
}

impl Object {
    fn keys(&self) -> impl Iterator<Item = StorageKey> + '_ {
        (0..self.count).map(|page| StorageKey {
            group: 0,
            content_hash: self.digest.clone(),
            page_offset: page as i32,
        })
    }
}

// Prefix variable fields with their length. The frontend hashes the pixels,
// but grid dimensions and other tower inputs can change their interpretation.
fn identity(item: &MultimodalDataItem, rows: i64) -> Option<[u8; 32]> {
    fn field(hash: &mut Sha256, value: &[u8]) {
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value);
    }
    fn layout(hash: &mut Sha256, dtype: &str, shape: &[i64]) {
        field(
            hash,
            dtype.strip_prefix("torch.").unwrap_or(dtype).as_bytes(),
        );
        hash.update((shape.len() as u64).to_le_bytes());
        for n in shape {
            hash.update(n.to_le_bytes());
        }
    }
    let mut hash = Sha256::new();
    hash.update(item.hash?.to_le_bytes());
    hash.update([item.modality as u8]);
    hash.update(rows.to_le_bytes());
    if let Some(tensor) = &item.feature {
        layout(&mut hash, &tensor.dtype, &tensor.shape);
    } else {
        let handle = item.feature_shm.as_ref()?;
        layout(&mut hash, &handle.dtype, &handle.shape);
    }
    let mut metadata: Vec<_> = item.model_specific_data.0.iter().collect();
    metadata.sort_by_key(|(name, _)| name);
    for (name, tensor) in metadata {
        // The packer marks image frames for request metrics only.
        if name == "metric_has_video" {
            continue;
        }
        field(&mut hash, name.as_bytes());
        layout(&mut hash, &tensor.dtype, &tensor.shape);
        field(&mut hash, &tensor.data);
    }
    Some(hash.finalize().into())
}

fn blocks(entry: &HostEntry) -> Result<Vec<i32>, ExecutorError> {
    // ts-l3 reserves block zero. The encoder's page table starts at zero.
    entry
        .pages
        .iter()
        .map(|&page| {
            i32::try_from(page)
                .ok()
                .and_then(|index| index.checked_add(1))
                .ok_or(ExecutorError::Invalid("encoder Host block out of range"))
        })
        .collect()
}

struct QueryObject {
    pages: usize,
    waiters: Vec<u64>,
}

enum Job {
    Query(Vec<QueryObject>),
    Get {
        key: u64,
        waiters: HashSet<u64>,
        entry: Arc<HostEntry>,
    },
    Put(Arc<HostEntry>),
}

/// Extra data-plane work for a placement that touches shared pages.
#[derive(Debug)]
pub struct StorageTransfer {
    /// L3 reads that need a layout (key, rows) before promotion.
    pub restored: Vec<(u64, i64)>,
    /// Copy this device fill to Host for publication.
    pub mirror: Option<(u64, Vec<usize>)>,
    /// Report this fence after all page transfers have retired.
    pub fence: u64,
}

struct Copy {
    _pins: Vec<Arc<HostEntry>>,
    publish: Option<(Object, Arc<HostEntry>)>,
}

enum Phase {
    // One reference per admission sharing the existence query.
    Query(Arc<u64>),
    Found,
    Reading(u64),
    Loaded(Arc<HostEntry>),
    Ready(Arc<HostEntry>),
    Miss(Fallback),
}

struct Lookup {
    deadline: u64,
    started: Option<Instant>,
    phase: Phase,
}

// The largest vote wins across ranks. A failed GET or resource limit
// overrides pending work, and unretired I/O takes precedence over both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Fallback {
    QueryMiss,
    GetFailed,
    Capacity,
    Pressure,
    WaitTimeout,
    ReadyTimeout,
    Quarantined,
}

impl Fallback {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::QueryMiss => "query_miss",
            Self::GetFailed => "get_failed",
            Self::Capacity => "capacity",
            Self::Pressure => "pressure",
            Self::WaitTimeout => "wait_timeout",
            Self::ReadyTimeout => "ready_timeout",
            Self::Quarantined => "quarantined",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Vote {
    Success,
    Pending,
    Failed(Fallback),
}

impl Vote {
    pub(super) fn code(self) -> u8 {
        match self {
            Self::Success => 0,
            Self::Pending => 1,
            Self::Failed(reason) => 2 + reason as u8,
        }
    }

    pub(super) fn decode(code: u8) -> Option<Self> {
        use Fallback::*;
        Some(match code {
            0 => Self::Success,
            1 => Self::Pending,
            2 => Self::Failed(QueryMiss),
            3 => Self::Failed(GetFailed),
            4 => Self::Failed(Capacity),
            5 => Self::Failed(Pressure),
            6 => Self::Failed(WaitTimeout),
            7 => Self::Failed(ReadyTimeout),
            8 => Self::Failed(Quarantined),
            _ => return None,
        })
    }
}

impl Lookup {
    // A ready embedding can later time out waiting for a send slot. Its
    // lookup already finished when the ranks agreed on the loaded pages.
    fn finish(&mut self, metrics: Option<&ts_metrics::EncoderMetrics>) {
        if let (Some(started), Some(metrics)) = (self.started.take(), metrics) {
            metrics.l3_lookup(started.elapsed().as_secs_f64());
        }
    }

    fn vote(&self) -> Vote {
        match self.phase {
            Phase::Miss(reason) => Vote::Failed(reason),
            Phase::Query(_) | Phase::Reading(_) => Vote::Pending,
            _ => Vote::Success,
        }
    }
}

/// One rank's L3 operations, including detached jobs that still own pages.
pub struct EmbeddingStorage {
    executor: Executor,
    metrics: Option<Box<ts_metrics::L3Metrics>>,
    next_snapshot: u64,
    config: StorageConfig,
    leader: bool,
    page_bytes: NonZeroU64,
    capacity: u64,
    next_id: u64,
    pressured: bool,
    jobs: HashMap<u64, Job>,
    // One per GET, regardless of how many admissions share it. The job,
    // its waiters and the H2D fence own the pages in turn.
    reads: Vec<Weak<HostEntry>>,
    copies: HashMap<u64, Copy>,
    lookups: HashMap<u64, Lookup>,
    quarantine: Vec<Arc<HostEntry>>,
    arena: Option<Box<dyn Send>>,
    pub(super) now: u64,
}

impl Drop for EmbeddingStorage {
    fn drop(&mut self) {
        self.close();
    }
}

impl EmbeddingStorage {
    fn close(&mut self) {
        if let Err(error) = self.executor.close(Duration::from_secs(5)) {
            tracing::error!(%error, "retaining the encoder Host arena until process exit");
            std::mem::forget(self.arena.take());
        }
    }

    // Close first so the final snapshot includes completions and jobs
    // rejected while draining. Drop still closes on unwinding.
    pub(super) fn shutdown(mut self) {
        self.close();
        if let Some(metrics) = &mut self.metrics {
            metrics.record_io(&self.executor.snapshot());
        }
    }

    /// Keep the owner of the executor's registered memory alive through shutdown.
    pub fn new(
        executor: Executor,
        config: StorageConfig,
        leader: bool,
        page_bytes: NonZeroU64,
        capacity: u64,
        arena: Box<dyn Send>,
    ) -> Self {
        Self {
            executor,
            metrics: None,
            next_snapshot: 0,
            config,
            leader,
            page_bytes,
            capacity,
            next_id: 0,
            pressured: false,
            jobs: HashMap::new(),
            reads: Vec::new(),
            copies: HashMap::new(),
            lookups: HashMap::new(),
            quarantine: Vec::new(),
            arena: Some(arena),
            now: 0,
        }
    }

    /// Export the local executor on every TP rank, including non-readers.
    pub fn with_metrics(mut self, metrics: ts_metrics::L3Metrics) -> Self {
        self.metrics = Some(Box::new(metrics));
        self
    }

    pub(super) fn object(&self, item: &MultimodalDataItem, rows: i64) -> Option<Object> {
        let (main, deep) = self.config.widths;
        let bytes = u64::try_from(rows.checked_mul(main.checked_add(deep)?)?)
            .ok()?
            .checked_mul(self.config.element_bytes)?;
        if bytes == 0 || bytes > self.capacity {
            return None;
        }
        let count = usize::try_from(bytes.div_ceil(self.page_bytes.get())).ok()?;
        i32::try_from(count).ok()?;
        let hash = identity(item, rows)?;
        Some(Object {
            key: u64::from_le_bytes(hash[..8].try_into().unwrap()),
            digest: format!("{:x}", sha2::digest::Output::<Sha256>::from(hash)),
            rows,
            bytes,
            count,
        })
    }

    pub(super) fn busy(&self) -> bool {
        !self.jobs.is_empty() || !self.copies.is_empty()
    }

    pub(super) fn lookup_deadline(&self) -> Option<u64> {
        // A locally loaded GET can still be waiting for another TP rank.
        // Ready entries wait for a send slot, detached jobs only for retirement.
        self.lookups
            .values()
            .filter(|lookup| !matches!(lookup.phase, Phase::Ready(_) | Phase::Miss(_)))
            .map(|lookup| lookup.deadline)
            .min()
    }

    pub(super) fn vote(&self, id: u64) -> Vote {
        // Vote even before the first lookup so no peer starts work for a
        // shared miss that this rank can no longer serve.
        if !self.quarantine.is_empty() {
            return Vote::Failed(Fallback::Quarantined);
        }
        self.lookups.get(&id).map_or(Vote::Success, Lookup::vote)
    }

    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn transfer_limit(&self, count: usize) -> Option<Fallback> {
        if !self.quarantine.is_empty() {
            return Some(Fallback::Quarantined);
        }
        if self.pressured {
            return Some(Fallback::Pressure);
        }
        if count > self.executor.config().max_keys_per_operation
            || self.jobs.len() >= self.executor.config().max_operations
        {
            return Some(Fallback::Capacity);
        }
        // A completed GET releases its operation credit at dispatch, but
        // its pages stay charged until the last copy or waiter lets go.
        let held = self
            .lookups
            .values()
            .filter_map(|lookup| match &lookup.phase {
                Phase::Loaded(entry) | Phase::Ready(entry) => Some(entry.pages[0]),
                _ => None,
            })
            .collect::<HashSet<_>>();
        if self.jobs.len() + held.len() >= self.executor.config().max_operations {
            return Some(Fallback::Capacity);
        }
        let reads = self
            .reads
            .iter()
            .filter_map(Weak::upgrade)
            .map(|entry| entry.pages.len())
            .sum::<usize>();
        let writes = self
            .jobs
            .values()
            .map(|job| match job {
                Job::Put(entry) => entry.pages.len(),
                _ => 0,
            })
            .sum::<usize>();
        let staging = self
            .copies
            .values()
            .filter_map(|copy| copy.publish.as_ref())
            .map(|(object, _)| object.count)
            .sum::<usize>();
        (reads + writes + staging + count > self.config.max_host_blocks)
            .then_some(Fallback::Capacity)
    }

    /// The caller has already fenced the tower output via the send ring.
    pub(super) fn mirror(
        &self,
        cache: &mut EmbeddingCache,
        object: &Object,
        rows: &EncodedRows,
        plan: &mut CachePlan,
    ) -> Option<(Object, Arc<HostEntry>)> {
        if !self.leader
            || rows.rows != object.rows
            || rows.dtype != self.config.dtype
            || (rows.hidden, rows.deepstack_width) != self.config.widths
            || rows.nbytes + rows.deepstack_nbytes != object.bytes
            || self.transfer_limit(object.count).is_some()
        {
            return None;
        }
        let entry = cache.reserve(object.bytes, plan)?;
        cache.install(object.key, entry.clone());
        Some((object.clone(), entry))
    }

    pub(super) fn fence(
        &mut self,
        pins: Vec<Arc<HostEntry>>,
        restored: Vec<(u64, i64)>,
        publish: Option<(Object, Arc<HostEntry>)>,
    ) -> Option<StorageTransfer> {
        if pins.is_empty() && publish.is_none() {
            return None;
        }
        let fence = self.id();
        let mirror = publish
            .as_ref()
            .map(|(object, entry)| (object.key, entry.pages.clone()));
        self.copies.insert(
            fence,
            Copy {
                _pins: pins,
                publish,
            },
        );
        Some(StorageTransfer {
            fence,
            mirror,
            restored,
        })
    }

    pub(super) fn has_copies(&self) -> bool {
        !self.copies.is_empty()
    }

    pub(super) fn poll(&mut self, copies: Vec<u64>) -> Result<(), ExecutorError> {
        let poll = self.executor.poll();
        self.now = poll.now_us as u64;
        let p = poll.pressure;
        let high = self.config.pressure_high;
        let low = self.config.pressure_low;
        if p.queued_operations >= high.queued_operations
            || p.queued_bytes >= high.queued_bytes
            || p.oldest_operation_us >= high.oldest_operation_us
        {
            self.pressured = true;
        } else if p.queued_operations <= low.queued_operations
            && p.queued_bytes <= low.queued_bytes
            && p.oldest_operation_us <= low.oldest_operation_us
        {
            self.pressured = false;
        }
        for done in poll.completions {
            let Some(job) = self.jobs.remove(&done.op_id) else {
                continue;
            };
            if !done.retired {
                tracing::error!(
                    op_id = done.op_id,
                    "encoder L3 I/O did not retire, restart this worker to restore shared caching"
                );
            }
            match job {
                Job::Query(batch) => {
                    let mut answers = done.success.into_iter();
                    for QueryObject { pages, waiters } in batch {
                        // Consume the whole page range even after a miss.
                        let found = answers.by_ref().take(pages).filter(|v| *v).count() == pages;
                        for id in waiters {
                            if let Some(lookup) = self.lookups.get_mut(&id).filter(
                                |l| matches!(&l.phase, Phase::Query(op) if **op == done.op_id),
                            ) {
                                lookup.phase = if done.retired && found {
                                    Phase::Found
                                } else {
                                    Phase::Miss(Fallback::QueryMiss)
                                };
                            }
                        }
                    }
                }
                Job::Get { waiters, entry, .. } => {
                    let complete = done.retired
                        && done.success.len() == entry.pages.len()
                        && done.success.iter().all(|v| *v);
                    for id in waiters {
                        let lookup = self.lookups.get_mut(&id).expect("attached reader");
                        lookup.phase = if complete {
                            Phase::Loaded(entry.clone())
                        } else {
                            Phase::Miss(Fallback::GetFailed)
                        };
                    }
                    if !done.retired {
                        self.quarantine.push(entry);
                    }
                }
                Job::Put(entry) if !done.retired => self.quarantine.push(entry),
                Job::Put(_) => {}
            }
        }
        for fence in copies {
            let Some((object, entry)) = self.copies.remove(&fence).and_then(|c| c.publish) else {
                continue;
            };
            if self.transfer_limit(object.count).is_some() {
                continue;
            }
            let op_id = self.id();
            self.executor.submit_object(
                &Operation::Put {
                    op_id,
                    keys: object.keys().collect(),
                    host_blocks: blocks(&entry)?,
                },
                object.bytes,
            )?;
            self.jobs.insert(op_id, Job::Put(entry));
        }
        self.reads.retain(|entry| entry.strong_count() != 0);
        Ok(())
    }

    // Snapshot after dispatch. The executor walks its jobs under a lock, so
    // keep it out of the round's latency-sensitive poll and TP exchange.
    pub(super) fn record_io(&mut self) {
        if let Some(metrics) = &mut self.metrics {
            if self.now >= self.next_snapshot {
                metrics.record_io(&self.executor.snapshot());
                self.next_snapshot = self.now.saturating_add(1_000_000);
            }
        }
    }

    /// Resolve only agreed local misses. A round is also the coalescing
    /// window for existence queries. Never delay a local hit to fill a batch.
    pub(super) fn resolve(
        &mut self,
        now: u64,
        votes: &HashMap<u64, Vote>,
        ready: &mut HashMap<u64, CacheDecision>,
        queued: &std::collections::VecDeque<u64>,
        requests: &HashMap<u64, super::Admitted>,
        metrics: Option<&ts_metrics::EncoderMetrics>,
    ) -> Result<(Vec<u64>, Vec<u64>), ExecutorError> {
        let mut queries = Vec::new();
        let mut reads = Vec::new();
        for &id in queued {
            let Some(decision) = ready.get_mut(&id) else {
                continue;
            };
            if decision.hit() {
                self.detach(id)?;
                continue;
            }
            let Some(object) = &requests[&id].object else {
                continue;
            };
            let vote = votes[&id];
            let Some(lookup) = self.lookups.get_mut(&id) else {
                if let Vote::Failed(reason) = vote {
                    *decision = CacheDecision::Fallback(reason);
                    continue;
                }
                if object.count > self.config.max_host_blocks
                    || object.count > self.executor.config().max_keys_per_operation
                {
                    *decision = CacheDecision::Fallback(Fallback::Capacity);
                    continue;
                }
                self.lookups.insert(
                    id,
                    Lookup {
                        deadline: now.saturating_add(self.config.timeouts_us.0),
                        started: metrics.map(|_| Instant::now()),
                        // Non-leaders defer to TP0's existence vote.
                        phase: Phase::Found,
                    },
                );
                if self.leader {
                    queries.push(id);
                }
                ready.remove(&id);
                continue;
            };
            let failure = match vote {
                Vote::Failed(reason) => Some(reason),
                _ if now >= lookup.deadline => Some(if matches!(lookup.phase, Phase::Ready(_)) {
                    Fallback::ReadyTimeout
                } else {
                    Fallback::WaitTimeout
                }),
                _ => None,
            };
            if let Some(reason) = failure {
                lookup.finish(metrics);
                let phase = std::mem::replace(&mut lookup.phase, Phase::Miss(reason));
                self.stop_waiting(id, phase)?;
                *decision = CacheDecision::Fallback(reason);
                continue;
            }
            if vote == Vote::Success {
                match &lookup.phase {
                    Phase::Found => reads.push(id),
                    Phase::Loaded(entry) => {
                        lookup.phase = Phase::Ready(entry.clone());
                        lookup.deadline = now.saturating_add(self.config.timeouts_us.1);
                        lookup.finish(metrics);
                        *decision = CacheDecision::Shared;
                    }
                    Phase::Ready(_) => *decision = CacheDecision::Shared,
                    _ => unreachable!("pending or failed vote"),
                }
            }
            if !decision.hit() {
                ready.remove(&id);
            }
        }
        Ok((reads, queries))
    }

    /// Issue new existence checks last so they cannot take the last credit
    /// away from reads already agreed in this round.
    pub(super) fn query_misses(
        &mut self,
        queries: Vec<u64>,
        requests: &HashMap<u64, super::Admitted>,
    ) -> Result<(), ExecutorError> {
        // Group the whole round before splitting it into operations. A late
        // duplicate still belongs to the first occurrence's query.
        let mut positions = HashMap::new();
        let mut objects = Vec::new();
        for id in queries {
            let object = requests[&id].object.as_ref().expect("L3 query");
            let index = positions.entry(object.digest.as_str()).or_insert_with(|| {
                objects.push((object, Vec::new()));
                objects.len() - 1
            });
            objects[*index].1.push(id);
        }

        let max_keys = self.executor.config().max_keys_per_operation;
        let mut batch = Vec::new();
        let mut keys = Vec::new();
        for (object, waiters) in objects {
            if keys.len() + object.count > max_keys {
                self.query(std::mem::take(&mut batch), std::mem::take(&mut keys))?;
            }
            batch.push(QueryObject {
                pages: object.count,
                waiters,
            });
            keys.extend(object.keys());
        }
        if !batch.is_empty() {
            self.query(batch, keys)?;
        }
        Ok(())
    }

    fn query(
        &mut self,
        batch: Vec<QueryObject>,
        keys: Vec<StorageKey>,
    ) -> Result<(), ExecutorError> {
        if let Some(reason) = self.transfer_limit(0) {
            for id in batch.into_iter().flat_map(|object| object.waiters) {
                self.lookups.get_mut(&id).unwrap().phase = Phase::Miss(reason);
            }
        } else {
            let op_id = self.id();
            self.executor.submit(&[Operation::Query { op_id, keys }])?;
            let query = Arc::new(op_id);
            for id in batch.iter().flat_map(|object| &object.waiters) {
                self.lookups.get_mut(id).unwrap().phase = Phase::Query(query.clone());
            }
            self.jobs.insert(op_id, Job::Query(batch));
        }
        Ok(())
    }

    // Reserve only after batch selection. Evicting a local hit between
    // the TP vote and its promotion would invalidate the snapshot.
    pub(super) fn read(
        &mut self,
        cache: &mut EmbeddingCache,
        id: u64,
        object: &Object,
        plan: &mut CachePlan,
    ) -> Result<(), ExecutorError> {
        let phase = self.get(cache, id, object, plan)?;
        self.lookups.get_mut(&id).unwrap().phase = phase;
        Ok(())
    }

    fn get(
        &mut self,
        cache: &mut EmbeddingCache,
        id: u64,
        object: &Object,
        plan: &mut CachePlan,
    ) -> Result<Phase, ExecutorError> {
        // Join before checking the budget. A shared read owns one set of pages
        // and remains live until its last admission leaves.
        for (&op_id, job) in &mut self.jobs {
            if let Job::Get { key, waiters, .. } = job {
                if *key == object.key && !waiters.is_empty() {
                    waiters.insert(id);
                    return Ok(Phase::Reading(op_id));
                }
            }
        }
        if let Some(reason) = self.transfer_limit(object.count) {
            return Ok(Phase::Miss(reason));
        }
        let Some(entry) = cache.reserve(object.bytes, plan) else {
            return Ok(Phase::Miss(Fallback::Capacity));
        };
        let op_id = self.id();
        self.executor.submit_object(
            &Operation::Get {
                op_id,
                keys: object.keys().collect(),
                host_blocks: blocks(&entry)?,
            },
            object.bytes,
        )?;
        self.reads.push(Arc::downgrade(&entry));
        self.jobs.insert(
            op_id,
            Job::Get {
                key: object.key,
                waiters: HashSet::from([id]),
                entry,
            },
        );
        Ok(Phase::Reading(op_id))
    }

    fn stop_waiting(&mut self, id: u64, phase: Phase) -> Result<(), ExecutorError> {
        let cancel = match phase {
            Phase::Query(query) => Arc::into_inner(query),
            Phase::Reading(op_id) => {
                let Some(Job::Get { waiters, .. }) = self.jobs.get_mut(&op_id) else {
                    unreachable!("reader belongs to a pending GET");
                };
                waiters.remove(&id);
                waiters.is_empty().then_some(op_id)
            }
            _ => None,
        };
        // A queued job retires at once. A running native call still owns
        // its credit and pages until the executor reports its completion.
        if let Some(op_id) = cancel {
            self.executor.submit(&[Operation::Cancel { op_id }])?;
        }
        Ok(())
    }

    pub(super) fn detach(&mut self, id: u64) -> Result<Option<Arc<HostEntry>>, ExecutorError> {
        if let Some(lookup) = self.lookups.remove(&id) {
            if let Phase::Ready(entry) = lookup.phase {
                return Ok(Some(entry));
            }
            self.stop_waiting(id, lookup.phase)?;
        }
        Ok(None)
    }
}
