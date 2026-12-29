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

//! Shared disk sub-chunks and the holder's bounded write workers.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use ts_disk::{Direction, Io, Job, Memory};

use crate::peer::{
    geometry::Spans,
    push::{PageWriter, PushError, PushSource, SlotGuard, Slots},
};

/// Logical disk extents are split at this boundary, independent of slice geometry.
pub const PUSH_SUBCHUNK_BYTES: usize = 4 * 1024 * 1024;
const RETENTION: Duration = Duration::from_millis(25);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct ChunkKey {
    pub incarnation: u64,
    pub epoch: u64,
    pub shard: u32,
    pub slot_id: i32,
    pub slot_gen: u64,
    pub index: u64,
}

/// Verifies the original disk bytes before they become eligible for a WRITE.
/// A shard identifies the cache group within this holder rank's staging ring.
pub trait SubchunkVerifier: Send + Sync {
    /// Validate one complete sub-chunk, including a short tail.
    fn verify(
        &self,
        shard: u32,
        slot_id: i32,
        slot_gen: u64,
        subchunk_idx: u64,
        subchunk_offset: u64,
        data: &[u8],
    ) -> Result<(), PushError>;
}

/// Holder-side streaming push counters and current leases.
#[derive(Debug, Default, Clone, Copy)]
pub struct PushStats {
    /// Bytes successfully read by the underlying Disk executor.
    pub physical_disk_read_bytes: u64,
    /// Bytes requested by authorized push windows.
    pub logical_requested_bytes: u64,
    /// Bytes in successful transfer-engine batches.
    pub rdma_written_bytes: u64,
    /// Read leases which reused an in-flight or ready disk sub-chunk.
    pub shared_subchunk_hits: u64,
    /// Distinct sub-chunks with at least one active reader lease.
    pub active_pinned_subchunks: u64,
    /// Raw pushes rejected by this endpoint.
    pub legacy_rejections: u64,
}

#[derive(Default)]
pub(super) struct Counters {
    pub physical: AtomicU64,
    pub logical: AtomicU64,
    pub written: AtomicU64,
    pub hits: AtomicU64,
    pub pinned: AtomicU64,
}

impl Counters {
    pub fn snapshot(&self) -> PushStats {
        PushStats {
            physical_disk_read_bytes: self.physical.load(Relaxed),
            logical_requested_bytes: self.logical.load(Relaxed),
            rdma_written_bytes: self.written.load(Relaxed),
            shared_subchunk_hits: self.hits.load(Relaxed),
            active_pinned_subchunks: self.pinned.load(Relaxed),
            legacy_rejections: 0,
        }
    }
}

pub(super) enum Event {
    Read(usize, bool),
    Write(WriteResult),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WriteResult {
    Complete,
    Stopped,
    Unknown,
}

#[derive(Clone)]
pub(super) struct EventSender {
    sender: mpsc::Sender<Event>,
    slots: Arc<Slots>,
}

impl EventSender {
    pub fn new(sender: mpsc::Sender<Event>, slots: Arc<Slots>) -> Self {
        Self { sender, slots }
    }

    pub fn send(&self, event: Event) {
        let _ = self.sender.send(event);
        self.slots.wake_all();
    }
}

type Waiter = (usize, EventSender);

struct EntryState {
    result: Option<bool>,
    waiters: Vec<(u64, Waiter)>,
    next_waiter: u64,
    readers: usize,
    idle_since: Instant,
}

struct Entry {
    slot: SlotGuard,
    // The disk callback may outlive a cancelled job and the holder.
    ring: Arc<Memory>,
    address: usize,
    state: Mutex<EntryState>,
    uncertain: AtomicBool,
}

impl Entry {
    fn finish(&self, ok: bool) {
        let mut state = self.state.lock();
        state.result = Some(ok);
        for (_, (index, notify)) in state.waiters.drain(..) {
            notify.send(Event::Read(index, ok));
        }
    }
}

struct CallbackSubmitState {
    submitted_ok: bool,
    dropped_uninvoked: Option<Arc<Entry>>,
}

fn quarantine_unretired_read(entry: &Entry) {
    entry.slot.quarantine_permanent();
    entry.uncertain.store(true, Relaxed);
    std::mem::forget(entry.ring.clone());
}

fn fail_unretired_read(cache: &Mutex<CacheState>, key: ChunkKey, entry: Arc<Entry>) {
    quarantine_unretired_read(&entry);
    remove_cached_entry(cache, key, &entry);
    entry.finish(false);
    entry.slot.pool().wake_all();
}

/// Retains `Arc<Entry>` (both its `SlotGuard` and `Arc<Memory>` ring) until the
/// Disk executor runs its completion callback. Only callbacks whose `submit()`
/// returned `Ok` quarantine the slot and retain the ring if dropped uninvoked;
/// a synchronous `Err` from `submit()` drops the closure before any I/O starts.
struct CallbackEntryGuard {
    entry: Option<Arc<Entry>>,
    cache: Arc<Mutex<CacheState>>,
    key: ChunkKey,
    submit: Arc<Mutex<CallbackSubmitState>>,
}

impl CallbackEntryGuard {
    fn new(
        entry: Arc<Entry>,
        cache: Arc<Mutex<CacheState>>,
        key: ChunkKey,
    ) -> (Self, Arc<Mutex<CallbackSubmitState>>) {
        let submit = Arc::new(Mutex::new(CallbackSubmitState {
            submitted_ok: false,
            dropped_uninvoked: None,
        }));
        (
            Self {
                entry: Some(entry),
                cache,
                key,
                submit: submit.clone(),
            },
            submit,
        )
    }

    fn take(&mut self) -> Arc<Entry> {
        self.entry.take().expect("callback entry")
    }
}

impl Drop for CallbackEntryGuard {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            let mut state = self.submit.lock();
            if state.submitted_ok {
                drop(state);
                fail_unretired_read(&self.cache, self.key, entry);
            } else {
                state.dropped_uninvoked = Some(entry);
            }
        }
    }
}

fn remove_cached_entry(cache: &Mutex<CacheState>, key: ChunkKey, entry: &Arc<Entry>) {
    let removed = {
        let mut state = cache.lock();
        if state
            .entries
            .get(&key)
            .is_some_and(|cached| Arc::ptr_eq(cached, entry))
        {
            state.entries.remove(&key)
        } else {
            None
        }
    };
    drop(removed);
}

pub(super) struct ChunkLease {
    waiter_id: u64,
    key: ChunkKey,
    cache: Arc<Mutex<CacheState>>,
    entry: Option<Arc<Entry>>,
    counters: Arc<Counters>,
}

impl ChunkLease {
    pub fn address(&self) -> u64 {
        self.entry.as_ref().unwrap().address as u64
    }

    pub fn fence(&self) {
        let entry = self.entry.as_ref().unwrap();
        entry.uncertain.store(true, Relaxed);
        entry.slot.fence();
        remove_cached_entry(&self.cache, self.key, entry);
    }
}

impl Drop for ChunkLease {
    fn drop(&mut self) {
        let entry = self.entry.take().unwrap();
        let mut state = entry.state.lock();
        state.readers -= 1;
        state.waiters.retain(|(id, _)| *id != self.waiter_id);
        if state.readers == 0 {
            state.idle_since = Instant::now();
            self.counters.pinned.fetch_sub(1, Relaxed);
        }
        let slots = entry.slot.pool();
        drop(state);
        // Concurrent lease drops can release their references out of order.
        drop(entry);
        slots.wake_all();
    }
}

#[derive(Default)]
pub(super) struct ChunkCache {
    cache: Arc<Mutex<CacheState>>,
    pub counters: Arc<Counters>,
    #[cfg(test)]
    pub read_completion_gate: Option<Arc<crate::peer::push::ReadCompletionGate>>,
    #[cfg(test)]
    retention_override_ns: AtomicU64,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<ChunkKey, Arc<Entry>>,
    next_expiry: Option<Instant>,
}

fn retain_entry(entry: &Arc<Entry>, now: Instant, retention: Duration) -> bool {
    Arc::strong_count(entry) != 1 || {
        let state = entry.state.lock();
        state.result == Some(true)
            && !entry.uncertain.load(Relaxed)
            && now.duration_since(state.idle_since) < retention
    }
}

impl ChunkCache {
    fn retention(&self) -> Duration {
        #[cfg(test)]
        {
            let override_ns = self.retention_override_ns.load(Relaxed);
            if override_ns > 0 {
                return Duration::from_nanos(override_ns);
            }
        }
        RETENTION
    }

    #[cfg(test)]
    pub fn set_retention(&self, retention: Duration) {
        self.retention_override_ns
            .store(retention.as_nanos().min(u64::MAX as u128) as u64, Relaxed);
    }

    pub fn acquire(
        &self,
        slots: &Arc<Slots>,
        source: &PushSource,
        key: ChunkKey,
        file_offset: u64,
        length: usize,
        waiter: Waiter,
    ) -> Option<ChunkLease> {
        let retention = self.retention();
        let mut cache = self.cache.lock();
        let entries = &mut cache.entries;
        let now = Instant::now();
        if entries.get(&key).is_some_and(|entry| {
            entry.uncertain.load(Relaxed) || !retain_entry(entry, now, retention)
        }) {
            entries.remove(&key);
        }
        let (entry, read) = if let Some(entry) = entries.get(&key) {
            self.counters.hits.fetch_add(1, Relaxed);
            (entry.clone(), false)
        } else {
            let mut slot = slots.try_take();
            while slot.is_none() {
                let oldest = entries
                    .iter()
                    .filter(|(_, entry)| Arc::strong_count(entry) == 1)
                    .min_by_key(|(_, entry)| entry.state.lock().idle_since)
                    .map(|(key, _)| *key)?;
                entries.remove(&oldest);
                slot = slots.try_take();
            }
            let slot = slot?;
            let address = source
                .ring
                .address()
                .checked_add(slot.index().checked_mul(source.slot_bytes)?)?;
            let entry = Arc::new(Entry {
                slot,
                ring: source.ring.clone(),
                address,
                state: Mutex::new(EntryState {
                    result: None,
                    waiters: Vec::new(),
                    next_waiter: 0,
                    readers: 0,
                    idle_since: now,
                }),
                uncertain: AtomicBool::new(false),
            });
            entries.insert(key, entry.clone());
            (entry, true)
        };
        let waiter_id = {
            let mut state = entry.state.lock();
            state.next_waiter += 1;
            let waiter_id = state.next_waiter;
            if state.readers == 0 {
                self.counters.pinned.fetch_add(1, Relaxed);
            }
            state.readers += 1;
            if let Some(ok) = state.result {
                waiter.1.send(Event::Read(waiter.0, ok));
            } else {
                state.waiters.push((waiter_id, waiter));
            }
            waiter_id
        };
        drop(cache);
        if read {
            let io = Io {
                file_offset,
                address: entry.address,
                len: length,
            };
            let (mut callback_guard, submit_state) =
                CallbackEntryGuard::new(entry.clone(), self.cache.clone(), key);
            let cache = self.cache.clone();
            let counters = self.counters.clone();
            let verifier = source.verifier.clone();
            let slots = slots.clone();
            #[cfg(test)]
            let gate = self.read_completion_gate.clone();
            let submitted = source.executor.submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![io],
                },
                move |report| {
                    #[cfg(test)]
                    if let Some(gate) = gate {
                        let _ = gate.entered_callback.send(());
                        let _ = gate.resume.lock().recv_timeout(Duration::from_secs(5));
                    }
                    let pending = callback_guard.take();
                    let ok = match report.outcome {
                        Ok(()) => {
                            counters.physical.fetch_add(length as u64, Relaxed);
                            verifier.as_ref().is_none_or(|verifier| {
                                verify_subchunk(verifier.as_ref(), key, &pending, length)
                            })
                        }
                        Err(_) => false,
                    };
                    if !ok {
                        remove_cached_entry(&cache, key, &pending);
                    }
                    pending.finish(ok);
                    drop(pending);
                    slots.wake_all();
                },
            );
            match submitted {
                Ok(_) => {
                    let uninvoked = {
                        let mut state = submit_state.lock();
                        state.submitted_ok = true;
                        state.dropped_uninvoked.take()
                    };
                    if let Some(pending) = uninvoked {
                        fail_unretired_read(&self.cache, key, pending);
                    }
                    #[cfg(test)]
                    if let Some(gate) = &self.read_completion_gate {
                        let _ = gate.registered.send(());
                    }
                }
                Err(_) => {
                    // `submit` dropped the closure synchronously without queuing I/O;
                    // release the stashed entry cleanly without quarantining or leaking.
                    let uninvoked = submit_state.lock().dropped_uninvoked.take();
                    drop(uninvoked);
                    remove_cached_entry(&self.cache, key, &entry);
                    entry.finish(false);
                }
            }
        }
        Some(ChunkLease {
            waiter_id,
            key,
            cache: self.cache.clone(),
            entry: Some(entry),
            counters: self.counters.clone(),
        })
    }

    pub fn invalidate_slots(&self, incarnation: u64, epoch: u64, slots: &HashMap<(u32, i32), u64>) {
        if slots.is_empty() {
            return;
        }
        self.cache.lock().entries.retain(|k, _| {
            k.incarnation != incarnation
                || k.epoch != epoch
                || slots
                    .get(&(k.shard, k.slot_id))
                    .is_none_or(|&generation| generation != k.slot_gen)
        });
    }

    pub fn expire_idle(&self) {
        let now = Instant::now();
        let retention = self.retention();
        let mut cache = self.cache.lock();
        if cache.next_expiry.is_none_or(|deadline| now >= deadline) {
            cache
                .entries
                .retain(|_, entry| retain_entry(entry, now, retention));
            cache.next_expiry = Some(now + retention);
        }
    }

    pub fn clear(&self) {
        self.cache.lock().entries.clear();
    }

    pub fn evict_uncertain(&self) {
        self.cache
            .lock()
            .entries
            .retain(|_, entry| !entry.uncertain.load(Relaxed) || Arc::strong_count(entry) > 1);
    }

    #[cfg(test)]
    pub fn evict_idle(&self) {
        self.cache
            .lock()
            .entries
            .retain(|_, e| Arc::strong_count(e) != 1);
    }
}

fn verify_subchunk(
    verifier: &dyn SubchunkVerifier,
    key: ChunkKey,
    entry: &Entry,
    length: usize,
) -> bool {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut bytes = vec![0; length];
        entry
            .ring
            .read_at(entry.address - entry.ring.address(), &mut bytes);
        verifier.verify(
            key.shard,
            key.slot_id,
            key.slot_gen,
            key.index,
            key.index * PUSH_SUBCHUNK_BYTES as u64,
            &bytes,
        )
    }));
    match result {
        Ok(Ok(())) => true,
        Ok(Err(error)) => {
            tracing::warn!(%error, ?key, "peer disk sub-chunk seal failed");
            false
        }
        Err(_) => {
            tracing::error!(?key, "peer disk sub-chunk verifier panicked");
            false
        }
    }
}

type WriteTask = (Instant, Box<dyn FnOnce() + Send>);

#[derive(Clone, Copy)]
struct ActiveWrite {
    started: Instant,
    deadline: Instant,
}

struct ActiveWriteGuard {
    active: Arc<Mutex<Vec<Option<ActiveWrite>>>>,
    index: usize,
}

impl ActiveWriteGuard {
    fn enter(
        active: Arc<Mutex<Vec<Option<ActiveWrite>>>>,
        index: usize,
        deadline: Instant,
    ) -> Self {
        active.lock()[index] = Some(ActiveWrite {
            started: Instant::now(),
            deadline,
        });
        Self { active, index }
    }
}

impl Drop for ActiveWriteGuard {
    fn drop(&mut self) {
        self.active.lock()[self.index] = None;
    }
}

pub(super) struct Writes {
    queue: Option<mpsc::Sender<WriteTask>>,
    workers: Vec<thread::JoinHandle<()>>,
    active: Arc<Mutex<Vec<Option<ActiveWrite>>>>,
}

impl Writes {
    pub fn start(count: usize) -> std::io::Result<Self> {
        let (queue, receiver) = mpsc::channel::<WriteTask>();
        let receiver = Arc::new(Mutex::new(receiver));
        let active = Arc::new(Mutex::new(vec![None; count]));
        let mut writes = Self {
            queue: Some(queue),
            workers: Vec::with_capacity(count),
            active: active.clone(),
        };
        for index in 0..count {
            let receiver = receiver.clone();
            let active = active.clone();
            writes.workers.push(
                thread::Builder::new()
                    .name(format!("ts-peer-write-{index}"))
                    .spawn(move || loop {
                        let task = receiver.lock().recv();
                        match task {
                            Ok((deadline, task)) => {
                                let _active =
                                    ActiveWriteGuard::enter(active.clone(), index, deadline);
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                                    .is_err()
                                {
                                    tracing::error!("peer write task panicked");
                                }
                            }
                            Err(_) => break,
                        }
                    })?,
            );
        }
        Ok(writes)
    }

    pub fn submit(&self, deadline: Instant, task: impl FnOnce() + Send + 'static) {
        // The executor owns all write workers until every push job drains.
        let _ = self
            .queue
            .as_ref()
            .expect("live write queue")
            .send((deadline, Box::new(task)));
    }

    /// Whether at least one WRITE worker is either idle or executing a write
    /// that has not exceeded its job deadline or per-write timeout.
    pub fn has_progressing_worker_at(&self, now: Instant, timeout: Duration) -> bool {
        self.active.lock().iter().any(|slot| match slot {
            None => true,
            Some(write) => {
                now < write.deadline && now.saturating_duration_since(write.started) < timeout
            }
        })
    }

    pub fn shutdown(&mut self, deadline: Instant) -> bool {
        self.queue.take();
        let mut clean = true;
        for worker in self.workers.drain(..) {
            clean &= super::join_before(worker, deadline);
        }
        clean
    }
}

impl Drop for Writes {
    fn drop(&mut self) {
        self.shutdown(Instant::now() + super::SHUTDOWN_BUDGET);
    }
}

pub(super) fn write(
    writer: &dyn PageWriter,
    session: &str,
    spans: &Spans,
    lease: &ChunkLease,
) -> WriteResult {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        writer.write_with_retirement(session, spans)
    })) {
        Ok(Ok(())) => WriteResult::Complete,
        Ok(Err(error)) if error.retired => {
            tracing::warn!(reason = %error.reason, "peer WRITE failed and drained");
            WriteResult::Stopped
        }
        result => {
            lease.fence();
            if let Ok(Err(error)) = result {
                tracing::warn!(reason = %error.reason, "peer WRITE retirement unknown");
            }
            WriteResult::Unknown
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unretired_callback_drop_evicts_entry_and_wakes_waiters_with_failure() {
        let slots = Slots::new(1, 1, vec![0], Duration::from_secs(10));
        let ring = Arc::new(Memory::map(4096).unwrap());
        let cache: Arc<Mutex<CacheState>> = Arc::default();
        let key = ChunkKey {
            incarnation: 1,
            epoch: 2,
            shard: 0,
            slot_id: 1,
            slot_gen: 7,
            index: 0,
        };
        let (tx, rx) = mpsc::channel();
        let sender = EventSender::new(tx, slots.clone());
        let slot = slots.try_take().unwrap();
        let entry = Arc::new(Entry {
            slot,
            ring: ring.clone(),
            address: ring.address(),
            state: Mutex::new(EntryState {
                result: None,
                waiters: vec![(1, (42, sender))],
                next_waiter: 1,
                readers: 1,
                idle_since: Instant::now(),
            }),
            uncertain: AtomicBool::new(false),
        });
        cache.lock().entries.insert(key, entry.clone());
        let (guard, submit_state) = CallbackEntryGuard::new(entry.clone(), cache.clone(), key);
        submit_state.lock().submitted_ok = true;
        // Simulate executor dropping the submitted callback without invoking it.
        drop(guard);

        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(1)),
            Ok(Event::Read(42, false))
        ));
        assert!(!cache.lock().entries.contains_key(&key));
        assert!(entry.uncertain.load(Relaxed));
        drop(entry);
        // The slot stays permanently quarantined.
        assert_eq!(slots.free_count(), 0);
    }

    #[test]
    fn writes_tracks_overdue_workers_independently_of_return() {
        let empty = Writes::start(0).unwrap();
        assert!(!empty.has_progressing_worker_at(Instant::now(), Duration::from_secs(1)));

        let mut writes = Writes::start(2).unwrap();
        assert!(writes.has_progressing_worker_at(Instant::now(), Duration::from_secs(1)));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release1_tx, release1_rx) = mpsc::channel();
        let (release2_tx, release2_rx) = mpsc::channel();
        let now = Instant::now();
        let long_deadline = now + Duration::from_secs(60);

        let e1 = entered_tx.clone();
        writes.submit(long_deadline, move || {
            let _ = e1.send(());
            let _ = release1_rx.recv();
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        // One worker is still idle, so the pool can still make progress even past timeout.
        assert!(writes.has_progressing_worker_at(
            Instant::now() + Duration::from_secs(120),
            Duration::from_secs(1),
        ));

        writes.submit(now + Duration::from_millis(50), move || {
            let _ = entered_tx.send(());
            let _ = release2_rx.recv();
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Both workers blocked: still progressing before timeout and before both deadlines.
        assert!(writes.has_progressing_worker_at(now, Duration::from_secs(10)));
        // Past the 1s timeout for both workers -> no progressing worker.
        assert!(!writes.has_progressing_worker_at(
            Instant::now() + Duration::from_secs(2),
            Duration::from_secs(1),
        ));
        // Even with a huge timeout, once both deadlines elapse -> no progressing worker.
        assert!(!writes.has_progressing_worker_at(
            long_deadline + Duration::from_millis(1),
            Duration::from_secs(3600),
        ));

        // Release both workers and verify clean recovery & shutdown.
        let _ = release1_tx.send(());
        let _ = release2_tx.send(());
        assert!(writes.shutdown(Instant::now() + Duration::from_secs(5)));
    }
}
