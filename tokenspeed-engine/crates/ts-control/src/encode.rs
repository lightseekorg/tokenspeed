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

//! An EPD encode node's loop, which an encode rank's host runs in place of
//! the language model's scheduling loop.
//!
//! The encode node embeds each request's one item with the vision tower and
//! ships the embedding to the prefill ranks waiting for it under the item's
//! room ([`EmbeddingSender`]). Each round the attention-TP group's first
//! rank relays the frontend's requests to the others, in one exchange that
//! also agrees on the send slots every rank has free, so every rank forms
//! the same vision-tower batches (the tower is TP-sharded); each rank then
//! sends to its own block of prefill ranks.
//!
//! Each round intersects cache hits for ready rooms. Only items selected
//! for a send slot acquire their embeddings. A queued item keeps its pixels
//! and is probed again because an intervening batch may change residency.
//! Every rank charges the same misses against the tower budgets.
//!
//! An item without a prefill destination could hold the send slot needed
//! to free its receive slot. It waits until all destinations are ready.
//! A cancelled or expired room returns its admission to the data plane.
//! The data plane copies each selected item's rows into its leased slot.
//! The sender takes the rows after copy completion and returns the slot
//! when the room concludes, independently on each rank.

mod cache;
mod inputs;
mod storage;

pub use storage::{EmbeddingStorage, StorageConfig, StorageTransfer};
use storage::{Fallback, Object, Vote};

pub use cache::CachePlan;
use cache::EmbeddingCache;
use inputs::{Incoming, InputBudget, Message, Refusal};
pub use inputs::{InputLease, InputLimits};

use std::{
    collections::{HashMap, HashSet, VecDeque},
    num::NonZeroU64,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use ts_collective::{Group, Mesh};
use ts_pd::{EmbeddingChunk, EmbeddingSender, Readiness};

use crate::{
    codec::{Reader, Writer},
    event_loop::DataPlaneError,
};

/// How long the first rank waits for a request while no rank has work.
const IDLE_WAIT: Duration = Duration::from_millis(50);

/// How long it waits while work is in flight but the last round moved
/// nothing.
const BUSY_WAIT: Duration = Duration::from_millis(1);

/// One item's rows, copied into its send slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedRows {
    /// The image's rows.
    pub rows: i64,
    /// Elements per row.
    pub hidden: i64,
    /// The rows' dtype (`str(torch.dtype)`).
    pub dtype: String,
    /// The rows' bytes.
    pub nbytes: u64,
    /// Elements per deepstack row; 0 without deepstack.
    pub deepstack_width: i64,
    /// The deepstack rows' bytes.
    pub deepstack_nbytes: u64,
}

/// An encode rank's device side. TP ranks run the same tower batches
/// but may move different embeddings between cache tiers.
pub trait EncodeDataPlane {
    /// Take encode requests (each one's wire frames, under its admission
    /// number). Report inputs already embedded by the data plane. With a
    /// native cache all inputs keep their pixels until dispatch.
    fn admit(&mut self, requests: &[(u64, Vec<Bytes>)]) -> Result<Vec<bool>, DataPlaneError>;

    /// Apply a change to the rank's device tensors and Host pages in queue order.
    fn apply_cache(&mut self, _plan: CachePlan) -> Result<(), DataPlaneError> {
        Err(DataPlaneError(
            "the encode data plane has no embedding storage".into(),
        ))
    }

    /// Apply a placement that must fence Host accesses for storage workers.
    fn apply_storage(
        &mut self,
        _plan: CachePlan,
        _transfer: StorageTransfer,
    ) -> Result<(), DataPlaneError> {
        Err(DataPlaneError(
            "the encode data plane has no shared storage".into(),
        ))
    }

    /// Completed Host page transfers, in copy stream order.
    fn completed_copies(&mut self) -> Result<Vec<u64>, DataPlaneError> {
        Err(DataPlaneError(
            "encoder storage requires cache fences".into(),
        ))
    }

    /// Embed these admitted items in one vision-tower forward (those the
    /// cache held skip it) and copy each one's rows into its send slot:
    /// `(admission, slot)` each.
    fn encode(&mut self, batch: &[(u64, usize)]) -> Result<(), DataPlaneError>;

    /// Forget admitted requests that will not be encoded.
    fn release(&mut self, admissions: &[u64]) -> Result<(), DataPlaneError>;

    /// Return input capacity after all earlier encode and release operations
    /// have returned. Asynchronous planes must enqueue these leases in order.
    fn retire_inputs(&mut self, leases: Vec<InputLease>) -> Result<(), DataPlaneError> {
        drop(leases);
        Ok(())
    }

    /// The encoded items whose rows reached their slots since the last
    /// call: each one's rows, or why it failed.
    #[allow(clippy::type_complexity)]
    fn encoded(&mut self) -> Result<Vec<(u64, Result<EncodedRows, String>)>, DataPlaneError>;

    /// Read the completed HTTP RVQ send slot into owned host bytes.
    fn rvq_bytes(&mut self, _slot: usize, _nbytes: usize) -> Result<Bytes, DataPlaneError> {
        Err(DataPlaneError(
            "the encode data plane does not expose HTTP RVQ bytes".into(),
        ))
    }
}

/// Where the first rank takes the frontend's requests from.
pub trait Intake {
    /// The messages that arrived, each as its frames, waiting up to `wait`
    /// for the first.
    fn receive(&mut self, wait: Duration) -> Vec<Vec<Bytes>>;

    /// Stop receiving and discard inputs still waiting for handoff.
    fn shutdown(&mut self, _discard: &mut dyn FnMut(Vec<Bytes>)) {}

    /// Acknowledge tracked inputs after every rank has released the pixels.
    fn inputs_released(&mut self, _tickets: Vec<u64>) -> Result<(), DataPlaneError> {
        Err(DataPlaneError(
            "intake does not support tracked inputs".into(),
        ))
    }
}

/// The send ring: device buffers of equal slots the transfer engine reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ring {
    /// Its slots.
    pub slots: usize,
    /// A slot's bytes for an item's rows.
    pub slot_bytes: u64,
    /// The rows' buffer.
    pub base: u64,
    /// A slot's bytes for an item's deepstack rows; 0 without deepstack.
    pub deepstack_slot_bytes: u64,
    /// The deepstack rows' buffer; 0 without deepstack.
    pub deepstack_base: u64,
}

/// What an encode rank's loop runs with.
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    /// The most item rows (vision tokens) a forward embeds; one larger item
    /// still runs alone.
    pub max_batch_tokens: i64,
    /// The most items a forward embeds.
    pub max_batch_items: usize,
    /// The send ring.
    pub ring: Ring,
}

/// A failure that ends an encode rank's loop.
#[derive(Debug, thiserror::Error)]
pub enum EncodeError {
    /// The data plane failed.
    #[error(transparent)]
    DataPlane(#[from] DataPlaneError),
    /// The ranks could not exchange the round.
    #[error(transparent)]
    Collective(#[from] ts_collective::Error),
    /// A rank's part of the round did not decode.
    #[error("an encode round's exchange is cut short")]
    Exchange,
}

impl From<ts_l3::ExecutorError> for EncodeError {
    fn from(error: ts_l3::ExecutorError) -> Self {
        Self::DataPlane(DataPlaneError(format!("encoder L3: {error}")))
    }
}

/// One admitted request, until its rows go to the sender.
#[derive(Debug)]
struct Admitted {
    input: InputLease,
    key: Option<u64>,
    object: Option<Object>,
    /// The data plane already holds the embedding, either at intake or
    /// through a cache hit committed at dispatch.
    cached: bool,
    room: u64,
    /// Its item's rows, the batch budget's unit.
    rows: i64,
    /// Another request held its room when it arrived: it is embedded like
    /// any other (batches are the same on every rank), but not sent.
    duplicate: bool,
    received_at: Instant,
    queued_at: Instant,
    started: Option<Instant>,
}

// The local vote takes the minimum: a miss on any rank wins, then a Host
// hit on any rank. Only storage resolution can produce the last two outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CacheDecision {
    Miss,
    Host,
    Device,
    Shared,
    Fallback(Fallback),
}

impl CacheDecision {
    fn hit(self) -> bool {
        matches!(self, Self::Device | Self::Host | Self::Shared)
    }
}

/// The round as every rank agrees on it.
#[derive(Debug)]
struct Round {
    available: InputLimits,
    stop: bool,
    messages: Vec<Message>,
    /// The send slots free on every rank.
    free: usize,
    /// Some rank has work in flight.
    busy: bool,
    /// Ready admissions and whether every rank has their embedding this round.
    ready: HashMap<u64, CacheDecision>,
    /// The queued admissions some rank can no longer write: its room timed
    /// out waiting for the prefill ranks, they cancelled it, or it already
    /// concluded and was reclaimed. Every rank drops them, so the queues stay
    /// the same on every rank.
    dropped: HashSet<u64>,
    now: u64,
    votes: HashMap<u64, Vote>,
}

/// An encode rank's loop.
pub struct EncodeLoop<D: EncodeDataPlane, S: EmbeddingSender> {
    config: EncodeConfig,
    data_plane: D,
    sender: S,
    /// The frontend's requests, on the group's first rank.
    intake: Option<Box<dyn Intake + Send>>,
    mesh: Mesh,
    /// The attention-TP group.
    group: Group,
    inputs: InputBudget,
    next_admission: u64,
    /// On the intake rank, how many leases still hold each tracked input.
    outstanding: HashMap<u64, usize>,
    requests: HashMap<u64, Admitted>,
    cache: EmbeddingCache,
    storage: Option<EmbeddingStorage>,
    /// Both hits and misses keep admission order until their destinations are ready.
    queued: VecDeque<u64>,
    /// Free send slots, the lowest last.
    free: Vec<usize>,
    /// The slot each item in flight holds, by admission.
    leased: HashMap<u64, usize>,
    /// The admission whose rows a room's send reads.
    sending: HashMap<u64, u64>,
    /// Items handed to the data plane whose rows have not come back.
    encoding: usize,
    /// What the first rank waits for a request before the next round.
    wait: Duration,
    metrics: Option<Arc<ts_metrics::EncoderMetrics>>,
    last_snapshot: Option<(Instant, (usize, usize, usize), InputLimits)>,
}

impl<D: EncodeDataPlane, S: EmbeddingSender> EncodeLoop<D, S> {
    /// A loop over the attention-TP `group`; `intake` on its first rank.
    pub fn new(
        config: EncodeConfig,
        data_plane: D,
        sender: S,
        intake: Option<Box<dyn Intake + Send>>,
        mesh: Mesh,
        group: Group,
    ) -> Self {
        let free = (0..config.ring.slots).rev().collect();
        Self {
            config,
            data_plane,
            sender,
            intake,
            mesh,
            group,
            inputs: InputBudget::new(InputLimits::default()),
            next_admission: 0,
            outstanding: HashMap::new(),
            requests: HashMap::new(),
            storage: None,
            cache: EmbeddingCache::new(0, 0, NonZeroU64::MIN),
            queued: VecDeque::new(),
            free,
            leased: HashMap::new(),
            sending: HashMap::new(),
            encoding: 0,
            wait: IDLE_WAIT,
            metrics: None,
            last_snapshot: None,
        }
    }

    /// Bound the pending media on each rank of this encoder.
    pub fn with_input_limits(mut self, limits: InputLimits) -> Self {
        self.inputs = InputBudget::new(limits);
        self
    }

    /// Match this rank's device byte budget and the allocated Host arena.
    pub fn with_embedding_cache(
        mut self,
        device_bytes: u64,
        host_pages: usize,
        page_bytes: NonZeroU64,
    ) -> Self {
        self.cache = EmbeddingCache::new(device_bytes, host_pages, page_bytes);
        self.cache.shared = self.storage.is_some();
        self
    }

    /// Attach shared storage to the rank's configured Host arena.
    pub fn with_storage(mut self, storage: EmbeddingStorage) -> Self {
        self.cache.shared = true;
        self.storage = Some(storage);
        self
    }

    /// Enable logical metrics on the first attention-TP rank.
    pub fn with_metrics(mut self, metrics: Option<Arc<ts_metrics::EncoderMetrics>>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Serve until `stop` is set on the group's first rank.
    pub fn run(&mut self, stop: &AtomicBool) -> Result<(), EncodeError> {
        loop {
            let received = match self.intake.as_mut() {
                Some(intake) => intake.receive(self.wait),
                None => Vec::new(),
            };
            if !self.step(stop.load(Ordering::Relaxed), received)? {
                return Ok(());
            }
        }
    }

    /// Stop the forward and sender threads before closing the registered
    /// storage arena and exporting final executor counters.
    pub fn shutdown(mut self) {
        let storage = self.storage.take();
        drop(self);
        if let Some(storage) = storage {
            storage.shutdown();
        }
    }

    fn step(&mut self, stop: bool, received: Vec<Vec<Bytes>>) -> Result<bool, EncodeError> {
        if let Some(storage) = &mut self.storage {
            let copies = if storage.has_copies() {
                self.data_plane.completed_copies()?
            } else {
                Vec::new()
            };
            storage.poll(copies)?;
        }
        let mut round = self.exchange(stop, received)?;
        if round.stop {
            self.discard_unadmitted(round.messages);
            return Ok(false);
        }
        let mut moved = !round.messages.is_empty();
        self.admit(round.messages, round.available)?;
        moved |= self.drop_queued(&round.dropped, S::timed_out)?;
        let (reads, queries) = match &mut self.storage {
            Some(storage) => storage.resolve(
                round.now,
                &round.votes,
                &mut round.ready,
                &self.queued,
                &self.requests,
                self.metrics.as_deref(),
            )?,
            None => Default::default(),
        };
        moved |= self.batch(round.free, &round.ready)?;
        if let Some(storage) = &mut self.storage {
            let mut plan = CachePlan::default();
            for id in reads {
                let object = self.requests[&id].object.as_ref().expect("L3 read");
                storage.read(&mut self.cache, id, object, &mut plan)?;
                moved = true;
            }
            moved |= !queries.is_empty();
            storage.query_misses(queries, &self.requests)?;
            if !plan.discard.is_empty() {
                self.data_plane.apply_cache(plan)?;
            }
        }
        moved |= self.hand_over()?;
        moved |= self.reclaim();
        self.record_snapshot();
        self.wait = if !round.busy && !self.busy() {
            IDLE_WAIT
        } else if moved {
            Duration::ZERO
        } else if let Some(deadline) = self
            .storage
            .as_ref()
            .and_then(EmbeddingStorage::lookup_deadline)
        {
            // Storage cannot wake the frontend channel. Keep the final
            // busy-wait interval for polling the query and GET across TP.
            let remaining = Duration::from_micros(deadline.saturating_sub(round.now));
            BUSY_WAIT.min(remaining.saturating_sub(BUSY_WAIT))
        } else {
            BUSY_WAIT
        };
        Ok(true)
    }

    fn discard_unadmitted(&mut self, messages: Vec<Message>) {
        let Some(intake) = &mut self.intake else {
            return;
        };
        // Drain the socket before unlinking. Reclaiming GiBs of tmpfs
        // pages can take longer than the transport's shutdown grace period.
        let mut segments = Vec::new();
        let mut collect = |message| {
            if let Message::Input(input) = message {
                segments.extend(input.segments);
            }
        };
        intake.shutdown(&mut |frames| collect(self.inputs.receive(frames)));
        messages.into_iter().for_each(collect);
        for segment in segments {
            // A retry can still refer to pixels held by the forward thread.
            self.inputs.discard(segment);
        }
    }

    fn record_snapshot(&mut self) {
        if let Some(storage) = &mut self.storage {
            storage.record_io();
        }
        let Some(metrics) = &self.metrics else {
            return;
        };
        let state = (self.queued.len(), self.encoding, self.sending.len());
        let inputs = self.inputs.used();
        if self.last_snapshot.is_some_and(|(at, previous, usage)| {
            previous == state && usage == inputs && at.elapsed() < Duration::from_secs(1)
        }) {
            return;
        }
        metrics.pending_inputs(inputs.items, inputs.bytes);
        self.last_snapshot = Some((Instant::now(), state, inputs));
        let oldest = self.queued.front().map_or(0.0, |id| {
            self.requests[id].queued_at.elapsed().as_secs_f64()
        });
        metrics.snapshot(state.0, state.1, state.2, oldest);
    }

    /// This rank has work in flight.
    fn busy(&self) -> bool {
        !self.requests.is_empty()
            || self.encoding > 0
            || !self.leased.is_empty()
            || !self.outstanding.is_empty()
            || self.storage.as_ref().is_some_and(EmbeddingStorage::busy)
    }

    fn acknowledge(&mut self, tickets: Vec<u64>) -> Result<(), EncodeError> {
        if !tickets.is_empty() {
            self.intake
                .as_mut()
                .ok_or(EncodeError::Exchange)?
                .inputs_released(tickets)?;
        }
        Ok(())
    }

    /// Agree on the round: the first rank's messages and stop request, the
    /// slots free everywhere, the queued admissions ready everywhere and the
    /// ones that can no longer be written somewhere, and whether any rank is
    /// busy. An admission joins either set in the round after it arrives.
    fn exchange(&mut self, stop: bool, received: Vec<Vec<Bytes>>) -> Result<Round, EncodeError> {
        let (free, busy) = (self.free.len(), self.busy());
        let (ready, dropped) = self.hand_over_states();
        let released = self.inputs.released();
        let now = self.storage.as_ref().map_or(0, |storage| storage.now);
        let votes = self
            .storage
            .as_ref()
            .map(|storage| ready.keys().map(|&id| (id, storage.vote(id))).collect())
            .unwrap_or_default();
        // Filter repeated tickets on the intake rank before relay. The
        // original admission still owns both its room and its receipt.
        let mut seen = HashSet::new();
        let mut messages = Vec::with_capacity(received.len());
        for frames in received {
            let message = self.inputs.receive(frames);
            if let Message::Input(input) = &message {
                if let Some(ticket) = input.ticket {
                    if self.outstanding.contains_key(&ticket) || !seen.insert(ticket) {
                        tracing::warn!(ticket, "ignoring a repeated encoder ticket");
                        continue;
                    }
                }
            }
            messages.push(message);
        }
        if self.group.size() == 1 {
            for ticket in &released {
                self.outstanding.remove(ticket);
            }
            self.acknowledge(released)?;
            return Ok(Round {
                available: self.inputs.available(),
                stop,
                messages,
                free,
                busy,
                ready,
                dropped,
                now,
                votes,
            });
        }
        let available = self.inputs.available();
        let mut part = Writer::new();
        part.flag(busy);
        if self.storage.is_some() {
            part.u64(now);
        }
        part.count(free);
        part.count(available.items);
        part.u64(available.bytes);
        part.count(released.len());
        for ticket in released {
            part.u64(ticket);
        }
        // `ready` is bounded by outstanding asks (each implies a leased
        // receive slot on the asking ranks) plus retries of a room that is
        // already ready; a waiting duplicate stays out, and a terminal one
        // rides the dropped set only in the round it is dropped. Neither set
        // tracks the waiting queue.
        part.count(ready.len());
        for (&admission, &hit) in &ready {
            part.count(usize::try_from(admission).map_err(|_| EncodeError::Exchange)?);
            part.flag(self.requests[&admission].cached);
            part.u8(match hit {
                CacheDecision::Miss => 0,
                CacheDecision::Host => 1,
                CacheDecision::Device => 2,
                _ => unreachable!("only local hits are exchanged"),
            });
            if self.storage.is_some() {
                part.u8(votes[&admission].code());
            }
        }
        part.count(dropped.len());
        for admission in &dropped {
            part.count(usize::try_from(*admission).map_err(|_| EncodeError::Exchange)?);
        }
        if self.group.index() == 0 {
            part.flag(stop);
            part.count(messages.len());
            for message in &messages {
                let input = match message {
                    Message::Withdraw(ticket) => {
                        part.flag(true);
                        part.u64(*ticket);
                        continue;
                    }
                    Message::Input(input) => input,
                    Message::Overloaded(_) => unreachable!("only relay peers receive refusals"),
                };
                part.flag(false);
                let refused = input.overloaded_room(available);
                part.flag(refused.is_some());
                if let Some(room) = refused {
                    part.u64(room);
                    continue;
                }
                part.flag(input.ticket.is_some());
                if let Some(ticket) = input.ticket {
                    part.u64(ticket);
                }
                part.flag(input.bytes.is_some());
                if let Some(bytes) = input.bytes {
                    part.u64(bytes);
                }
                part.count(input.frames.len());
                for frame in &input.frames {
                    part.bytes(frame);
                }
            }
        }
        // Even without requests intake waits at most IDLE_WAIT. Every rank
        // must join this rendezvous, so the configured budget also applies here.
        let parts = self.mesh.all_gather(&self.group, &part.finish())?;
        let mut round = Round {
            available,
            stop,
            messages,
            free,
            busy: false,
            ready,
            dropped: HashSet::new(),
            now,
            votes,
        };
        let mut retired = Vec::new();
        for (member, part) in parts.iter().enumerate() {
            let mut reader = Reader::new(part);
            round.busy |= reader.flag().ok_or(EncodeError::Exchange)?;
            if self.storage.is_some() {
                let time = reader.u64().ok_or(EncodeError::Exchange)?;
                if member == 0 {
                    round.now = time;
                }
            }
            round.free = round.free.min(reader.count().ok_or(EncodeError::Exchange)?);
            round.available.intersect(InputLimits {
                items: reader.count().ok_or(EncodeError::Exchange)?,
                bytes: reader.u64().ok_or(EncodeError::Exchange)?,
            });
            for _ in 0..reader.count().ok_or(EncodeError::Exchange)? {
                let ticket = reader.u64().ok_or(EncodeError::Exchange)?;
                if self.group.index() == 0 {
                    let left = self
                        .outstanding
                        .get_mut(&ticket)
                        .ok_or(EncodeError::Exchange)?;
                    *left -= 1;
                    if *left == 0 {
                        self.outstanding.remove(&ticket);
                        retired.push(ticket);
                    }
                }
            }
            let count = reader.count().ok_or(EncodeError::Exchange)?;
            let mut theirs = HashMap::with_capacity(count);
            for _ in 0..count {
                let admission = u64::try_from(reader.count().ok_or(EncodeError::Exchange)?)
                    .map_err(|_| EncodeError::Exchange)?;
                let item = self.requests.get(&admission).ok_or(EncodeError::Exchange)?;
                // A plane with pre-encoded inputs has already released
                // the pixels, so a mismatch must fail on every rank.
                if reader.flag().ok_or(EncodeError::Exchange)? != item.cached {
                    return Err(DataPlaneError(
                        "inconsistent pre-encoded inputs across TP ranks".into(),
                    )
                    .into());
                }
                let local = match reader.u8() {
                    Some(0) => CacheDecision::Miss,
                    Some(1) => CacheDecision::Host,
                    Some(2) => CacheDecision::Device,
                    _ => return Err(EncodeError::Exchange),
                };
                theirs.insert(admission, local);
                if self.storage.is_some() {
                    let peer = reader
                        .u8()
                        .and_then(Vote::decode)
                        .ok_or(EncodeError::Exchange)?;
                    if let Some(vote) = round.votes.get_mut(&admission) {
                        *vote = (*vote).max(peer);
                    }
                }
            }
            round.ready.retain(|admission, hit| {
                let Some(&peer_hit) = theirs.get(admission) else {
                    return false;
                };
                *hit = (*hit).min(peer_hit);
                true
            });
            let count = reader.count().ok_or(EncodeError::Exchange)?;
            for _ in 0..count {
                let admission = u64::try_from(reader.count().ok_or(EncodeError::Exchange)?)
                    .map_err(|_| EncodeError::Exchange)?;
                // A room one rank can no longer write is dropped on every
                // rank: the item can no longer be written everywhere, and
                // every rank must drop its admission so the queues stay the
                // same.
                round.dropped.insert(admission);
            }
            if member == 0 {
                // The intake rank already holds these decoded inputs.
                if self.group.index() == 0 {
                    continue;
                }
                round.stop = reader.flag().ok_or(EncodeError::Exchange)?;
                let count = reader.count().ok_or(EncodeError::Exchange)?;
                for _ in 0..count {
                    if reader.flag().ok_or(EncodeError::Exchange)? {
                        round.messages.push(Message::Withdraw(
                            reader.u64().ok_or(EncodeError::Exchange)?,
                        ));
                        continue;
                    }
                    if reader.flag().ok_or(EncodeError::Exchange)? {
                        round.messages.push(Message::Overloaded(
                            reader.u64().ok_or(EncodeError::Exchange)?,
                        ));
                        continue;
                    }
                    let ticket = if reader.flag().ok_or(EncodeError::Exchange)? {
                        Some(reader.u64().ok_or(EncodeError::Exchange)?)
                    } else {
                        None
                    };
                    let bytes = if reader.flag().ok_or(EncodeError::Exchange)? {
                        Some(reader.u64().ok_or(EncodeError::Exchange)?)
                    } else {
                        None
                    };
                    let frames = reader.count().ok_or(EncodeError::Exchange)?;
                    let frames = (0..frames)
                        .map(|_| reader.bytes().map(Bytes::copy_from_slice))
                        .collect::<Option<Vec<_>>>()
                        .ok_or(EncodeError::Exchange)?;
                    round.messages.push(Message::Input(Box::new(Incoming {
                        ticket,
                        request: ts_wire::decode_frames(&frames),
                        segments: Vec::new(),
                        frames,
                        bytes,
                    })));
                }
            }
            reader.finish(()).ok_or(EncodeError::Exchange)?;
        }
        self.acknowledge(retired)?;
        Ok(round)
    }

    /// Admit the round's requests. A request carries one item, which is one
    /// room; one that does not fails its room.
    fn admit(
        &mut self,
        messages: Vec<Message>,
        mut available: InputLimits,
    ) -> Result<(), EncodeError> {
        if messages.is_empty() {
            return Ok(());
        }
        let mut admitted = Vec::with_capacity(messages.len());
        let mut taken = Vec::with_capacity(messages.len());
        let mut invalid_inputs = Vec::new();
        let mut discarded = Vec::new();
        let mut refused_tickets = Vec::new();
        let mut withdrawn = HashSet::new();
        for message in messages {
            let Incoming {
                ticket,
                frames,
                request,
                bytes,
                segments,
            } = match message {
                Message::Input(input) => *input,
                Message::Withdraw(ticket) => {
                    withdrawn.insert(ticket);
                    continue;
                }
                Message::Overloaded(room) => {
                    self.refuse_input(room, Refusal::Overloaded);
                    continue;
                }
            };
            if let Some(metrics) = &self.metrics {
                metrics.arrival();
            }
            let request = match request {
                Ok(request) => request,
                Err(error) => {
                    if let Some(metrics) = &self.metrics {
                        metrics.invalid();
                    }
                    refused_tickets.extend(ticket);
                    tracing::error!(%error, "dropping an encode request that does not decode");
                    continue;
                }
            };
            if let Some(metrics) = &self.metrics {
                metrics.image_count(
                    request
                        .items
                        .iter()
                        .filter(|item| item.modality == ts_wire::Modality::Image)
                        .count(),
                );
            }
            let input = match self.inputs.reserve(&mut available, ticket, bytes, segments) {
                Ok(input) => input,
                Err((reason, segments)) => {
                    refused_tickets.extend(ticket);
                    self.refuse_input(request.bootstrap_room, reason);
                    discarded.extend(segments);
                    continue;
                }
            };
            if self.group.index() == 0 {
                if let Some(ticket) = ticket {
                    self.outstanding.insert(ticket, self.group.size());
                }
            }
            self.next_admission += 1;
            let admission = self.next_admission;
            let room = request.bootstrap_room;
            let validated = match request.items.as_slice() {
                [item] if item.encoded.is_some() || item.encoded_deepstack.is_some() => {
                    Err("an encode request cannot supply encoder outputs")
                }
                [item] => item
                    .offsets
                    .iter()
                    .flatten()
                    .try_fold(0i64, |total, &(start, end)| {
                        let count = end.checked_sub(start)?.checked_add(1)?;
                        // A range covers at least one row of the prompt; a
                        // reversed or negative one is malformed, not an
                        // empty item (an item with no rows has an empty
                        // offsets list).
                        (start >= 0 && count > 0).then(|| total.checked_add(count))?
                    })
                    .map(|rows| {
                        let object = self
                            .storage
                            .as_ref()
                            .and_then(|store| store.object(item, rows));
                        (rows, object.as_ref().map(|o| o.key).or(item.hash), object)
                    })
                    .ok_or("its token ranges are invalid or overflow their row count"),
                _ => Err("an encode request carries one item"),
            };
            let item = match validated {
                Ok((rows, key, object)) => Some(Admitted {
                    object,
                    input,
                    key,
                    cached: false,
                    room,
                    rows,
                    duplicate: !self.sender.begin(room),
                    received_at: Instant::now(),
                    queued_at: Instant::now(),
                    started: None,
                }),
                Err(reason) => {
                    invalid_inputs.push(input);
                    if let Some(metrics) = &self.metrics {
                        metrics.invalid();
                    }
                    tracing::error!(
                        request_id = request.request_id,
                        room,
                        items = request.items.len(),
                        reason,
                        "invalid encode request"
                    );
                    if self.sender.begin(room) {
                        self.sender.fail(room, reason);
                    }
                    None
                }
            };
            if item.as_ref().is_some_and(|item| item.duplicate) {
                if let Some(metrics) = &self.metrics {
                    metrics.duplicate();
                }
                tracing::error!(
                    request_id = request.request_id,
                    room,
                    "the room is already held or was cancelled; its embedding is not sent"
                );
            }
            // The data plane still takes a refused request, so its
            // shared-memory pixels are consumed.
            admitted.push((admission, frames));
            taken.push((admission, item));
        }
        // Decide ownership across the entire batch before unlinking any
        // segment. Another request in this batch may use the same name.
        for segment in discarded {
            self.inputs.discard(segment);
        }
        if self.group.index() == 0 {
            self.acknowledge(refused_tickets)?;
        }
        if admitted.is_empty() {
            return self.withdraw(&withdrawn);
        }
        let cached = self.data_plane.admit(&admitted)?;
        if cached.len() != admitted.len() {
            return Err(DataPlaneError(format!(
                "{} cache answers for {} admitted requests",
                cached.len(),
                admitted.len()
            ))
            .into());
        }
        let mut refused = Vec::new();
        for ((admission, item), cached) in taken.into_iter().zip(cached) {
            match item {
                Some(mut item) => {
                    item.cached = cached;
                    item.queued_at = Instant::now();
                    self.requests.insert(admission, item);
                    self.queued.push_back(admission);
                }
                None => refused.push(admission),
            }
        }
        if !refused.is_empty() {
            self.data_plane.release(&refused)?;
            self.data_plane.retire_inputs(invalid_inputs)?;
        }
        self.withdraw(&withdrawn)
    }

    // Only queued inputs can still be cancelled. A leased item may already
    // be writing its slot. It retires normally and acknowledges exactly once.
    fn withdraw(&mut self, tickets: &HashSet<u64>) -> Result<(), EncodeError> {
        if tickets.is_empty() {
            return Ok(());
        }
        let withdrawn = self
            .queued
            .iter()
            .copied()
            .filter(|id| {
                self.requests[id]
                    .input
                    .ticket
                    .is_some_and(|ticket| tickets.contains(&ticket))
            })
            .collect();
        self.drop_queued(&withdrawn, |sender, room| {
            sender.fail(room, "encoder input withdrawn")
        })?;
        Ok(())
    }

    fn refuse_input(&mut self, room: u64, reason: Refusal) {
        let message = match reason {
            Refusal::Overloaded => {
                if let Some(metrics) = &self.metrics {
                    metrics.overloaded();
                }
                "encoder input limit exceeded"
            }
            Refusal::InvalidTensor => {
                if let Some(metrics) = &self.metrics {
                    metrics.invalid();
                }
                "invalid or unavailable encoder input"
            }
        };
        // A retry never owns an existing room.
        if self.sender.begin(room) {
            self.sender.fail(room, message);
        }
    }

    /// Split the queued admissions by what this rank's sender says about
    /// their rooms: what can be handed over now, and what can no longer be
    /// written (the room timed out waiting for its prefill ranks, they
    /// cancelled it, or it concluded and was reclaimed). A duplicate
    /// admission is embedded but never sent:
    /// once its room is ready it joins the batch like the admission that
    /// owns it, and a duplicate of a room the prefill ranks have not asked
    /// for yet stays out of the ready set, so the exchange payload tracks
    /// the pools rather than the retry queue.
    fn hand_over_states(&self) -> (HashMap<u64, CacheDecision>, HashSet<u64>) {
        let mut ready = HashMap::new();
        let mut dropped = HashSet::new();
        for admission in self.queued.iter().copied() {
            let request = &self.requests[&admission];
            match self.sender.readiness(request.room) {
                // A room the sender already failed or cancelled can never be
                // written: a duplicate's rows would only be thrown away, and
                // dropping it is group-safe because the dropped set is a
                // union.
                Readiness::Expired | Readiness::Cancelled | Readiness::Concluded => {
                    dropped.insert(admission);
                }
                Readiness::Ready => {
                    let decision = if request.cached {
                        CacheDecision::Device
                    } else {
                        request
                            .key
                            .map_or(CacheDecision::Miss, |key| self.cache.probe(key))
                    };
                    ready.insert(admission, decision);
                }
                Readiness::Waiting => {}
            }
        }
        (ready, dropped)
    }

    /// Release queued inputs without taking a send slot. Only the admission
    /// that began a room can report its timeout or withdrawal.
    fn drop_queued(
        &mut self,
        unwritable: &HashSet<u64>,
        mut conclude: impl FnMut(&mut S, u64),
    ) -> Result<bool, EncodeError> {
        if unwritable.is_empty() {
            return Ok(false);
        }
        let mut dropped = Vec::new();
        self.queued.retain(|admission| {
            if unwritable.contains(admission) {
                dropped.push(*admission);
                return false;
            }
            true
        });
        if dropped.is_empty() {
            return Ok(false);
        }
        let mut inputs = Vec::with_capacity(dropped.len());
        for admission in &dropped {
            if let Some(storage) = &mut self.storage {
                storage.detach(*admission)?;
            }
            let request = self.requests.remove(admission).expect("queued admission");
            // A duplicate never owns its room: the admission that began the
            // room decides its outcome, so a duplicated request that timed out
            // only gives its data back and leaves that room alone.
            inputs.push(request.input);
            if !request.duplicate {
                conclude(&mut self.sender, request.room);
            }
        }
        self.data_plane.release(&dropped)?;
        self.data_plane.retire_inputs(inputs)?;
        Ok(true)
    }

    /// Form at most one forward from what waits, within the `free` slots
    /// every rank has, in admission order under the token and item budgets.
    /// Only the admissions ready on every rank are batched: handing over an
    /// item the prefill ranks have no receive slot for would park it on its
    /// send slot while the receive slot it needs waits for that slot.
    fn batch(
        &mut self,
        free: usize,
        ready: &HashMap<u64, CacheDecision>,
    ) -> Result<bool, EncodeError> {
        if free == 0 || ready.is_empty() {
            return Ok(false);
        }
        let mut leased = Vec::new();
        let mut hits = Vec::new();
        let mut restored = HashMap::new();
        let mut batch_rows = 0i64;
        let (mut tokens, mut items): (i64, usize) = (0, 0);
        // What waits stays queued, in order: items not ready yet and, once
        // the forward is full, items behind it.
        let mut kept = VecDeque::new();
        while leased.len() < free {
            let Some(admission) = self.queued.pop_front() else {
                break;
            };
            let Some(&decision) = ready.get(&admission) else {
                kept.push_back(admission);
                continue;
            };
            let item = self.requests.get_mut(&admission).expect("queued admission");
            let hit = decision.hit();
            if !hit {
                // A first miss always runs. Following misses must fit both budgets.
                if items > 0
                    && (tokens
                        .checked_add(item.rows)
                        .is_none_or(|total| total > self.config.max_batch_tokens)
                        || items >= self.config.max_batch_items)
                {
                    kept.push_back(admission);
                    break;
                }
                tokens += item.rows;
                items += 1;
            }
            let slot = self
                .free
                .pop()
                .expect("every rank has the agreed slots free");
            self.leased.insert(admission, slot);
            leased.push((admission, slot));
            if let Some(entry) = self
                .storage
                .as_mut()
                .map_or(Ok(None), |storage| storage.detach(admission))?
            {
                let key = item.key.expect("L3 hit");
                if restored.insert(key, item.rows).is_none() {
                    self.cache.restore(key, entry);
                }
            }
            if hit && !item.cached {
                hits.push((admission, item.key.expect("cache hit has a key")));
                item.cached = true;
            }
            item.started = Some(Instant::now());
            if let Some(metrics) = &self.metrics {
                batch_rows = batch_rows.saturating_add(item.rows);
                metrics.cache_lookup(hit);
                match decision {
                    CacheDecision::Host => metrics.l2_hit(),
                    CacheDecision::Shared => metrics.l3_hit(),
                    CacheDecision::Fallback(reason) => metrics.l3_fallback(reason.label()),
                    _ => {}
                }
                metrics.dispatched(item.queued_at.elapsed().as_secs_f64());
            }
        }
        kept.append(&mut self.queued);
        self.queued = kept;
        if leased.is_empty() {
            return Ok(false);
        }
        if let Some(metrics) = &self.metrics {
            metrics.batch(leased.len(), batch_rows);
        }
        // A tensor attached to a waiting admission would survive eviction
        // outside the device budget. Only leased slots can hold such tensors.
        if !hits.is_empty() {
            let change = self.cache.lookup(hits);
            let transfer = self
                .storage
                .as_mut()
                .and_then(|store| store.fence(change.pins, restored.into_iter().collect(), None));
            self.apply(change.plan, transfer)?;
        }
        self.encoding += leased.len();
        self.data_plane.encode(&leased)?;
        Ok(true)
    }

    fn apply(
        &mut self,
        plan: CachePlan,
        transfer: Option<StorageTransfer>,
    ) -> Result<(), DataPlaneError> {
        match transfer {
            Some(transfer) => self.data_plane.apply_storage(plan, transfer),
            None => self.data_plane.apply_cache(plan),
        }
    }

    /// Hand the items whose rows reached their slots to the sender.
    fn hand_over(&mut self) -> Result<bool, EncodeError> {
        let encoded = self.data_plane.encoded()?;
        let moved = !encoded.is_empty();
        let mut inputs = Vec::with_capacity(encoded.len());
        let ring = self.config.ring;
        for (admission, outcome) in encoded {
            self.encoding = self.encoding.saturating_sub(1);
            let (Some(request), Some(&slot)) = (
                self.requests.remove(&admission),
                self.leased.get(&admission),
            ) else {
                return Err(DataPlaneError(format!(
                    "the data plane encoded admission {admission}, which it was not given"
                ))
                .into());
            };
            if let Some(metrics) = &self.metrics {
                if !request.duplicate {
                    metrics.finished(
                        request
                            .started
                            .expect("dispatched admission")
                            .elapsed()
                            .as_secs_f64(),
                        request.received_at.elapsed().as_secs_f64(),
                        outcome.is_ok(),
                    );
                }
            }
            inputs.push(request.input);
            // The ring event also fences the tower output. Cache copies
            // may now run independently of the sender.
            if let (false, Some(key), Ok(rows)) = (request.cached, request.key, &outcome) {
                let bytes = rows
                    .nbytes
                    .checked_add(rows.deepstack_nbytes)
                    .ok_or_else(|| DataPlaneError("embedding size overflow".into()))?;
                if let Some(mut change) = self.cache.fill(admission, key, bytes) {
                    let transfer = self.storage.as_mut().and_then(|storage| {
                        let publish = request.object.as_ref().and_then(|object| {
                            storage.mirror(&mut self.cache, object, rows, &mut change.plan)
                        });
                        storage.fence(change.pins, Vec::new(), publish)
                    });
                    self.apply(change.plan, transfer)?;
                }
            }
            if request.duplicate {
                self.free_slot(admission);
                continue;
            }
            match outcome {
                Ok(rows) => {
                    let rvq_bytes = if self.sender.wants_rvq_bytes() {
                        match self.data_plane.rvq_bytes(slot, rows.nbytes as usize) {
                            Ok(bytes) => Some(bytes),
                            Err(error) => {
                                self.free_slot(admission);
                                self.sender.fail(request.room, &error.to_string());
                                continue;
                            }
                        }
                    } else {
                        None
                    };
                    self.sending.insert(request.room, admission);
                    self.sender.send(EmbeddingChunk {
                        room: request.room,
                        source: ring.base + slot as u64 * ring.slot_bytes,
                        rows: rows.rows,
                        hidden: rows.hidden,
                        dtype: rows.dtype,
                        nbytes: rows.nbytes,
                        deepstack_source: if rows.deepstack_width > 0 {
                            ring.deepstack_base + slot as u64 * ring.deepstack_slot_bytes
                        } else {
                            0
                        },
                        deepstack_width: rows.deepstack_width,
                        deepstack_nbytes: rows.deepstack_nbytes,
                        rvq_bytes,
                    });
                }
                Err(reason) => {
                    self.free_slot(admission);
                    self.sender.fail(request.room, &reason);
                }
            }
        }
        if moved {
            self.data_plane.retire_inputs(inputs)?;
        }
        Ok(moved)
    }

    /// Free the slots of the rooms that concluded.
    fn reclaim(&mut self) -> bool {
        let concluded = self.sender.concluded();
        for room in &concluded {
            if let Some(admission) = self.sending.remove(room) {
                self.free_slot(admission);
            }
        }
        !concluded.is_empty()
    }

    fn free_slot(&mut self, admission: u64) {
        if let Some(slot) = self.leased.remove(&admission) {
            self.free.push(slot);
        }
    }
}

#[cfg(test)]
mod tests {
    mod prometheus_test {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/prometheus.rs"
        ));
    }
    use std::{
        collections::HashSet,
        sync::{Arc, Mutex},
    };

    use ts_collective::Listener;
    use ts_wire::{Dict, EncodeRequest, Modality, MultimodalDataItem};

    use super::*;

    fn request(request_id: &str, room: u64, offsets: Vec<Vec<(i64, i64)>>) -> Vec<Bytes> {
        request_with_hash(request_id, room, room, offsets)
    }

    fn request_with_hash(
        request_id: &str,
        room: u64,
        hash: u64,
        offsets: Vec<Vec<(i64, i64)>>,
    ) -> Vec<Bytes> {
        ts_wire::encode_frames(&EncodeRequest {
            rid: None,
            http_worker_ipc: None,
            request_id: request_id.to_owned(),
            bootstrap_host: "10.0.0.1".to_owned(),
            bootstrap_port: 9001,
            bootstrap_room: room,
            items: offsets
                .into_iter()
                .map(|offsets| MultimodalDataItem {
                    modality: Modality::Image,
                    hash: Some(hash),
                    pad_value: None,
                    offsets: Some(offsets),
                    feature: None,
                    feature_shm: None,
                    model_specific_data: Dict::default(),
                    encoded: None,
                    encoded_deepstack: None,
                    encode_handshake: None,
                })
                .collect(),
        })
    }

    #[derive(Default)]
    struct Log {
        receipts: Vec<u64>,
        admitted: Vec<u64>,
        hits: Vec<u64>,
        fences: Vec<u64>,
        mirrors: usize,
        restored: usize,
        batches: Vec<Vec<u64>>,
        released: Vec<u64>,
    }

    /// Reports one pre-encoded room. Rows land one call after the forward.
    struct FakeDevice {
        log: Arc<Mutex<Log>>,
        rooms: HashMap<u64, u64>,
        pending: Vec<(u64, usize)>,
        admit_delay: Duration,
        cached_room: u64,
        retiring: Option<Vec<InputLease>>,
    }

    impl EncodeDataPlane for FakeDevice {
        fn admit(&mut self, requests: &[(u64, Vec<Bytes>)]) -> Result<Vec<bool>, DataPlaneError> {
            if !self.admit_delay.is_zero() {
                std::thread::sleep(self.admit_delay);
            }
            let mut cached = Vec::new();
            for (admission, frames) in requests {
                let request: EncodeRequest = ts_wire::decode_frames(frames).unwrap();
                self.rooms.insert(*admission, request.bootstrap_room);
                self.log.lock().unwrap().admitted.push(*admission);
                cached.push(request.bootstrap_room == self.cached_room);
            }
            Ok(cached)
        }

        fn apply_cache(&mut self, plan: CachePlan) -> Result<(), DataPlaneError> {
            let mut log = self.log.lock().unwrap();
            log.hits.extend(plan.hits.iter().map(|&(id, _)| id));
            Ok(())
        }

        fn apply_storage(
            &mut self,
            plan: CachePlan,
            transfer: StorageTransfer,
        ) -> Result<(), DataPlaneError> {
            self.apply_cache(plan)?;
            let mut log = self.log.lock().unwrap();
            log.fences.push(transfer.fence);
            log.mirrors += usize::from(transfer.mirror.is_some());
            log.restored += transfer.restored.len();
            Ok(())
        }

        fn completed_copies(&mut self) -> Result<Vec<u64>, DataPlaneError> {
            Ok(std::mem::take(&mut self.log.lock().unwrap().fences))
        }

        fn encode(&mut self, batch: &[(u64, usize)]) -> Result<(), DataPlaneError> {
            self.log
                .lock()
                .unwrap()
                .batches
                .push(batch.iter().map(|&(admission, _)| admission).collect());
            self.pending.extend_from_slice(batch);
            Ok(())
        }

        fn release(&mut self, admissions: &[u64]) -> Result<(), DataPlaneError> {
            self.log
                .lock()
                .unwrap()
                .released
                .extend_from_slice(admissions);
            Ok(())
        }

        fn retire_inputs(&mut self, leases: Vec<InputLease>) -> Result<(), DataPlaneError> {
            if let Some(retiring) = &mut self.retiring {
                retiring.extend(leases);
            }
            Ok(())
        }

        fn encoded(&mut self) -> Result<Vec<(u64, Result<EncodedRows, String>)>, DataPlaneError> {
            Ok(std::mem::take(&mut self.pending)
                .into_iter()
                .map(|(admission, _)| {
                    // Room 13's item does not fit its slot.
                    let outcome = if self.rooms[&admission] == 13 {
                        Err("too large".to_owned())
                    } else {
                        Ok(EncodedRows {
                            rows: 4,
                            hidden: 8,
                            dtype: "torch.bfloat16".to_owned(),
                            nbytes: 64,
                            deepstack_width: 0,
                            deepstack_nbytes: 0,
                        })
                    };
                    (admission, outcome)
                })
                .collect())
        }
    }

    #[derive(Default)]
    struct Sends {
        begun: HashSet<u64>,
        /// Rooms the fake sender has no prefill destination for.
        unready: HashSet<u64>,
        /// Rooms the fake sender reports as timed out.
        expired: HashSet<u64>,
        /// Rooms the fake sender reports as cancelled.
        cancelled: HashSet<u64>,
        /// Rooms a failed or timed-out admission left unwritable: the real
        /// sender's tombstone has no TTL.
        tombstoned: HashSet<u64>,
        sent: Vec<EmbeddingChunk>,
        failed: Vec<u64>,
        concluded: Vec<u64>,
    }

    /// Concludes a sent room `delay` calls of `concluded` later.
    struct FakeSender {
        sends: Arc<Mutex<Sends>>,
        delay: usize,
        waiting: Vec<(u64, usize)>,
    }

    impl EmbeddingSender for FakeSender {
        fn begin(&mut self, room: u64) -> bool {
            let mut sends = self.sends.lock().unwrap();
            // A cancelled or failed room carries a tombstone: the real
            // sender refuses it, so the request is classified as a duplicate.
            if sends.cancelled.contains(&room) || sends.tombstoned.contains(&room) {
                return false;
            }
            sends.begun.insert(room)
        }

        fn readiness(&self, room: u64) -> Readiness {
            let sends = self.sends.lock().unwrap();
            if sends.cancelled.contains(&room) || sends.tombstoned.contains(&room) {
                Readiness::Cancelled
            } else if sends.expired.contains(&room) {
                Readiness::Expired
            } else if sends.unready.contains(&room) {
                Readiness::Waiting
            } else if !sends.begun.contains(&room) {
                // The real sender no longer tracks a room it concluded and
                // reclaimed; a queued duplicate for it must be dropped.
                Readiness::Concluded
            } else {
                Readiness::Ready
            }
        }

        fn timed_out(&mut self, room: u64) {
            let mut sends = self.sends.lock().unwrap();
            if sends.cancelled.contains(&room) {
                return;
            }
            sends.tombstoned.insert(room);
            sends.failed.push(room);
            sends.begun.remove(&room);
        }

        fn send(&mut self, chunk: EmbeddingChunk) {
            self.waiting.push((chunk.room, self.delay));
            self.sends.lock().unwrap().sent.push(chunk);
        }

        fn fail(&mut self, room: u64, _reason: &str) {
            let mut sends = self.sends.lock().unwrap();
            sends.tombstoned.insert(room);
            sends.failed.push(room);
            sends.begun.remove(&room);
        }

        fn concluded(&mut self) -> Vec<u64> {
            let mut done = Vec::new();
            self.waiting.retain_mut(|(room, delay)| {
                if *delay == 0 {
                    done.push(*room);
                    false
                } else {
                    *delay -= 1;
                    true
                }
            });
            let mut sends = self.sends.lock().unwrap();
            for room in &done {
                sends.begun.remove(room);
            }
            sends.concluded.extend(&done);
            done
        }
    }

    struct Queue(Arc<Mutex<VecDeque<Vec<Vec<Bytes>>>>>, Arc<Mutex<Log>>);

    impl Intake for Queue {
        fn inputs_released(&mut self, tickets: Vec<u64>) -> Result<(), DataPlaneError> {
            self.1.lock().unwrap().receipts.extend(tickets);
            Ok(())
        }

        fn shutdown(&mut self, discard: &mut dyn FnMut(Vec<Bytes>)) {
            self.0.lock().unwrap().drain(..).flatten().for_each(discard);
        }

        fn receive(&mut self, _wait: Duration) -> Vec<Vec<Bytes>> {
            self.0.lock().unwrap().pop_front().unwrap_or_default()
        }
    }

    fn config(slots: usize) -> EncodeConfig {
        EncodeConfig {
            max_batch_tokens: 10,
            max_batch_items: 3,
            ring: Ring {
                slots,
                slot_bytes: 1 << 20,
                base: 0x1000_0000,
                deepstack_slot_bytes: 0,
                deepstack_base: 0,
            },
        }
    }

    struct Rank {
        encode: EncodeLoop<FakeDevice, FakeSender>,
        log: Arc<Mutex<Log>>,
        sends: Arc<Mutex<Sends>>,
    }

    /// `ranks` loops over one mesh, the first taking `rounds` of requests;
    /// each rank's sends conclude after its own delay.
    fn ranks(slots: usize, delays: &[usize], rounds: Vec<Vec<Vec<Bytes>>>) -> Vec<Rank> {
        let listeners: Vec<Listener> = delays
            .iter()
            .map(|_| Listener::bind("127.0.0.1").unwrap())
            .collect();
        let addresses: Vec<String> = listeners
            .iter()
            .map(|listener| format!("127.0.0.1:{}", listener.port().unwrap()))
            .collect();
        let size = delays.len();
        let intake = Arc::new(Mutex::new(VecDeque::from(rounds)));
        let handles: Vec<_> = listeners
            .into_iter()
            .zip(delays)
            .enumerate()
            .map(|(rank, (listener, &delay))| {
                let addresses = addresses.clone();
                let intake = intake.clone();
                std::thread::spawn(move || {
                    let mesh =
                        Mesh::connect(rank, listener, &addresses, Duration::from_secs(5)).unwrap();
                    let group = Group::new(0, (0..size).collect(), rank).unwrap();
                    let log = Arc::new(Mutex::new(Log::default()));
                    let sends = Arc::new(Mutex::new(Sends::default()));
                    let encode = EncodeLoop::new(
                        config(slots),
                        FakeDevice {
                            log: log.clone(),
                            rooms: HashMap::new(),
                            pending: Vec::new(),
                            admit_delay: Duration::ZERO,
                            cached_room: 1000,
                            retiring: None,
                        },
                        FakeSender {
                            sends: sends.clone(),
                            delay,
                            waiting: Vec::new(),
                        },
                        (rank == 0).then(|| {
                            Box::new(Queue(intake, log.clone())) as Box<dyn Intake + Send>
                        }),
                        mesh,
                        group,
                    );
                    Rank { encode, log, sends }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    }

    /// Run every rank one round, in lockstep; false once the first rank asked
    /// to stop.
    fn run_round(ranks: &mut [Rank], stop: bool) -> bool {
        let stopped: Vec<bool> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .iter_mut()
                .map(|rank| {
                    scope.spawn(move || {
                        let received = match rank.encode.intake.as_mut() {
                            Some(intake) => intake.receive(rank.encode.wait),
                            None => Vec::new(),
                        };
                        !rank.encode.step(stop, received).unwrap()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        !stopped.iter().any(|stopped| *stopped)
    }

    /// Run every rank `rounds` rounds, in lockstep.
    fn run(ranks: &mut [Rank], rounds: usize) {
        for round in 0..rounds {
            // The first rank asks to stop in the last round.
            if !run_round(ranks, round + 1 == rounds) {
                return;
            }
        }
    }

    #[test]
    fn configured_deadline_bounds_encode_exchange_with_a_stalled_peer() {
        let mut ranks = ranks(2, &[0, 0], Vec::new());
        ranks[0]
            .encode
            .mesh
            .set_operation_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        // Keep the peer socket alive without joining the next exchange.
        let mut first = ranks.remove(0);
        let interrupt = first.encode.mesh.interrupt_handle().unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = send.send(first.encode.exchange(false, Vec::new()));
        });
        let result = receive.recv_timeout(Duration::from_secs(3));
        // A regression must fail this test rather than hang its test process.
        interrupt.shutdown();
        worker.join().unwrap();
        let error = result
            .expect("encode exchange exceeded its budget")
            .unwrap_err();
        assert!(matches!(
            error,
            EncodeError::Collective(ts_collective::Error::OperationTimeout(_))
        ));
    }

    #[test]
    fn idle_encode_rounds_complete_with_a_configured_deadline() {
        let mut ranks = ranks(2, &[0, 0], Vec::new());
        for rank in &mut ranks {
            rank.encode
                .mesh
                .set_operation_timeout(Some(Duration::from_secs(2)))
                .unwrap();
        }
        // No external requests are needed for encode ranks to rendezvous.
        run(&mut ranks, 4);
    }

    #[test]
    fn ranks_batch_alike_while_their_sends_conclude_apart() {
        // Two slots; rank 1's sends conclude three rounds after rank 0's do,
        // so rank 0 has slots free earlier but waits for rank 1.
        let rounds = vec![vec![
            request("a", 1, vec![vec![(0, 3)]]),
            request("b", 2, vec![vec![(10, 13)]]),
            request("c", 3, vec![vec![(20, 23)]]),
            request("d", 4, vec![vec![(30, 33)]]),
        ]];
        let mut ranks = ranks(2, &[0, 3], rounds);
        run(&mut ranks, 30);
        let batches: Vec<Vec<Vec<u64>>> = ranks
            .iter()
            .map(|rank| rank.log.lock().unwrap().batches.clone())
            .collect();
        assert_eq!(batches[0], batches[1]);
        // Two slots bound each forward.
        assert_eq!(batches[0], [vec![1, 2], vec![3, 4]]);
        for rank in &ranks {
            let sends = rank.sends.lock().unwrap();
            let rooms: Vec<u64> = sends.sent.iter().map(|chunk| chunk.room).collect();
            assert_eq!(rooms, [1, 2, 3, 4]);
            // Each item read from its own slot of the ring.
            let sources: HashSet<u64> = sends.sent[..2].iter().map(|chunk| chunk.source).collect();
            assert_eq!(sources.len(), 2);
            assert_eq!(rank.encode.free.len(), 2);
        }
    }

    // One 64-byte embedding fits in each tier.
    fn ranks_with_cache(slots: usize, delays: &[usize], requests: Vec<Vec<Bytes>>) -> Vec<Rank> {
        let mut ranks = ranks(slots, delays, vec![requests]);
        for rank in &mut ranks {
            rank.encode.cache = EmbeddingCache::new(64, 1, NonZeroU64::new(64).unwrap());
        }
        ranks
    }

    fn shared_ranks(
        store: &Arc<ts_l3::MemoryStore>,
        request: Vec<Bytes>,
        delays: &[usize],
        wait_us: u64,
    ) -> Vec<Rank> {
        let mut ranks = ranks(2, delays, vec![vec![request]]);
        for rank in &mut ranks {
            attach_storage(rank, Box::new(store.clone()), wait_us, 32);
        }
        ranks
    }

    fn attach_storage(
        rank: &mut Rank,
        store: Box<dyn ts_l3::Store>,
        wait_us: u64,
        page_bytes: usize,
    ) -> std::sync::Weak<Vec<u8>> {
        attach_storage_with_clock(rank, store, wait_us, page_bytes, ts_l3::monotonic_clock())
    }

    fn attach_storage_with_clock(
        rank: &mut Rank,
        store: Box<dyn ts_l3::Store>,
        wait_us: u64,
        page_bytes: usize,
        clock: ts_l3::Clock,
    ) -> std::sync::Weak<Vec<u8>> {
        use ts_l3::{
            ExecutorConfig, GroupLayout, HostBuffer, HostLayout, Namespace, StoragePressure,
        };
        let mut arena = vec![0u8; 8 * page_bytes];
        let executor = ts_l3::Executor::start(
            store,
            HostBuffer {
                base: arena.as_mut_ptr() as usize,
                len: arena.len(),
            },
            HostLayout {
                groups: vec![GroupLayout {
                    packing: 1,
                    block_bytes: page_bytes,
                    shard_count: 1,
                }],
                lcm_block_bytes: page_bytes,
                num_lcm_blocks: 8,
                owner_rank: 0,
                tp_rank: 0,
            },
            Namespace {
                deployment_id: "vision".into(),
                has_draft: false,
            },
            "v1",
            ExecutorConfig {
                max_operations: 1,
                max_keys_per_operation: 4,
                query_workers: 1,
                read_workers: 1,
                write_workers: 1,
                failure_threshold: 1,
                recovery_interval: Duration::from_secs(30),
                clear_cache_drain_timeout: Duration::ZERO,
            },
            clock,
        );
        let config = StorageConfig {
            widths: (8, 0),
            dtype: "torch.bfloat16".into(),
            element_bytes: 2,
            timeouts_us: (wait_us, 5_000_000),
            max_host_blocks: 4,
            pressure_high: StoragePressure {
                queued_operations: 8,
                queued_bytes: 1024,
                oldest_operation_us: 5_000_000,
            },
            pressure_low: StoragePressure::default(),
        };
        let page_bytes = NonZeroU64::new(page_bytes as u64).unwrap();
        rank.encode.cache = EmbeddingCache::new(64, 8, page_bytes);
        rank.encode.cache.shared = true;
        let arena = Arc::new(arena);
        let owner = Arc::downgrade(&arena);
        rank.encode.storage = Some(EmbeddingStorage::new(
            executor,
            config,
            rank.encode.group.index() == 0,
            page_bytes,
            64,
            Box::new(arena),
        ));
        owner
    }

    fn observe_cache(ranks: &mut [Rank]) -> tempfile::TempDir {
        use ts_metrics::{
            EncoderMetrics, EngineLabels, Exporter, L3Labels, L3Metrics, MetricsConfig,
        };
        let directory = tempfile::tempdir().unwrap();
        for (tp_rank, rank) in ranks.iter_mut().enumerate() {
            let exporter = Exporter::new(&MetricsConfig {
                prometheus_dir: Some(directory.path().to_owned()),
                relay_endpoint: None,
            })
            .unwrap();
            let labels = EngineLabels {
                model_name: "encoder".into(),
                app_key: "test.encoder".into(),
                dp_rank: 0,
            };
            if tp_rank == 0 {
                rank.encode.metrics = Some(Arc::new(EncoderMetrics::new(&exporter, &labels)));
            }
            if let Some(storage) = rank.encode.storage.take() {
                rank.encode.storage = Some(storage.with_metrics(L3Metrics::new(
                    &exporter,
                    &L3Labels {
                        model_name: labels.model_name,
                        app_key: labels.app_key,
                        dp_rank: labels.dp_rank,
                        tp_rank: tp_rank as i64,
                        engine_role: "encode".into(),
                    },
                )));
            }
        }
        directory
    }

    fn shared_image() -> EncodeRequest {
        let mut image: EncodeRequest =
            ts_wire::decode_frames(&request("image", 1, vec![vec![(0, 3)]])).unwrap();
        image.items[0].feature = Some(ts_wire::Tensor {
            dtype: "uint8".into(),
            shape: vec![2, 2],
            data: Bytes::from_static(&[2; 4]),
        });
        image
    }

    fn drain(ranks: &mut [Rank]) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            assert!(run_round(ranks, false));
            if ranks.iter().all(|rank| !rank.encode.busy()) {
                break;
            }
            assert!(Instant::now() < deadline, "encoder did not drain");
        }
    }

    #[test]
    fn lone_request_restores_with_a_one_millisecond_lookup_budget() {
        use ts_l3::{HostBuffer, IoResult, MemoryStore, Range, Store, StoreError};

        struct DelayedStore {
            inner: Arc<MemoryStore>,
            query: Mutex<()>,
            get: Mutex<()>,
        }

        impl Store for DelayedStore {
            fn failures_retire(&self) -> bool {
                self.inner.failures_retire()
            }
            fn batch_exists(&self, keys: &[String]) -> Result<Vec<bool>, StoreError> {
                let _guard = self.query.lock().unwrap();
                self.inner.batch_exists(keys)
            }
            fn batch_get_into(
                &self,
                keys: &[String],
                host: HostBuffer,
                ranges: &[Range],
            ) -> Result<IoResult, StoreError> {
                let _guard = self.get.lock().unwrap();
                self.inner.batch_get_into(keys, host, ranges)
            }
            fn batch_put_from(
                &self,
                keys: &[String],
                host: HostBuffer,
                ranges: &[Range],
            ) -> Result<IoResult, StoreError> {
                self.inner.batch_put_from(keys, host, ranges)
            }
            fn remove_by_prefix(&self, prefix: &str) -> bool {
                self.inner.remove_by_prefix(prefix)
            }
            fn close(&self) {}
        }

        // No more frontend traffic. Charge the full receive timeout to the
        // storage clock, independently of how quickly the workers run.
        struct IdleIntake(Arc<Mutex<Duration>>);

        impl Intake for IdleIntake {
            fn receive(&mut self, wait: Duration) -> Vec<Vec<Bytes>> {
                *self.0.lock().unwrap() += wait;
                Vec::new()
            }
        }

        let store = Arc::new(MemoryStore::new());
        let frames = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        assert_eq!(store.keys().len(), 2);

        let mut reader = ranks(2, &[0], vec![vec![frames]]);
        let delayed = Arc::new(DelayedStore {
            inner: store,
            query: Mutex::new(()),
            get: Mutex::new(()),
        });
        let now = Arc::new(Mutex::new(Duration::ZERO));
        let intake = IdleIntake(now.clone());
        attach_storage_with_clock(
            &mut reader[0],
            Box::new(delayed.clone()),
            1_000,
            32,
            Arc::new(move || now.lock().unwrap().as_secs_f64()),
        );
        assert!(run_round(&mut reader, false));
        reader[0].encode.intake = Some(Box::new(intake));

        // Make the first poll after each submission race ahead of the worker.
        // Counting submission as progress alone would still lose the hit.
        for gate in [&delayed.query, &delayed.get] {
            let hold = gate.lock().unwrap();
            assert!(run_round(&mut reader, false));
            assert!(run_round(&mut reader, false));
            drop(hold);
            wait_for_io(&mut reader[0]);
        }
        drain(&mut reader);
        assert_eq!(reader[0].log.lock().unwrap().restored, 1);
    }

    #[test]
    fn short_last_page_restores_with_either_cache_setup_order() {
        use ts_l3::{HostBuffer, Range, Store};

        let store = Arc::new(ts_l3::MemoryStore::new());
        let launch = || {
            let frame = ts_wire::encode_frames(&shared_image());
            let mut rank = ranks(2, &[0], vec![vec![frame]]).pop().unwrap();
            attach_storage(&mut rank, Box::new(store.clone()), 5_000_000, 48);
            rank
        };
        let mut writer = launch();
        drain(std::slice::from_mut(&mut writer));

        // The 64-byte embedding uses two 48-byte pages in L2. Read it
        // independently so a writer and reader that both pad cannot pass.
        let mut bytes = [0u8; 64];
        let host = HostBuffer {
            base: bytes.as_mut_ptr() as usize,
            len: bytes.len(),
        };
        let ranges = [
            Range {
                offset: 0,
                size: 48,
            },
            Range {
                offset: 48,
                size: 16,
            },
        ];
        let result = store.batch_get_into(&store.keys(), host, &ranges).unwrap();
        assert_eq!(result.success, [true, true]);

        let mut reader = launch();
        reader.encode = reader
            .encode
            .with_embedding_cache(64, 8, NonZeroU64::new(48).unwrap());
        drain(std::slice::from_mut(&mut reader));
        assert_eq!(reader.log.lock().unwrap().restored, 1);
    }

    #[test]
    fn invalid_get_and_put_blocks_fail_the_encode_loop() {
        let frames = ts_wire::encode_frames(&shared_image());
        for warm in [false, true] {
            let store = Arc::new(ts_l3::MemoryStore::new());
            if warm {
                drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
            }
            let mut ranks = shared_ranks(&store, frames.clone(), &[0], 5_000_000);
            let encode = &mut ranks[0].encode;
            // Only blocks 9 and 10 are free, beyond the executor's eight
            // blocks. A cold cache submits a PUT, a warm one a GET.
            encode.cache = EmbeddingCache::new(64, 10, NonZeroU64::new(32).unwrap());
            encode.cache.shared = true;
            let _held = encode
                .cache
                .reserve(256, &mut CachePlan::default())
                .unwrap();
            encode.step(false, vec![frames.clone()]).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            let error = loop {
                if let Err(error) = encode.step(false, vec![]) {
                    break error;
                }
                assert!(encode.busy() && Instant::now() < deadline);
                std::thread::yield_now();
            };
            assert!(matches!(
                error,
                EncodeError::DataPlane(DataPlaneError(message))
                    if message.starts_with("encoder L3: Host block ") && message.contains("out of range")
            ));
        }
    }

    #[test]
    fn unretired_read_on_a_peer_stops_shared_lookups_but_preserves_local_hits() {
        use ts_l3::{HostBuffer, IoResult, Range, Store, StoreError};

        struct UnretiredReader;
        impl Store for UnretiredReader {
            fn failures_retire(&self) -> bool {
                false
            }
            fn batch_exists(&self, _: &[String]) -> Result<Vec<bool>, StoreError> {
                unreachable!("only the leader queries")
            }
            fn batch_get_into(
                &self,
                keys: &[String],
                _: HostBuffer,
                _: &[Range],
            ) -> Result<IoResult, StoreError> {
                Ok(IoResult {
                    success: vec![false; keys.len()],
                    object_failures: vec![false; keys.len()],
                    retired: false,
                })
            }
            fn batch_put_from(
                &self,
                _: &[String],
                _: HostBuffer,
                _: &[Range],
            ) -> Result<IoResult, StoreError> {
                unreachable!("only the leader publishes")
            }
            fn remove_by_prefix(&self, _: &str) -> bool {
                unreachable!()
            }
            fn close(&self) {}
        }

        let store = Arc::new(ts_l3::MemoryStore::new());
        let first = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, first.clone(), &[0], 5_000_000));
        let mut next = shared_image();
        next.bootstrap_room = 2;
        next.items[0].hash = Some(2);
        let second = ts_wire::encode_frames(&next);
        drain(&mut shared_ranks(&store, second.clone(), &[0], 5_000_000));

        let mut ranks = ranks(2, &[0, 0], vec![vec![first]]);
        let leader = attach_storage(&mut ranks[0], Box::new(store), 5_000_000, 32);
        let peer = attach_storage(&mut ranks[1], Box::new(UnretiredReader), 5_000_000, 32);
        drain(&mut ranks);
        // Two pages remain owned by the unretired GET.
        let cache = &mut ranks[1].encode.cache;
        let mut plan = CachePlan::default();
        assert!(cache.reserve(7 * 32, &mut plan).is_none());
        assert!(cache.reserve(6 * 32, &mut plan).is_some());

        next.bootstrap_room = 3;
        let queue = Arc::new(Mutex::new(VecDeque::from([vec![second]])));
        ranks[0].encode.intake = Some(Box::new(Queue(queue.clone(), ranks[0].log.clone())));
        // Hold dispatch so a tower fill cannot start a publication on TP0.
        let slots = std::mem::take(&mut ranks[0].encode.free);
        run_round(&mut ranks, false);
        run_round(&mut ranks, false);
        for rank in &ranks {
            assert!(!rank.encode.storage.as_ref().unwrap().busy());
        }
        ranks[0].encode.free = slots;
        run_round(&mut ranks, false);
        for rank in &ranks {
            assert_eq!(rank.log.lock().unwrap().batches, [vec![1], vec![2]]);
        }
        drain(&mut ranks);
        queue
            .lock()
            .unwrap()
            .push_back(vec![ts_wire::encode_frames(&next)]);
        drain(&mut ranks);
        for rank in &ranks {
            assert_eq!(rank.log.lock().unwrap().hits, [3]);
        }
        drop(ranks);
        assert!(leader.upgrade().is_none());
        assert!(peer.upgrade().is_some());
    }

    #[test]
    fn only_complete_objects_on_every_rank_bypass_the_tower() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let image = shared_image();
        let launch = || shared_ranks(&store, ts_wire::encode_frames(&image), &[0, 0], 5_000_000);
        let mut writer = launch();
        drain(&mut writer);
        assert_eq!(writer[0].log.lock().unwrap().mirrors, 1);
        assert_eq!(writer[1].log.lock().unwrap().mirrors, 0);
        assert_eq!(store.keys().len(), 2);
        let mut reader = launch();
        drain(&mut reader);
        for rank in reader {
            let log = rank.log.lock().unwrap();
            assert_eq!(log.hits, [1]);
            assert_eq!(log.restored, 1);
            assert_eq!(log.mirrors, 0);
        }
        let missing = store.keys().pop().unwrap();
        store.forget(|key| key == missing);
        let mut partial = launch();
        drain(&mut partial);
        for rank in partial {
            assert!(rank.log.lock().unwrap().hits.is_empty());
            assert_eq!(rank.sends.lock().unwrap().sent.len(), 1);
        }
        let mut other = image.clone();
        other.items[0].feature.as_mut().unwrap().shape = vec![4, 1];
        let mut different_grid =
            shared_ranks(&store, ts_wire::encode_frames(&other), &[0, 0], 5_000_000);
        drain(&mut different_grid);
        assert_eq!(store.keys().len(), 4);
    }

    #[test]
    fn shutdown_counts_the_put_submitted_in_the_stop_round() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let mut ranks = shared_ranks(
            &store,
            ts_wire::encode_frames(&shared_image()),
            &[0],
            5_000_000,
        );
        let directory = observe_cache(&mut ranks);
        let deadline = Instant::now() + Duration::from_secs(5);
        while ranks[0].log.lock().unwrap().mirrors == 0 {
            assert!(Instant::now() < deadline);
            assert!(run_round(&mut ranks, false));
        }
        // The last poll sees the D2H fence. The worker may finish the PUT
        // or reject it during shutdown, but it must report one completion.
        assert!(!run_round(&mut ranks, true));
        ranks.pop().unwrap().encode.shutdown();
        let samples = prometheus_test::samples(directory.path());
        assert!(samples
            .iter()
            .any(|row| row["name"] == "tokenspeed:l3_io_events_total"
                && row["labels"]["kind"] == "put"
                && row["labels"]["event"] == "completed"
                && row["value"] == 1.0));
    }

    #[test]
    fn ready_expiration_does_not_time_the_lookup_twice() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let frames = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        let mut reader = ranks(1, &[0], vec![vec![frames]]);
        let now = Arc::new(Mutex::new(0.0));
        let clock = now.clone();
        attach_storage_with_clock(
            &mut reader[0],
            Box::new(store),
            5_000_000,
            32,
            Arc::new(move || *clock.lock().unwrap()),
        );
        let directory = observe_cache(&mut reader);
        let slots = std::mem::take(&mut reader[0].encode.free);
        run_round(&mut reader, false); // Admit.
        for _ in 0..2 {
            run_round(&mut reader, false); // QUERY, then GET.
            wait_for_io(&mut reader[0]);
        }
        run_round(&mut reader, false); // Ready with no slot.
        let before = prometheus_test::values(directory.path());
        let sum = "tokenspeed:encoder_l3_lookup_seconds_sum";
        assert!(before[sum].as_f64().unwrap() > 0.0);
        *now.lock().unwrap() = 6.0;
        run_round(&mut reader, false);
        reader[0].encode.free = slots;
        drain(&mut reader);
        let after = prometheus_test::values(directory.path());
        // Check live gauges before the exporter removes its files.
        assert_eq!(after["tokenspeed:l3_backend_state"], 0.0);
        assert!(after["tokenspeed:l3_scheduler_resources"].is_null());
        assert_eq!(after["tokenspeed:encoder_l3_lookup_seconds_count"], 1.0);
        assert_eq!(after[sum], before[sum]);
        assert!(after["tokenspeed:encoder_l3_hits_total"].is_null());
        let samples = prometheus_test::samples(directory.path());
        assert!(samples
            .iter()
            .any(|row| row["name"] == "tokenspeed:encoder_l3_fallbacks_total"
                && row["labels"]["reason"] == "ready_timeout"
                && row["value"] == 1.0));
    }

    #[test]
    fn duplicate_images_share_the_first_query_across_batch_boundaries() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let image = shared_image();
        drain(&mut shared_ranks(
            &store,
            ts_wire::encode_frames(&image),
            &[0],
            5_000_000,
        ));

        // The first query fits a miss and a hit. A third object exhausts
        // the operation budget, but later repeats still share the first hit.
        let requests = (1..=34)
            .map(|id| {
                let mut request = image.clone();
                request.bootstrap_room = 100 + id;
                if id == 1 || id == 3 {
                    request.items[0].hash = Some(100 + id);
                }
                ts_wire::encode_frames(&request)
            })
            .collect();
        let mut ranks = ranks(34, &[0, 0], vec![requests]);
        for rank in &mut ranks {
            attach_storage(rank, Box::new(store.clone()), 5_000_000, 32);
        }
        let directory = observe_cache(&mut ranks);
        drain(&mut ranks);
        assert!(!run_round(&mut ranks, true));
        for rank in ranks {
            rank.encode.shutdown();
            let log = rank.log.lock().unwrap();
            assert_eq!(log.hits, (2..=34).filter(|&id| id != 3).collect::<Vec<_>>());
            assert_eq!(log.restored, 1);
        }
        let samples = prometheus_test::samples(directory.path());
        let value = |name: &str, labels: &[(&str, &str)]| {
            samples
                .iter()
                .find(|row| {
                    row["name"] == name
                        && labels.iter().all(|&(key, val)| row["labels"][key] == val)
                })
                .and_then(|row| row["value"].as_f64())
        };
        // One physical read per rank served 32 logical hits.
        assert_eq!(
            value("tokenspeed:encoder_cache_lookups_total", &[]),
            Some(34.0)
        );
        assert_eq!(
            value("tokenspeed:encoder_l3_lookup_seconds_count", &[]),
            Some(34.0)
        );
        assert_eq!(
            value("tokenspeed:encoder_cache_hits_total", &[]),
            Some(32.0)
        );
        assert_eq!(value("tokenspeed:encoder_l3_hits_total", &[]), Some(32.0));
        assert_eq!(value("tokenspeed:encoder_l2_hits_total", &[]), None);
        for reason in ["query_miss", "capacity"] {
            assert_eq!(
                value(
                    "tokenspeed:encoder_l3_fallbacks_total",
                    &[("reason", reason)]
                ),
                Some(1.0)
            );
        }
        for tp in ["0", "1"] {
            assert_eq!(
                value(
                    "tokenspeed:l3_io_adapter_bytes_total",
                    &[("engine_role", "encode"), ("kind", "get"), ("tp_rank", tp)]
                ),
                Some(64.0)
            );
        }
    }

    #[test]
    fn duplicate_rooms_share_a_read_and_replace_one_sided_local_hits() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let mut image = shared_image();
        let frames = ts_wire::encode_frames(&image);
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        image.bootstrap_room = 2;
        image.items[0].model_specific_data.0.push((
            "metric_has_video".into(),
            ts_wire::Tensor {
                dtype: "int64".into(),
                shape: vec![1],
                data: 1i64.to_le_bytes().to_vec().into(),
            },
        ));
        let second = ts_wire::encode_frames(&image);
        for cancel_first in [false, true] {
            let mut ranks = shared_ranks(&store, frames.clone(), &[0, 0], 5_000_000);
            ranks[0].encode.intake = Some(Box::new(Queue(
                Arc::new(Mutex::new(VecDeque::from([vec![
                    frames.clone(),
                    second.clone(),
                ]]))),
                ranks[0].log.clone(),
            )));
            run_round(&mut ranks, false);
            let key = ranks[0].encode.requests[&1].key.unwrap();
            ranks[0].encode.cache.fill(99, key, 64).unwrap();
            // The other rank only has space for one GET.
            let _held = ranks[1]
                .encode
                .cache
                .reserve(192, &mut CachePlan::default())
                .unwrap();
            if cancel_first {
                let deadline = Instant::now() + Duration::from_secs(5);
                while ranks[1]
                    .encode
                    .cache
                    .reserve(64, &mut CachePlan::default())
                    .is_some()
                {
                    assert!(Instant::now() < deadline);
                    run_round(&mut ranks, false);
                }
                ranks[1].sends.lock().unwrap().cancelled.insert(1);
            }
            drain(&mut ranks);
            for rank in ranks {
                let log = rank.log.lock().unwrap();
                assert_eq!(log.hits, if cancel_first { vec![2] } else { vec![1, 2] });
                assert_eq!(log.restored, 1);
            }
        }
    }

    #[test]
    fn restored_pages_count_until_the_host_to_device_copy_completes() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let mut rank = ranks(2, &[0], vec![]).pop().unwrap();
        attach_storage(&mut rank, Box::new(store.clone()), 5_000_000, 32);
        let mut pending = Vec::new();
        for id in 1..=4 {
            let mut request = shared_image();
            request.bootstrap_room = id;
            request.items[0].hash = Some(id);
            let frames = ts_wire::encode_frames(&request);
            drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));

            // Two pending two-page loads exhaust the four-page L3 budget.
            // Complete the first copy just in time for the fourth GET.
            if id == 4 {
                rank.log.lock().unwrap().fences.push(pending.remove(0));
            }
            rank.encode.step(false, vec![frames]).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while rank.sends.lock().unwrap().sent.len() < id as usize {
                assert!(Instant::now() < deadline);
                rank.encode.step(false, vec![]).unwrap();
                std::thread::yield_now();
            }
            pending.append(&mut rank.log.lock().unwrap().fences);
        }
        rank.log.lock().unwrap().fences = pending;
        drain(std::slice::from_mut(&mut rank));
        assert_eq!(rank.log.lock().unwrap().hits, [1, 2, 4]);
    }

    fn wait_for_io(rank: &mut Rank) {
        let storage = rank.encode.storage.as_mut().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while storage.busy() {
            assert!(Instant::now() < deadline);
            storage.poll(vec![]).unwrap();
            std::thread::yield_now();
        }
    }

    #[test]
    fn one_operation_credit_follows_the_get_until_dispatch() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let frames = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        let mut ranks = shared_ranks(&store, frames, &[0], 5_000_000);
        let slots = std::mem::take(&mut ranks[0].encode.free);
        run_round(&mut ranks, false);
        // The second image becomes queryable when the first query returns.
        let mut next = shared_image();
        next.bootstrap_room = 2;
        next.items[0].hash = Some(2);
        ranks[0]
            .encode
            .step(false, vec![ts_wire::encode_frames(&next)])
            .unwrap();
        wait_for_io(&mut ranks[0]);
        run_round(&mut ranks, false);
        wait_for_io(&mut ranks[0]);
        run_round(&mut ranks, false);
        let storage = ranks[0].encode.storage.as_ref().unwrap();
        assert_eq!(storage.vote(1), Vote::Success);
        assert_eq!(storage.vote(2), Vote::Failed(Fallback::Capacity));
        ranks[0].encode.free = slots;
        drain(&mut ranks);
        assert_eq!(ranks[0].log.lock().unwrap().hits, [1]);
    }

    #[test]
    fn cancellation_returns_read_pages_only_after_retirement() {
        use ts_wire::frames::REQ_TYPE_ENCODE_TRACKED;
        let store = Arc::new(ts_l3::MemoryStore::new());
        let frames = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        for (delays, before_poll) in [(vec![0], true), (vec![0], false), (vec![0, 0], false)] {
            let mut input = vec![
                Bytes::from_static(&[REQ_TYPE_ENCODE_TRACKED]),
                Bytes::copy_from_slice(&42u64.to_le_bytes()),
            ];
            input.extend(frames.clone());
            let mut ranks = shared_ranks(&store, input, &delays, 5_000_000);
            for rank in &mut ranks {
                rank.encode.free.clear();
            }
            run_round(&mut ranks, false);
            run_round(&mut ranks, false);
            let deadline = Instant::now() + Duration::from_secs(5);
            // The first allocation marks submission of the GET. Before
            // the next poll even a finished worker still owns its pages.
            while ranks[0]
                .encode
                .cache
                .reserve(256, &mut CachePlan::default())
                .is_some()
            {
                assert!(Instant::now() < deadline);
                run_round(&mut ranks, false);
            }
            if !before_poll {
                while ranks
                    .iter()
                    .any(|rank| rank.encode.storage.as_ref().unwrap().busy())
                {
                    assert!(Instant::now() < deadline);
                    run_round(&mut ranks, false);
                }
            }
            for rank in &mut ranks {
                assert!(rank
                    .encode
                    .cache
                    .reserve(256, &mut CachePlan::default())
                    .is_none());
            }
            if ranks.len() == 1 {
                ranks[0].encode.withdraw(&HashSet::from([42])).unwrap();
                assert_eq!(
                    ranks[0]
                        .encode
                        .cache
                        .reserve(256, &mut CachePlan::default())
                        .is_none(),
                    before_poll
                );
            } else {
                ranks[1].sends.lock().unwrap().cancelled.insert(1);
            }
            drain(&mut ranks);
            for mut rank in ranks {
                assert_eq!(rank.log.lock().unwrap().released, [1]);
                assert!(rank
                    .encode
                    .cache
                    .reserve(256, &mut CachePlan::default())
                    .is_some());
            }
        }
    }

    #[test]
    fn a_deadline_or_one_rank_short_of_pages_falls_back_on_every_rank() {
        let store = Arc::new(ts_l3::MemoryStore::new());
        let frames = ts_wire::encode_frames(&shared_image());
        drain(&mut shared_ranks(&store, frames.clone(), &[0], 5_000_000));
        for timeout in [0, 5_000_000] {
            let mut ranks = shared_ranks(&store, frames.clone(), &[0, 0], timeout);
            let directory = observe_cache(&mut ranks);
            let _busy_pages = (timeout != 0).then(|| {
                ranks[1]
                    .encode
                    .cache
                    .reserve(256, &mut CachePlan::default())
                    .unwrap()
            });
            drain(&mut ranks);
            let reason = if timeout == 0 {
                "wait_timeout"
            } else {
                "capacity"
            };
            let samples = prometheus_test::samples(directory.path());
            assert!(samples
                .iter()
                .any(|row| row["name"] == "tokenspeed:encoder_l3_fallbacks_total"
                    && row["labels"]["reason"] == reason
                    && row["value"] == 1.0));
            for rank in ranks {
                assert!(rank.log.lock().unwrap().hits.is_empty());
                assert_eq!(rank.sends.lock().unwrap().sent.len(), 1);
            }
        }
    }

    #[test]
    fn inconsistent_legacy_hits_fail_on_both_ranks() {
        let mut ranks = ranks(
            2,
            &[0, 0],
            vec![vec![request("image", 1, vec![vec![(0, 3)]])]],
        );
        ranks[0].encode.data_plane.cached_room = 1;
        assert!(run_round(&mut ranks, false));
        std::thread::scope(|scope| {
            for rank in &mut ranks {
                scope.spawn(move || {
                    let error = rank.encode.exchange(false, Vec::new()).unwrap_err();
                    assert!(
                        matches!(error, EncodeError::DataPlane(DataPlaneError(reason))
                        if reason.contains("inconsistent pre-encoded inputs"))
                    );
                });
            }
        });
    }

    #[test]
    fn wire_outputs_fail_only_their_own_rooms() {
        let output = ts_wire::Tensor {
            dtype: "float32".into(),
            shape: vec![1, 1],
            data: Bytes::from_static(&[0; 4]),
        };
        let mut main: EncodeRequest =
            ts_wire::decode_frames(&request("main", 1, vec![vec![(0, 0)]])).unwrap();
        let mut deep: EncodeRequest =
            ts_wire::decode_frames(&request("deep", 2, vec![vec![(0, 0)]])).unwrap();
        main.items[0].encoded = Some(output.clone());
        deep.items[0].encoded_deepstack = Some(output);
        let mut ranks = ranks_with_cache(
            2,
            &[0, 0],
            vec![
                ts_wire::encode_frames(&main),
                ts_wire::encode_frames(&deep),
                request("valid", 3, vec![vec![(0, 0)]]),
            ],
        );
        run(&mut ranks, 5);
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert_eq!(log.released, [1, 2]);
            assert_eq!(log.batches, [vec![3]]);
            let sends = rank.sends.lock().unwrap();
            assert_eq!(sends.failed, [1, 2]);
            assert_eq!(sends.sent[0].room, 3);
        }
    }

    #[test]
    fn a_one_sided_hit_consumes_the_tower_budget_on_every_rank() {
        let mut ranks = ranks_with_cache(
            4,
            &[0, 0],
            vec![
                request("one sided", 1, vec![vec![(0, 5)]]),
                request("miss", 2, vec![vec![(0, 5)]]),
            ],
        );
        ranks[0].encode.cache.fill(0, 1, 64).unwrap();
        run(&mut ranks, 6);
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.hits.is_empty());
            assert_eq!(log.batches, [vec![1], vec![2]]);
        }
    }

    #[test]
    fn a_device_hit_and_a_host_hit_agree_without_an_extra_round() {
        let mut ranks = ranks_with_cache(
            4,
            &[0, 0],
            vec![
                request("miss", 1, vec![vec![(0, 5)]]),
                request("hit", 2, vec![vec![(0, 5)]]),
            ],
        );
        for rank in &mut ranks {
            rank.encode.cache.fill(0, 2, 64).unwrap();
        }
        ranks[1].encode.cache.fill(0, 3, 64).unwrap();
        let directory = observe_cache(&mut ranks);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        let values = prometheus_test::values(directory.path());
        assert_eq!(values["tokenspeed:encoder_l2_hits_total"], 1.0);
        assert_eq!(values["tokenspeed:encoder_cache_hits_total"], 1.0);
        assert!(values["tokenspeed:encoder_l3_hits_total"].is_null());
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert_eq!(log.hits, [2]);
            assert_eq!(log.batches, [vec![1, 2]]);
        }
    }

    #[test]
    fn waiting_hits_do_not_pin_tensors_or_change_residency() {
        let mut ranks = ranks_with_cache(
            1,
            &[0, 0],
            vec![
                request("host", 1, vec![vec![(0, 3)]]),
                request("device", 2, vec![vec![(0, 3)]]),
            ],
        );
        for rank in &mut ranks {
            rank.encode.cache.fill(0, 1, 64).unwrap();
            rank.encode.cache.fill(0, 2, 64).unwrap();
        }
        ranks[1].sends.lock().unwrap().unready.extend([1, 2]);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            assert!(rank.log.lock().unwrap().hits.is_empty());
        }
        // A single rank loses the Host entry before the destinations open.
        // Every rank must run the tower for it. The cancelled hit never loads.
        ranks[1].encode.cache.fill(0, 3, 64).unwrap();
        ranks[1].sends.lock().unwrap().unready.clear();
        ranks[0].sends.lock().unwrap().cancelled.insert(2);
        run(&mut ranks, 4);
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.hits.is_empty());
            assert_eq!(log.batches, [vec![1]]);
            assert_eq!(log.released, [2]);
        }
    }

    #[test]
    fn a_host_hit_waits_for_a_free_send_slot_on_every_rank() {
        let mut ranks = ranks_with_cache(
            1,
            &[0, 2],
            vec![
                request("device", 1, vec![vec![(0, 3)]]),
                request("host", 2, vec![vec![(0, 3)]]),
            ],
        );
        for rank in &mut ranks {
            rank.encode.cache.fill(0, 2, 64).unwrap();
            rank.encode.cache.fill(0, 1, 64).unwrap();
        }
        // Rank zero's slot is free before rank one's.
        for _ in 0..4 {
            assert!(run_round(&mut ranks, false));
        }
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert_eq!(log.hits, [1]);
            assert_eq!(log.batches, [vec![1]]);
        }
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert_eq!(log.hits, [1, 2]);
            assert_eq!(log.batches, [vec![1], vec![2]]);
        }
    }

    #[test]
    fn a_deferred_miss_can_hit_a_completed_forward() {
        let mut ranks = ranks_with_cache(
            2,
            &[0],
            vec![
                request("first", 1, vec![vec![(0, 5)]]),
                request_with_hash("repeat", 2, 1, vec![vec![(0, 5)]]),
                request("other", 3, vec![vec![(0, 5)]]),
            ],
        );
        // Two six-row misses exceed the ten-row budget. The first one's
        // completed output lets the repeat share a batch with the next miss.
        run(&mut ranks, 5);
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.hits, [2]);
        assert_eq!(log.batches, [vec![1], vec![2, 3]]);
    }

    #[test]
    fn forwards_keep_admission_order_within_their_budgets() {
        let rounds = vec![
            vec![
                // Six rows each: two would pass the ten-row budget.
                request("a", 1, vec![vec![(0, 5)]]),
                request("b", 2, vec![vec![(0, 5)]]),
                request("c", 3, vec![vec![(0, 1)]]),
            ],
            vec![request("hit", 1000, vec![vec![(0, 99)]])],
        ];
        let mut ranks = ranks(8, &[0], rounds);
        run(&mut ranks, 10);
        let log = ranks[0].log.lock().unwrap();
        // Round one: a alone (b would pass the budget); round two: b and c
        // under the budget, then the hit, which skips the tower but not the
        // queue.
        assert_eq!(log.batches, [vec![1], vec![2, 3, 4]]);
    }

    #[test]
    fn a_cache_hit_does_not_overtake_an_earlier_miss_when_the_ring_is_bounded() {
        // One send slot and one receive slot: the miss admitted first must
        // transfer first. A hit taking the slot would hold it until the
        // receiver gives the hit a slot, and the receiver gives its only
        // slot to the miss until it lands.
        let rounds = vec![vec![
            request("miss", 1, vec![vec![(0, 5)]]),
            request("hit", 1000, vec![vec![(0, 99)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        run(&mut ranks, 8);
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![1], vec![2]]);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [1, 1000]
        );
        assert_eq!(ranks[0].encode.free.len(), 1);
    }

    #[test]
    fn an_item_waits_for_its_prefill_destinations_before_it_takes_a_send_slot() {
        // The prefill side's grammar queue can stage the hit first although
        // it arrived second. The miss has no destination yet and must not
        // take the only send slot: the hit's receive slot would then wait on
        // that slot while the miss waited on the hit's receive slot.
        let rounds = vec![vec![
            request("miss", 1, vec![vec![(0, 5)]]),
            request("hit", 1000, vec![vec![(0, 99)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        ranks[0].sends.lock().unwrap().unready.insert(1);
        // The first round admits both and nothing is ready yet; the second
        // hands over the hit only.
        assert!(run_round(&mut ranks, false));
        assert!(ranks[0].log.lock().unwrap().batches.is_empty());
        assert!(run_round(&mut ranks, false));
        assert_eq!(ranks[0].log.lock().unwrap().batches, [vec![2]]);
        ranks[0].sends.lock().unwrap().unready.remove(&1);
        assert!(run_round(&mut ranks, false));
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![2], vec![1]]);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [1000, 1]
        );
    }

    #[test]
    fn a_send_waits_until_every_rank_sees_the_prefill_destinations() {
        // The send slots are agreed on every rank, so a batch may only hold
        // admissions every rank can hand over.
        let rounds = vec![vec![request("a", 1, vec![vec![(0, 5)]])]];
        let mut ranks = ranks(1, &[0, 0], rounds);
        ranks[1].sends.lock().unwrap().unready.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        assert!(ranks
            .iter()
            .all(|rank| rank.log.lock().unwrap().batches.is_empty()));
        ranks[1].sends.lock().unwrap().unready.remove(&1);
        assert!(run_round(&mut ranks, false));
        assert!(ranks
            .iter()
            .all(|rank| rank.log.lock().unwrap().batches == [vec![1]]));
    }

    #[test]
    fn an_expired_item_is_failed_without_taking_a_send_slot() {
        // The prefill ranks never asked for the first item. It must fail and
        // leave the queue instead of parking on the only send slot ahead of a
        // request that can transfer.
        let rounds = vec![vec![
            request("stale", 1, vec![vec![(0, 5)]]),
            request("live", 2, vec![vec![(0, 5)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        ranks[0].sends.lock().unwrap().expired.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![2]]);
        assert_eq!(log.released, [1]);
        drop(log);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(sends.failed, [1]);
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [2]
        );
    }

    #[test]
    fn a_room_one_rank_timed_out_is_failed_on_every_rank() {
        // Rank 0 has every destination, rank 1 never got one: the item can no
        // longer be written on every rank, so every rank fails it and neither
        // takes a send slot.
        let rounds = vec![vec![request("a", 1, vec![vec![(0, 5)]])]];
        let mut ranks = ranks(1, &[0, 0], rounds);
        ranks[1].sends.lock().unwrap().expired.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.batches.is_empty(), "the timed-out room took a forward");
            assert_eq!(log.released, [1]);
            drop(log);
            assert_eq!(rank.sends.lock().unwrap().failed, [1]);
        }
    }

    #[test]
    fn a_cancelled_item_is_dropped_without_taking_a_send_slot() {
        // The prefill ranks cancelled the first room before it was handed
        // over: its rows would only be thrown away, so the loop drops the
        // admission instead of running the tower and leasing a send slot.
        let rounds = vec![vec![
            request("cancelled", 1, vec![vec![(0, 5)]]),
            request("live", 2, vec![vec![(0, 5)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        ranks[0].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![2]]);
        assert_eq!(log.released, [1]);
        drop(log);
        let sends = ranks[0].sends.lock().unwrap();
        assert!(sends.failed.is_empty(), "a cancelled room was failed");
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [2]
        );
    }

    #[test]
    fn a_cancelled_room_is_dropped_even_as_a_duplicate() {
        // The gateway's retry names the same room, which is already
        // tombstoned, so `begin` fails on every rank and both admissions are
        // duplicates. Neither may run the tower or take a send slot.
        let rounds = vec![vec![
            request("first", 1, vec![vec![(0, 5)]]),
            request("retry", 1, vec![vec![(0, 5)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        ranks[0].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        let log = ranks[0].log.lock().unwrap();
        assert!(
            log.batches.is_empty(),
            "a cancelled room ran a forward: {:?}",
            log.batches
        );
        assert_eq!(log.released, [1, 2]);
    }

    #[test]
    fn a_duplicate_of_a_room_cancelled_on_one_rank_is_dropped_on_every_rank() {
        // The retry's room is tombstoned on rank 0, where `begin` refuses
        // both admissions, while rank 1 holds the owner. The dropped union
        // must take both admissions out before the batch on every rank; only
        // rank 1's owning admission fails the room.
        let rounds = vec![vec![
            request("first", 1, vec![vec![(0, 5)]]),
            request("retry", 1, vec![vec![(0, 5)]]),
        ]];
        let mut ranks = ranks(1, &[0, 0], rounds);
        ranks[0].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.batches.is_empty(), "a cancelled room ran a forward");
            assert_eq!(log.released, [1, 2]);
        }
        assert!(ranks[0].sends.lock().unwrap().failed.is_empty());
        assert_eq!(ranks[1].sends.lock().unwrap().failed, [1]);
    }

    #[test]
    fn a_queued_duplicate_is_dropped_once_its_room_concludes() {
        // One send slot: the owner is batched alone and its room concludes
        // before the duplicate can be batched. The duplicate must not stay
        // queued once the sender has reclaimed the room.
        let rounds = vec![vec![
            request("owner", 1, vec![vec![(0, 2)]]),
            request("retry", 1, vec![vec![(0, 2)]]),
        ]];
        let mut ranks = ranks(1, &[0], rounds);
        run(&mut ranks, 8);
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![1]]);
        assert_eq!(log.released, [2]);
        drop(log);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [1]
        );
        assert_eq!(ranks[0].encode.free.len(), 1);
    }

    #[test]
    fn a_duplicate_waits_with_its_room_before_joining_the_batch() {
        // The retry's room is not ready yet: the duplicate stays out of the
        // ready set (and so out of the exchange payload) until it is, then
        // it joins the batch and is discarded without being sent.
        let rounds = vec![vec![
            request("owner", 1, vec![vec![(0, 2)]]),
            request("retry", 1, vec![vec![(0, 2)]]),
        ]];
        let mut ranks = ranks(4, &[0], rounds);
        ranks[0].sends.lock().unwrap().unready.insert(1);
        // The first round admits them; the next one computes readiness and
        // must still leave the duplicate out while the room is not ready.
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        assert!(ranks[0].log.lock().unwrap().batches.is_empty());
        ranks[0].sends.lock().unwrap().unready.remove(&1);
        assert!(run_round(&mut ranks, false));
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![1, 2]]);
        drop(log);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [1]
        );
    }

    #[test]
    fn a_room_cancelled_on_one_rank_is_dropped_on_every_rank() {
        // Rank 1's prefill rank cancelled the room while rank 0 still waits.
        // The item can no longer be written everywhere, so every rank drops
        // its admission and neither takes a send slot; only the rank whose
        // room is still open is failed.
        let rounds = vec![vec![request("a", 1, vec![vec![(0, 5)]])]];
        let mut ranks = ranks(1, &[0, 0], rounds);
        ranks[1].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.batches.is_empty(), "the cancelled room took a forward");
            assert_eq!(log.released, [1]);
        }
        assert_eq!(ranks[0].sends.lock().unwrap().failed, [1]);
        assert!(ranks[1].sends.lock().unwrap().failed.is_empty());
    }

    #[test]
    fn a_duplicate_admission_that_times_out_leaves_its_room_alone() {
        // The same room already completed on rank 1 and is still in flight on
        // rank 0, so the retried request is a duplicate on rank 0 and a new
        // room on rank 1. When the retry times out, only rank 1 fails its
        // room: the duplicate must not cancel rank 0's original transfer.
        let rounds = vec![vec![request("retry", 7, vec![vec![(0, 5)]])]];
        let mut ranks = ranks(1, &[0, 0], rounds);
        ranks[0].sends.lock().unwrap().begun.insert(7);
        ranks[1].sends.lock().unwrap().expired.insert(7);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        assert!(ranks[0].sends.lock().unwrap().failed.is_empty());
        assert_eq!(ranks[1].sends.lock().unwrap().failed, [7]);
        for rank in &ranks {
            let log = rank.log.lock().unwrap();
            assert!(log.batches.is_empty());
            assert_eq!(log.released, [1]);
        }
    }

    #[test]
    fn a_batch_whose_row_sum_does_not_fit_an_i64_splits() {
        // Each request's row count alone fills an i64; adding the second one
        // must not wrap into a batch that passes the budget.
        let rounds = vec![vec![
            request("huge-a", 1, vec![vec![(0, i64::MAX - 1)]]),
            request("huge-b", 2, vec![vec![(0, i64::MAX - 1)]]),
        ]];
        let mut ranks = ranks(2, &[0], rounds);
        run(&mut ranks, 6);
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.batches, [vec![1], vec![2]]);
    }

    #[test]
    fn registration_uses_the_minimum_of_each_limit_across_tp() {
        let ranks = ranks(1, &[0, 0], vec![]);
        let workers: Vec<_> = ranks
            .into_iter()
            .enumerate()
            .map(|(i, rank)| {
                std::thread::spawn(move || {
                    let mut encoder = rank.encode;
                    let local = InputLimits {
                        items: 1 + i,
                        bytes: u64::MAX - i as u64,
                    };
                    local.common(&mut encoder.mesh, &encoder.group).unwrap()
                })
            })
            .collect();
        for worker in workers {
            assert_eq!(
                worker.join().unwrap(),
                InputLimits {
                    items: 1,
                    bytes: u64::MAX - 1
                }
            );
        }
    }

    #[test]
    fn tracked_inputs_wait_for_every_forward_thread_and_withdraw_only_their_own_room() {
        use ts_wire::frames::{REQ_TYPE_ENCODE_TRACKED, REQ_TYPE_ENCODE_WITHDRAW};
        let tracked = |ticket: u64, room| {
            let mut frames = vec![
                Bytes::from_static(&[REQ_TYPE_ENCODE_TRACKED]),
                Bytes::copy_from_slice(&ticket.to_le_bytes()),
            ];
            frames.extend(request("image", room, vec![vec![(0, 3)]]));
            frames
        };
        let withdraw = |ticket: u64| {
            vec![
                Bytes::from_static(&[REQ_TYPE_ENCODE_WITHDRAW]),
                Bytes::copy_from_slice(&ticket.to_le_bytes()),
            ]
        };
        let mut ranks = ranks(
            2,
            &[0, 0],
            vec![
                vec![
                    tracked(10, 1),
                    tracked(10, 1),
                    tracked(11, 2),
                    tracked(12, 3),
                ],
                vec![tracked(11, 2), tracked(13, 4), withdraw(11), withdraw(11)],
            ],
        );
        for rank in &mut ranks {
            rank.encode.inputs = InputBudget::new(InputLimits {
                items: 2,
                bytes: 4096,
            });
            rank.sends.lock().unwrap().unready.insert(2);
        }
        ranks[1].encode.data_plane.retiring = Some(Vec::new());
        run(&mut ranks, 4);
        // Only the refusal can be acknowledged without rank 1's forward.
        // The second refusal fits neither rank and relays only its room.
        assert_eq!(ranks[0].log.lock().unwrap().receipts, [12, 13]);
        assert_eq!(ranks[0].encode.inputs.used().items, 0);
        assert_eq!(ranks[1].encode.inputs.used().items, 2);
        ranks[1].encode.data_plane.retiring = None;
        run(&mut ranks, 2);
        let mut tickets = ranks[0].log.lock().unwrap().receipts.clone();
        tickets.sort_unstable();
        assert_eq!(tickets, [10, 11, 12, 13]);
        assert!(ranks[1].log.lock().unwrap().receipts.is_empty());
        for rank in ranks {
            let sends = rank.sends.lock().unwrap();
            assert_eq!(sends.failed, [3, 4, 2]);
            assert_eq!(sends.sent.len(), 1);
            assert_eq!(sends.sent[0].room, 1);
        }
    }

    #[test]
    fn full_input_queue_preserves_the_owner_and_waits_for_the_slowest_rank() {
        let item = |room| request("image", room, vec![vec![(0, 3)]]);
        let mut ranks = ranks(
            2,
            &[0, 0],
            vec![
                vec![item(1), item(1), item(2)],
                vec![],
                vec![item(3)],
                vec![item(4)],
            ],
        );
        for rank in &mut ranks {
            rank.encode.inputs = InputBudget::new(InputLimits {
                items: 1,
                bytes: 4096,
            });
            rank.sends.lock().unwrap().unready.insert(1);
        }
        assert!(run_round(&mut ranks, false));
        for rank in &ranks {
            let sends = rank.sends.lock().unwrap();
            assert!(sends.begun.contains(&1));
            assert_eq!(sends.failed, [2]);
        }

        // Cancellation is collective, but rank 1's forward thread still
        // holds the pixels after the queue is empty on both ranks.
        ranks[1].encode.data_plane.retiring = Some(Vec::new());
        ranks[0].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        assert_eq!(ranks[0].encode.inputs.used().items, 0);
        assert_eq!(ranks[1].encode.inputs.used().items, 1);
        ranks[1].encode.data_plane.retiring = None;
        run(&mut ranks, 3);
        for rank in ranks {
            assert_eq!(rank.log.lock().unwrap().admitted, [1, 2]);
            let sends = rank.sends.lock().unwrap();
            assert!(sends.failed.contains(&3));
            assert_eq!(sends.sent.len(), 1);
            assert_eq!(sends.sent[0].room, 4);
            assert_eq!(rank.encode.inputs.used().bytes, 0);
        }
    }

    #[test]
    fn input_bytes_include_inline_frames_and_return_before_send_retirement() {
        let video = |room, bytes| {
            let mut item: EncodeRequest =
                ts_wire::decode_frames(&request("video", room, vec![vec![(0, 2)]])).unwrap();
            item.items[0].feature = Some(ts_wire::Tensor {
                shape: vec![bytes],
                dtype: "uint8".to_owned(),
                data: Bytes::from(vec![0; bytes as usize]),
            });
            ts_wire::encode_frames(&item)
        };
        let full = video(2, 1 << 20);
        let bytes = full.iter().map(|frame| frame.len() as u64).sum();
        let mut ranks = ranks(
            2,
            &[20, 20],
            vec![
                vec![video(1, (1 << 20) + 1), full, video(3, 1)],
                vec![],
                vec![video(4, 1 << 20)],
            ],
        );
        ranks[0].encode.inputs = InputBudget::new(InputLimits { items: 8, bytes });
        assert!(run_round(&mut ranks, false));
        assert_eq!(
            ranks[0].encode.inputs.used(),
            InputLimits { items: 1, bytes }
        );
        run(&mut ranks, 4);
        for rank in &ranks {
            let sends = rank.sends.lock().unwrap();
            assert_eq!(sends.failed, [1, 3]);
            assert_eq!(
                sends.sent.iter().map(|c| c.room).collect::<Vec<_>>(),
                [2, 4]
            );
            assert!(sends.concluded.is_empty());
        }
        assert_eq!(ranks[0].encode.inputs.used().bytes, 0);
    }

    #[cfg(target_os = "linux")]
    fn shm_input(prefix: &str) -> (tempfile::NamedTempFile, EncodeRequest) {
        let file = tempfile::Builder::new()
            .prefix(prefix)
            .rand_bytes(8)
            .tempfile_in("/dev/shm")
            .unwrap();
        file.as_file().set_len(8192).unwrap();
        let mut req: EncodeRequest =
            ts_wire::decode_frames(&request("video", 1, vec![vec![(0, 2)]])).unwrap();
        req.items[0].feature_shm = Some(ts_wire::ShmTensorHandle {
            shm_name: file
                .path()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned(),
            shape: vec![4096],
            dtype: "half".into(),
        });
        (file, req)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shutdown_discards_the_final_round_and_backlog_but_preserves_leased_pixels() {
        let (held, request) = shm_input("tsenc_");
        let (last, second) = shm_input("tsenc_");
        let (queued, third) = shm_input("tsenc_");
        let original = ts_wire::encode_frames(&request);
        let mut ranks = ranks(
            1,
            &[0, 0],
            vec![
                vec![original.clone()],
                vec![ts_wire::encode_frames(&second)],
                vec![original, ts_wire::encode_frames(&third)],
            ],
        );
        ranks[0].sends.lock().unwrap().unready.insert(1);
        assert!(run_round(&mut ranks, false));
        std::thread::scope(|scope| {
            for rank in &mut ranks {
                scope.spawn(move || rank.encode.run(&AtomicBool::new(true)).unwrap());
            }
        });
        assert!(held.path().exists());
        assert!(!last.path().exists());
        assert!(!queued.path().exists());
        for rank in ranks {
            assert_eq!(rank.log.lock().unwrap().admitted, [1]);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn refusing_a_retry_preserves_pixels_until_the_forward_thread_opens_them() {
        let (file, req) = shm_input("psm_");
        let original = ts_wire::encode_frames(&req);
        let mut ranks = ranks(
            1,
            &[0, 0],
            vec![
                vec![original.clone(), original.clone()],
                vec![original.clone()],
                vec![original],
            ],
        );
        for rank in &mut ranks {
            rank.encode.inputs = InputBudget::new(InputLimits {
                items: 1,
                bytes: 16384,
            });
            rank.sends.lock().unwrap().unready.insert(1);
            rank.encode.data_plane.retiring = Some(vec![]);
        }
        assert!(run_round(&mut ranks, false));
        assert!(file.path().exists());
        for rank in &ranks {
            assert!(rank.sends.lock().unwrap().failed.is_empty());
            assert_eq!(rank.log.lock().unwrap().admitted, [1]);
            assert!(rank.encode.inputs.used().bytes > 8192);
        }
        ranks[0].sends.lock().unwrap().cancelled.insert(1);
        assert!(run_round(&mut ranks, false));
        assert!(run_round(&mut ranks, false));
        assert!(file.path().exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn oversized_shm_input_is_unlinked_without_admission() {
        use std::os::unix::fs::PermissionsExt;

        let (file, req) = shm_input("psm_");
        let (other, mut custom) = shm_input("tsimg_camera_");
        other
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o644))
            .unwrap();
        custom.bootstrap_room = 2;
        let (scheduler, mut shared) = shm_input("tsimg_v1_");
        shared.bootstrap_room = 3;
        let (link, mut attached) = shm_input("tsimg_attached_");
        attached.bootstrap_room = 4;
        let mut ranks = ranks(
            1,
            &[0, 0],
            vec![vec![
                ts_wire::encode_frames(&req),
                ts_wire::encode_frames(&custom),
                ts_wire::encode_frames(&shared),
                ts_wire::encode_frames(&attached),
            ]],
        );
        for rank in &mut ranks {
            rank.encode.inputs = InputBudget::new(InputLimits {
                items: 8,
                bytes: 4096,
            });
        }
        assert!(run_round(&mut ranks, false));
        for rank in ranks {
            assert_eq!(rank.sends.lock().unwrap().failed, [1, 2, 3, 4]);
            assert!(rank.log.lock().unwrap().admitted.is_empty());
            assert_eq!(rank.encode.inputs.used().items, 0);
        }
        assert!(!file.path().exists());
        assert!(!other.path().exists());
        assert!(scheduler.path().exists());
        assert!(link.path().exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn new_pixels_can_reuse_a_consumed_name_while_prefill_waits() {
        let (file, mut req) = shm_input("producer_");
        let first = ts_wire::encode_frames(&req);
        req.bootstrap_room = 2;
        let mut ranks = ranks(
            1,
            &[0, 0],
            vec![vec![first], vec![ts_wire::encode_frames(&req)]],
        );
        for rank in &mut ranks {
            rank.sends.lock().unwrap().unready.insert(1);
        }
        assert!(run_round(&mut ranks, false));
        // Simulate consume() unlinking the first publication.
        std::fs::remove_file(file.path()).unwrap();
        let replacement = std::fs::File::create_new(file.path()).unwrap();
        replacement.set_len(8192).unwrap();
        assert!(run_round(&mut ranks, false));
        for rank in ranks {
            assert_eq!(rank.encode.inputs.used().items, 2);
            assert_eq!(rank.log.lock().unwrap().admitted, [1, 2]);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn invalid_published_tensor_releases_its_segment() {
        let name = format!("psm_{:08x}", std::process::id());
        let file = tempfile::Builder::new()
            .prefix(&name)
            .rand_bytes(0)
            .tempfile_in("/dev/shm")
            .unwrap();
        file.as_file().set_len(64).unwrap();
        let mut req: EncodeRequest =
            ts_wire::decode_frames(&request("invalid", 1, vec![vec![(0, 2)]])).unwrap();
        req.items[0].feature_shm = Some(ts_wire::ShmTensorHandle {
            shm_name: name,
            dtype: "unknown".into(),
            shape: vec![64],
        });
        let mut ranks = ranks(1, &[0], vec![vec![ts_wire::encode_frames(&req)]]);
        assert!(run_round(&mut ranks, false));
        assert_eq!(ranks[0].sends.lock().unwrap().failed, [1]);
        assert!(!file.path().exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_late_retry_of_refused_pixels_never_reaches_the_data_plane() {
        let (file, req) = shm_input("psm_");
        let retry = ts_wire::encode_frames(&req);
        let good = request("next", 2, vec![vec![(0, 3)]]);
        let mut ranks = ranks(1, &[0, 0], vec![vec![retry.clone()], vec![retry, good]]);
        ranks[1].encode.inputs = InputBudget::new(InputLimits {
            items: 1,
            bytes: 4096,
        });
        assert!(run_round(&mut ranks, false));
        assert!(!file.path().exists());
        ranks[1].encode.inputs = InputBudget::new(InputLimits::default());
        run(&mut ranks, 4);
        for rank in ranks {
            assert_eq!(rank.log.lock().unwrap().admitted, [1]);
            assert_eq!(rank.sends.lock().unwrap().sent[0].room, 2);
        }
    }

    #[test]
    fn refused_and_failed_items_free_their_slots() {
        let rounds = vec![vec![
            // Two items in one request: refused, its room failed.
            request("two", 7, vec![vec![(0, 1)], vec![(2, 3)]]),
            // Does not fit its slot: failed after the forward.
            request("big", 13, vec![vec![(0, 1)]]),
            request("ok", 21, vec![vec![(0, 1)]]),
            // The same room again: embedded, not sent.
            request("again", 21, vec![vec![(0, 1)]]),
            // A reversed or negative range is malformed, not a zero-row
            // item.
            request("reversed", 8, vec![vec![(5, 4)]]),
            request("negative", 9, vec![vec![(-1, 1)]]),
        ]];
        let mut ranks = ranks(4, &[0], rounds);
        run(&mut ranks, 10);
        let log = ranks[0].log.lock().unwrap();
        assert_eq!(log.admitted, [1, 2, 3, 4, 5, 6]);
        assert_eq!(log.released, [1, 5, 6]);
        assert_eq!(log.batches, [vec![2, 3, 4]]);
        let sends = ranks[0].sends.lock().unwrap();
        assert_eq!(sends.failed, [7, 8, 9, 13]);
        assert_eq!(
            sends
                .sent
                .iter()
                .map(|chunk| chunk.room)
                .collect::<Vec<_>>(),
            [21]
        );
        assert_eq!(ranks[0].encode.free.len(), 4);
        assert!(!ranks[0].encode.busy());
        assert_eq!(ranks[0].encode.inputs.used().items, 0);
    }

    #[test]
    fn queue_time_excludes_data_plane_admission_but_request_time_includes_it() {
        use ts_metrics::{EncoderMetrics, EngineLabels, Exporter, MetricsConfig};

        let directory = std::env::temp_dir().join(format!(
            "ts-epd-queue-time-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let exporter = Exporter::new(&MetricsConfig {
            prometheus_dir: Some(directory.clone()),
            relay_endpoint: None,
        })
        .unwrap();
        let metrics = Arc::new(EncoderMetrics::new(
            &exporter,
            &EngineLabels {
                model_name: "encoder".to_owned(),
                app_key: "test.encoder".to_owned(),
                dp_rank: 0,
            },
        ));
        let rounds = vec![vec![request("delayed-admission", 1, vec![vec![(0, 3)]])]];
        let mut ranks = ranks(2, &[0], rounds);
        ranks[0].encode.data_plane.admit_delay = Duration::from_millis(100);
        ranks[0].encode.metrics = Some(metrics);
        run(&mut ranks, 5);

        let values = prometheus_test::values(&directory);
        let queue_time = values["tokenspeed:encoder_queue_time_seconds_sum"]
            .as_f64()
            .unwrap();
        let request_time = values["tokenspeed:encoder_request_time_seconds_sum"]
            .as_f64()
            .unwrap();
        assert!(
            queue_time < 0.05,
            "data-plane admission delay leaked into queue time: {queue_time}s"
        );
        assert!(
            request_time >= 0.08,
            "request time omitted the data-plane admission delay: {request_time}s"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn encoder_metrics_count_items_once_and_keep_transfer_failures_separate() {
        use ts_metrics::{EncoderMetrics, EngineLabels, Exporter, MetricsConfig};

        let directory = std::env::temp_dir().join(format!(
            "ts-epd-metrics-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let exporter = Exporter::new(&MetricsConfig {
            prometheus_dir: Some(directory.clone()),
            relay_endpoint: None,
        })
        .unwrap();
        let metrics = Arc::new(EncoderMetrics::new(
            &exporter,
            &EngineLabels {
                model_name: "encoder".to_owned(),
                app_key: "test.encoder".to_owned(),
                dp_rank: 0,
            },
        ));
        let mut invalid: EncodeRequest =
            ts_wire::decode_frames(&request("invalid-tensor", 14, vec![vec![(0, 1)]])).unwrap();
        invalid.items[0].feature_shm = Some(ts_wire::ShmTensorHandle {
            shm_name: String::new(),
            shape: vec![8],
            dtype: "unknown".into(),
        });
        let rounds = vec![vec![
            ts_wire::encode_frames(&invalid),
            // One image with two token spans is still one image item.
            request("one-image-two-spans", 1, vec![vec![(0, 1), (2, 3)]]),
            // A malformed multi-item room is rejected before any transfer.
            request(
                "invalid-multiple-items",
                2,
                vec![vec![(0, 1)], vec![(2, 3)]],
            ),
            // Reusing a live room is counted as a duplicate.
            request("duplicate-room", 1, vec![vec![(0, 3)]]),
            // This item fails its send slot while ring-copying.
            request("failed-item", 13, vec![vec![(0, 3)]]),
            // The fake device's only whole-item cache hit.
            request("cache-hit", 1000, vec![vec![(0, 3)]]),
            request("over-limit", 15, vec![vec![(0, 1)]]),
            vec![Bytes::from_static(b"invalid msgpack")],
        ]];
        let mut ranks = ranks(8, &[0, 2], rounds);
        ranks[0].encode.metrics = Some(metrics);
        ranks[0].encode.inputs = InputBudget::new(InputLimits {
            items: 5,
            bytes: 4096,
        });
        run(&mut ranks, 30);

        let values = prometheus_test::values(&directory);
        for (name, expected) in [
            ("requests_total", 8.0),
            ("overloaded_requests_total", 1.0),
            ("pending_items", 0.0),
            ("pending_bytes", 0.0),
            ("invalid_requests_total", 3.0),
            ("duplicate_requests_total", 1.0),
            ("encoded_requests_total", 2.0),
            ("failed_requests_total", 1.0),
            ("image_count_count", 7.0),
            ("image_count_sum", 8.0),
            ("cache_lookups_total", 4.0),
            ("cache_hits_total", 1.0),
            ("execution_time_seconds_count", 3.0),
            ("request_time_seconds_count", 3.0),
            ("queue_length", 0.0),
            ("running_requests", 0.0),
            ("sending_requests", 0.0),
        ] {
            assert_eq!(
                values[format!("tokenspeed:encoder_{name}")].as_f64(),
                Some(expected),
                "{name}"
            );
        }
        assert!(
            !values
                .as_object()
                .unwrap()
                .contains_key("tokenspeed:encoder_transfer_failures_total"),
            "an encode/ring-copy failure must not create a transfer failure"
        );
    }

    #[test]
    fn encode_metrics_count_items_and_separate_transfer_failures() {
        use ts_metrics::{EncoderMetrics, EngineLabels, Exporter, MetricsConfig};

        let directory = std::env::temp_dir().join(format!(
            "ts-epd-metrics-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let exporter = Exporter::new(&MetricsConfig {
            prometheus_dir: Some(directory.clone()),
            relay_endpoint: None,
        })
        .unwrap();
        let metrics = Arc::new(EncoderMetrics::new(
            &exporter,
            &EngineLabels {
                model_name: "encoder".to_owned(),
                app_key: "test.encoder".to_owned(),
                dp_rank: 0,
            },
        ));
        let rounds = vec![vec![
            request("one-image-two-spans", 1, vec![vec![(0, 1), (2, 3)]]),
            request(
                "invalid-multiple-items",
                2,
                vec![vec![(0, 1)], vec![(2, 3)]],
            ),
            request("duplicate-room", 1, vec![vec![(0, 3)]]),
            request("failed-copy", 13, vec![vec![(0, 3)]]),
            request("cache-hit", 1000, vec![vec![(0, 3)]]),
            vec![Bytes::from_static(b"invalid msgpack")],
        ]];
        let mut ranks = ranks(8, &[0, 2], rounds);
        ranks[0].encode.metrics = Some(metrics);
        run(&mut ranks, 30);
        let values = prometheus_test::values(&directory);
        for (name, expected) in [
            ("requests_total", 6.0),
            ("invalid_requests_total", 2.0),
            ("duplicate_requests_total", 1.0),
            ("encoded_requests_total", 2.0),
            ("failed_requests_total", 1.0),
            ("image_count_count", 5.0),
            ("image_count_sum", 6.0),
            ("cache_lookups_total", 4.0),
            ("cache_hits_total", 1.0),
            ("execution_time_seconds_count", 3.0),
            ("request_time_seconds_count", 3.0),
            ("queue_length", 0.0),
            ("running_requests", 0.0),
            ("sending_requests", 0.0),
        ] {
            assert_eq!(
                values[format!("tokenspeed:encoder_{name}")].as_f64(),
                Some(expected),
                "{name}"
            );
        }
        assert!(!values
            .as_object()
            .unwrap()
            .contains_key("tokenspeed:encoder_transfer_failures_total"));
    }
}
