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

//! An encode rank's sender of the embeddings it computes.
//!
//! The rank registers with its node's bootstrap server; each prefill rank
//! that pulls from it registers once (no state is kept for that) and asks
//! for each item's rows ([`TransferInfo`]). One thread applies those
//! messages and expires what waited too long; workers write each ready
//! room's rows to every prefill rank of its block and push each a status.
//! The scheduling loop names a room when its request arrives
//! ([`EmbeddingSender::begin`]), hands over the item's rows once they sit in
//! their send slot ([`EmbeddingSender::send`]), and learns which rooms
//! concluded, whose slots it then reuses.

use std::{
    collections::{HashMap, HashSet},
    net::{IpAddr, SocketAddr},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, MutexGuard,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use serde_json::json;

use super::{http_data, is_registration, Reply, TransferInfo};
use crate::{
    control::{EmbeddingChunk, EmbeddingSender, Readiness},
    http, net,
    status::TransferPoll,
    Copy, PeerConfig, StartError, Transport,
};

/// How often the message thread checks for shutdown and expiry.
const SOCKET_POLL: Duration = Duration::from_millis(100);

/// How long the rank keeps trying to register with the bootstrap server,
/// which rank 0 may still be starting.
const REGISTER_ATTEMPTS: usize = 60;
const REGISTER_RETRY: Duration = Duration::from_millis(500);

/// What an encode rank's sender starts from.
#[derive(Debug, Clone)]
pub struct SenderConfig {
    /// The transfer engine; its regions are the send slots.
    pub peer: PeerConfig,
    /// The bootstrap server's `/route`.
    pub bootstrap_url: String,
    /// The encode node's TP size, which the prefill ranks' block size
    /// derives from.
    pub tp_size: i64,
    /// How long a begun room waits for every prefill rank of its block to ask
    /// before it fails, and a room's requests for the item's arrival.
    pub bootstrap_timeout: Duration,
    /// Rooms written concurrently.
    pub transfer_workers: usize,
}

/// The rows of `chunk` one prefill rank asked for: `(source, bytes,
/// deepstack source, deepstack bytes)`. Row strides follow from the chunk's
/// byte counts; a full request reproduces the whole chunk.
pub fn shard_payload(chunk: &EmbeddingChunk, info: &TransferInfo) -> (u64, u64, u64, u64) {
    let rows = chunk.rows.max(1) as u64;
    let row_bytes = chunk.nbytes / rows;
    let start = info.row_start.max(0) as u64;
    let count = info.rows.max(0) as u64;
    let (mut deep_source, mut deep_bytes) = (0, 0);
    if chunk.deepstack_width > 0 && chunk.deepstack_nbytes > 0 {
        let deep_row_bytes = chunk.deepstack_nbytes / rows;
        deep_source = chunk.deepstack_source + start * deep_row_bytes;
        deep_bytes = count * deep_row_bytes;
    }
    (
        chunk.source + start * row_bytes,
        count * row_bytes,
        deep_source,
        deep_bytes,
    )
}

/// Check a room's full set of requests against its chunk before anything is
/// written (the write itself is unchecked); the reason it fails, if it does.
///
/// Each request must match the chunk's width and dtype, name the image's
/// row count as its span (the token-count check of both ends), stay inside
/// the chunk's rows, and agree on deepstack. The set is either all full
/// copies or shards that tile a contiguous range without gaps or overlaps
/// (an encode rank serves a contiguous block of the prefill ranks' shards).
pub fn validate_fanout(infos: &[TransferInfo], chunk: &EmbeddingChunk) -> Option<String> {
    for info in infos {
        if info.hidden != chunk.hidden || info.dtype != chunk.dtype {
            return Some("embedding shape/dtype contract violated".to_owned());
        }
        if info.span != chunk.rows {
            return Some(format!(
                "image token-count contract violated: receiver expects {} rows, encode has {}",
                info.span, chunk.rows
            ));
        }
        // A peer-supplied span whose end does not fit an i64 is out of
        // range, not wrapped into one that does.
        if info.row_start < 0
            || info.rows < 0
            || info
                .row_start
                .checked_add(info.rows)
                .is_none_or(|end| end > chunk.rows)
        {
            return Some(format!(
                "embedding shard out of range: row_start {} + {} rows of {}",
                info.row_start, info.rows, chunk.rows
            ));
        }
        if info.has_deepstack && chunk.deepstack_width == 0 {
            return Some(
                "receiver expects deepstack but the chunk carries none (encode-side cache hit \
                 without its deepstack half?)"
                    .to_owned(),
            );
        }
        if chunk.deepstack_width > 0 && !info.has_deepstack {
            return Some(
                "chunk carries deepstack but the receiver did not allocate for it".to_owned(),
            );
        }
    }
    if infos
        .iter()
        .all(|info| info.row_start == 0 && info.rows == chunk.rows)
    {
        return None;
    }
    let mut shards: Vec<(i64, i64)> = infos
        .iter()
        .filter(|info| info.rows > 0)
        .map(|info| (info.row_start, info.rows))
        .collect();
    shards.sort_unstable();
    for pair in shards.windows(2) {
        let ((start, count), (next, _)) = (pair[0], pair[1]);
        // Each shard's end fits the chunk (checked above), so this cannot
        // overflow.
        if start + count != next {
            return Some(format!(
                "embedding shard frames do not tile contiguously: [{start}, {}) then [{next}, ...)",
                start + count
            ));
        }
    }
    None
}

/// A queued job owns the room's write lifetime, including unwinding and a
/// stopped queue. A native error or panic cannot prove remote DMA retirement.
struct Ready {
    shared: Arc<Shared>,
    chunk: EmbeddingChunk,
    infos: Vec<TransferInfo>,
    /// One retirement fence per destination, preserved even if a sibling
    /// write errors or a worker unwinds before the job returns.
    safe: Vec<bool>,
    outcome: Result<(), String>,
    started: Option<Instant>,
}

impl Drop for Ready {
    fn drop(&mut self) {
        // Dropping the worker's queue at shutdown is not a transfer failure.
        if self.started.is_none() && self.shared.stop.load(Ordering::Relaxed) {
            return;
        }
        self.shared.complete(self);
    }
}

#[derive(Debug)]
struct Room {
    infos: HashMap<String, TransferInfo>,
    since: Instant,
    begun: bool,
    /// Encoding still owns its admission; cancellation must wait for its
    /// handoff before reporting the source slot reclaimable.
    input_pending: bool,
    parked: Option<(EmbeddingChunk, Instant)>,
    sending: bool,
    cancelled: bool,
    /// The job retired and every session was told success.
    succeeded: bool,
    /// Sessions whose native writes may still access their destinations and
    /// the shared source, with when they became uncertain. Other sessions can
    /// acknowledge cancellation.
    uncertain: HashMap<String, Instant>,
    concluded: bool,
    cancellation_replies: Vec<TransferInfo>,
}

impl Room {
    fn new(now: Instant) -> Self {
        Self {
            infos: HashMap::new(),
            since: now,
            begun: false,
            input_pending: false,
            parked: None,
            sending: false,
            cancelled: false,
            succeeded: false,
            uncertain: HashMap::new(),
            concluded: false,
            cancellation_replies: Vec::new(),
        }
    }

    fn complete(&self) -> bool {
        self.infos
            .values()
            .next()
            .is_some_and(|info| self.infos.len() as i64 == info.fanout)
    }

    /// Whether the rows can be handed over now: every prefill rank of the
    /// block has asked. A cancelled room is not ready: its rows are never
    /// written.
    fn ready(&self) -> bool {
        !self.cancelled && self.complete()
    }

    /// Whether the prefill ranks never asked in time: an admission the loop
    /// still owns, past `bootstrap_timeout`, waiting for destinations that
    /// never came. Such a room must fail instead of taking a send slot.
    fn expired(&self, bootstrap_timeout: Duration) -> bool {
        self.begun
            && self.input_pending
            && !self.cancelled
            && !self.complete()
            && self.since.elapsed() >= bootstrap_timeout
    }
}

/// Empty destinations have no physical slot: their placeholder pointer may
/// alias a live slot or another empty room with an older pending generation.
#[derive(Hash, PartialEq, Eq)]
enum RetirementTarget {
    Slot(u64),
    EmptyRoom(u64),
}

impl From<&TransferInfo> for RetirementTarget {
    fn from(info: &TransferInfo) -> Self {
        if info.rows > 0 {
            Self::Slot(info.embedding_ptr)
        } else {
            Self::EmptyRoom(info.room)
        }
    }
}

#[derive(Default)]
struct State {
    rooms: HashMap<u64, Room>,
    /// Failed rooms cannot be revived by delayed encode requests. No TTL
    /// establishes that those requests have disappeared.
    tombstones: HashSet<u64>,
    /// Highest retired lease per receiver incarnation and target. Physical
    /// slots bound their own records; empty rooms retain one record each
    /// until sender teardown because control messages have no lifetime bound.
    retired: HashMap<(String, RetirementTarget), u64>,
    concluded: Vec<u64>,
    unsafe_retirement_timeout: Option<Duration>,
}

impl State {
    fn retired(&self, info: &TransferInfo) -> bool {
        self.retired
            .get(&(info.receiver_id.clone(), RetirementTarget::from(info)))
            .is_some_and(|generation| *generation >= info.generation)
    }

    fn retire(&mut self, info: &TransferInfo) {
        let generation = self
            .retired
            .entry((info.receiver_id.clone(), RetirementTarget::from(info)))
            .or_default();
        *generation = (*generation).max(info.generation);
    }

    fn conclude(&mut self, room: u64) {
        let Some(entry) = self.rooms.get_mut(&room) else {
            return;
        };
        if entry.begun
            && !entry.input_pending
            && !entry.sending
            && entry.uncertain.is_empty()
            && !entry.concluded
        {
            entry.concluded = true;
            self.concluded.push(room);
        }
    }
}

enum DataTransport {
    Mooncake(Arc<Transport>),
    Http {
        sockets: net::Sockets,
        client: ureq::Agent,
    },
}

impl DataTransport {
    fn sockets(&self) -> &net::Sockets {
        match self {
            Self::Mooncake(transport) => &transport.sockets,
            Self::Http { sockets, .. } => sockets,
        }
    }

    fn uses_http(&self) -> bool {
        matches!(self, Self::Http { .. })
    }
}

struct Shared {
    sender_id: String,
    transport: DataTransport,
    stop: Arc<AtomicBool>,
    engine_rank: i64,
    bootstrap_timeout: Duration,
    state: Mutex<State>,
    metrics: Option<Arc<ts_metrics::EncoderTransferMetrics>>,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn reply(&self, info: &TransferInfo, status: Option<TransferPoll>) {
        let _ = self.transport.sockets().send_coalesced(
            &info.endpoint,
            info.port,
            Reply::new(info, self.engine_rank, status).to_frames(),
        );
    }

    fn fail(
        &self,
        state: &mut State,
        room: u64,
        reason: &str,
        transfer_failure: bool,
        timeout: bool,
    ) {
        tracing::error!(room, reason, "EPD embedding send failed");
        state.tombstones.insert(room);
        if let Some(entry) = state.rooms.get_mut(&room) {
            if transfer_failure && !entry.cancelled {
                if let Some(metrics) = &self.metrics {
                    metrics.failed(timeout);
                }
            }
            entry.cancelled = true;
            entry.parked = None;
            for info in entry.infos.values() {
                self.reply(info, Some(TransferPoll::Failed));
            }
        }
        state.conclude(room);
    }

    /// Revoke only the matching destination lease. A stale cancellation
    /// never cancels another receive of a reused room.
    fn cancel(&self, info: TransferInfo) {
        let mut state = self.state();
        // Retain the fence even if Cancel overtook the destination message.
        state.retire(&info);
        let matches = state
            .rooms
            .get(&info.room)
            .and_then(|entry| entry.infos.get(&info.session_id))
            == Some(&info);
        if !matches {
            self.reply(&info, None);
            return;
        }
        if !state.rooms[&info.room].cancelled && !state.rooms[&info.room].succeeded {
            self.fail(
                &mut state,
                info.room,
                "receiver cancelled its embedding lease",
                false,
                false,
            );
        }
        let entry = state.rooms.get_mut(&info.room).expect("matched room");
        if entry.sending || entry.uncertain.contains_key(&info.session_id) {
            if !entry.cancellation_replies.contains(&info) {
                entry.cancellation_replies.push(info);
            }
        } else {
            self.reply(&info, None);
        }
    }

    fn handle(self: &Arc<Self>, frames: &[Bytes], queues: &[mpsc::Sender<Ready>]) {
        if let Some((sender, room)) = super::pending_drop(frames) {
            if sender == self.sender_id.as_bytes() {
                self.drop_pending(room);
            }
            return;
        }
        if is_registration(frames) {
            return;
        }
        let cancel = TransferInfo::is_cancel(frames);
        let info = match TransferInfo::from_frames(if cancel { &frames[1..] } else { frames }) {
            Ok(info) => info,
            Err(error) => {
                tracing::error!(%error, "dropping a malformed EPD transfer request");
                return;
            }
        };
        if cancel {
            self.cancel(info);
            return;
        }
        if info.http_port.is_some() != self.transport.uses_http() {
            self.reply(&info, Some(TransferPoll::Failed));
            return;
        }
        let mut state = self.state();
        if state.retired(&info) || state.tombstones.contains(&info.room) {
            self.reply(&info, Some(TransferPoll::Failed));
            return;
        }
        let room = info.room;
        let entry = state
            .rooms
            .entry(room)
            .or_insert_with(|| Room::new(Instant::now()));
        if let Some(previous) = entry.infos.get(&info.session_id) {
            // Idempotent retransmission never replaces a live destination.
            if previous != &info {
                self.reply(&info, Some(TransferPoll::Failed));
            }
            return;
        }
        if entry.sending
            || entry.concluded
            || entry.cancelled
            || info.fanout <= 0
            || entry.infos.values().next().is_some_and(|first| {
                first.fanout != info.fanout || entry.infos.len() as i64 >= first.fanout
            })
        {
            self.reply(&info, Some(TransferPoll::Failed));
            return;
        }
        entry.infos.insert(info.session_id.clone(), info);
        let ready = if entry.complete() {
            entry.parked.take().map(|(chunk, _)| {
                entry.sending = true;
                (chunk, entry.infos.values().cloned().collect())
            })
        } else {
            None
        };
        drop(state);
        if let Some((chunk, infos)) = ready {
            self.dispatch(queues, chunk, infos);
        }
    }

    /// Before publication there is no lease to revoke. Fence a late input
    /// even if the notification arrived before begin(). Once a destination
    /// exists, only a cancellation matching its exact lease can revoke it.
    fn drop_pending(&self, room: u64) {
        let mut state = self.state();
        if let Some(entry) = state.rooms.get_mut(&room) {
            if !entry.input_pending || !entry.infos.is_empty() {
                return;
            }
            entry.cancelled = true;
        }
        state.tombstones.insert(room);
    }

    fn expire(&self) {
        let now = Instant::now();
        let mut state = self.state();
        let expired: Vec<_> = state
            .rooms
            .iter()
            .filter(|(_, entry)| {
                !entry.cancelled
                    && (entry
                        .parked
                        .as_ref()
                        .is_some_and(|(_, until)| *until <= now)
                        || (!entry.begun
                            && now.duration_since(entry.since) > self.bootstrap_timeout))
            })
            .map(|(&room, _)| room)
            .collect();
        for room in expired {
            self.fail(&mut state, room, "EPD rendezvous timed out", true, true);
        }
        let mut forced_replies = Vec::new();
        if let Some(timeout) = state.unsafe_retirement_timeout {
            let mut to_retire = Vec::new();
            let mut to_conclude = Vec::new();
            for (&room, entry) in &mut state.rooms {
                if entry.sending || entry.uncertain.is_empty() {
                    continue;
                }
                let expired_sessions: Vec<String> = entry
                    .uncertain
                    .iter()
                    .filter(|(_, since)| now.saturating_duration_since(**since) >= timeout)
                    .map(|(session, _)| session.clone())
                    .collect();
                if expired_sessions.is_empty() {
                    continue;
                }
                for session in &expired_sessions {
                    entry.uncertain.remove(session);
                    if let Some(info) = entry.infos.get(session) {
                        to_retire.push(info.clone());
                    }
                }
                let (pending, ready): (Vec<_>, Vec<_>) =
                    std::mem::take(&mut entry.cancellation_replies)
                        .into_iter()
                        .partition(|info| entry.uncertain.contains_key(&info.session_id));
                entry.cancellation_replies = pending;
                forced_replies.extend(ready);
                if entry.uncertain.is_empty() {
                    to_conclude.push(room);
                }
            }
            if !to_retire.is_empty() || !to_conclude.is_empty() {
                let sample_rooms: Vec<u64> = to_conclude.iter().copied().take(8).collect();
                for info in &to_retire {
                    state.retire(info);
                }
                for room in &to_conclude {
                    state.conclude(*room);
                }
                tracing::warn!(
                    rank = self.engine_rank,
                    stage = "epd_send",
                    timeout_secs = timeout.as_secs_f64(),
                    retired_sessions = to_retire.len(),
                    concluded_rooms = to_conclude.len(),
                    ?sample_rooms,
                    "event=ts_transfer_retirement_forced force-retiring uncertain EPD send room(s) after unsafe retirement timeout"
                );
            }
        }
        state
            .rooms
            .retain(|_, entry| entry.begun || !entry.cancelled || entry.sending);
        drop(state);
        for info in forced_replies {
            self.reply(&info, None);
        }
    }

    /// Record retirement per destination: a failed sibling cannot invalidate
    /// a successful native call's fence. Mutating the job's flags in place
    /// preserves completed writes even if another worker unwinds.
    fn transfer(
        &self,
        chunk: &EmbeddingChunk,
        infos: &[TransferInfo],
        safe: &mut [bool],
    ) -> Result<(), String> {
        assert_eq!(infos.len(), safe.len());
        if let Some(reason) = validate_fanout(infos, chunk) {
            return Err(reason);
        }
        let write = |info: &TransferInfo, safe: &mut bool| -> Result<(), String> {
            if self
                .state()
                .rooms
                .get(&chunk.room)
                .is_none_or(|entry| entry.cancelled)
            {
                return Err("embedding receive cancelled".to_owned());
            }
            let (source, bytes, deep_source, deep_bytes) = shard_payload(chunk, info);
            if bytes == 0 {
                return Ok(());
            }
            let transport = match &self.transport {
                DataTransport::Mooncake(transport) => transport,
                DataTransport::Http { client, .. } => {
                    let body = chunk
                        .rvq_bytes
                        .as_ref()
                        .filter(|data| {
                            chunk.dtype == "torch.int32"
                                && !info.has_deepstack
                                && deep_bytes == 0
                                && data.len() as u64 == chunk.nbytes
                        })
                        .ok_or("HTTP EPD requires host-owned int32 RVQ rows")?;
                    let offset = (source - chunk.source) as usize;
                    let data = body
                        .get(offset..offset + bytes as usize)
                        .ok_or("RVQ HTTP shard outside the encoded body")?;
                    let host = info
                        .endpoint
                        .parse::<IpAddr>()
                        .map_err(|error| format!("invalid EPD HTTP address: {error}"))?;
                    let port = info
                        .http_port
                        .ok_or("receiver did not advertise RVQ HTTP")?;
                    // A possibly late HTTP body has no alias to either peer's ring
                    // and the receiver rejects a commit after its lease is revoked.
                    return http_data::send(
                        client,
                        SocketAddr::new(host, port),
                        &info.receiver_id,
                        info.room,
                        info.generation,
                        data,
                    );
                }
            };
            let mut sources = vec![source];
            let mut destinations = vec![info.embedding_ptr];
            let mut lengths = vec![bytes];
            if deep_bytes > 0 && info.deepstack_ptr != 0 {
                sources.push(deep_source);
                destinations.push(info.deepstack_ptr);
                lengths.push(deep_bytes);
            }
            // An error or unwind after entering the native call cannot prove
            // this session retired. Queued/skipped writes remain safe.
            *safe = false;
            let result = transport.write(
                &info.session_id,
                &[Copy::Spans {
                    sources,
                    destinations,
                    lengths,
                }],
            );
            *safe = result.is_ok();
            result.map_err(|error| {
                format!("Mooncake transfer to {} failed: {error}", info.session_id)
            })
        };
        let written: Vec<_> = if infos.len() == 1 {
            vec![write(&infos[0], &mut safe[0])]
        } else {
            thread::scope(|scope| {
                let handles: Vec<_> = infos
                    .iter()
                    .zip(safe)
                    .map(|(info, safe)| scope.spawn(move || write(info, safe)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|_| Err("an embedding write panicked".to_owned()))
                    })
                    .collect()
            })
        };
        written.into_iter().collect()
    }

    fn complete(&self, job: &Ready) {
        let mut state = self.state();
        let entry = state
            .rooms
            .get_mut(&job.chunk.room)
            .expect("job owns its room");
        entry.sending = false;
        let now = Instant::now();
        for (info, safe) in job.infos.iter().zip(&job.safe) {
            if !*safe {
                entry
                    .uncertain
                    .entry(info.session_id.clone())
                    .or_insert(now);
            }
        }
        let success = job.outcome.is_ok() && !entry.cancelled;
        if success {
            entry.succeeded = true;
        }
        let (pending, replies): (Vec<_>, Vec<_>) = std::mem::take(&mut entry.cancellation_replies)
            .into_iter()
            .partition(|info| entry.uncertain.contains_key(&info.session_id));
        entry.cancellation_replies = pending;
        for (info, safe) in job.infos.iter().zip(&job.safe) {
            if *safe {
                state.retire(info);
            }
        }
        if success {
            for info in &job.infos {
                self.reply(info, Some(TransferPoll::Success));
            }
            let elapsed = job.started.expect("successful job started").elapsed();
            tracing::trace!(
                room = job.chunk.room,
                shards = job.infos.len(),
                encoded_bytes = job.chunk.nbytes,
                http_rvq = self.transport.uses_http(),
                duration_ms = elapsed.as_secs_f64() * 1000.0,
                "EPD data write completed"
            );
            if let Some(metrics) = &self.metrics {
                let bytes = job
                    .infos
                    .iter()
                    .map(|info| {
                        let (_, bytes, _, deep) = shard_payload(&job.chunk, info);
                        bytes + if info.deepstack_ptr != 0 { deep } else { 0 }
                    })
                    .sum();
                metrics.completed(elapsed.as_secs_f64(), bytes);
            }
        } else {
            self.fail(
                &mut state,
                job.chunk.room,
                job.outcome
                    .as_ref()
                    .err()
                    .map_or("embedding receive cancelled", String::as_str),
                true,
                false,
            );
        }
        for info in replies {
            self.reply(&info, None);
        }
        state.conclude(job.chunk.room);
    }

    fn run_worker(&self, queue: &mpsc::Receiver<Ready>) {
        while let Ok(mut job) = queue.recv() {
            if self.stop.load(Ordering::Relaxed) {
                return;
            }
            if self
                .state()
                .rooms
                .get(&job.chunk.room)
                .is_none_or(|entry| entry.cancelled)
            {
                job.outcome = Err("queued embedding receive cancelled".to_owned());
                continue;
            }
            job.started = Some(Instant::now());
            job.outcome = self.transfer(&job.chunk, &job.infos, &mut job.safe);
        }
    }

    fn dispatch(
        self: &Arc<Self>,
        queues: &[mpsc::Sender<Ready>],
        chunk: EmbeddingChunk,
        infos: Vec<TransferInfo>,
    ) {
        let queue = &queues[(chunk.room % queues.len() as u64) as usize];
        let job = Ready {
            shared: self.clone(),
            chunk,
            safe: vec![true; infos.len()],
            infos,
            outcome: Err("the EPD transfer queue stopped".to_owned()),
            started: None,
        };
        // No state lock is held: an undelivered job retires through Drop.
        if queue.send(job).is_err() && !self.stop.load(Ordering::Relaxed) {
            tracing::error!("the EPD transfer workers stopped");
        }
    }
}

/// An encode rank's sender of the embeddings it computes.
pub struct Sender {
    shared: Arc<Shared>,
    queues: Arc<Vec<mpsc::Sender<Ready>>>,
}

impl Sender {
    /// Start the transfer engine with the send slots registered, open the
    /// control socket, start the threads and register with the bootstrap
    /// server.
    pub fn start(config: SenderConfig) -> Result<Self, StartError> {
        Self::start_with_metrics(config, None)
    }

    /// Start the sender with optional per-rank physical embedding transfer metrics.
    pub fn start_with_metrics(
        config: SenderConfig,
        metrics: Option<Arc<ts_metrics::EncoderTransferMetrics>>,
    ) -> Result<Self, StartError> {
        Self::start_transport(config, metrics, false)
    }

    /// Start a native RVQ sender with HTTP byte delivery and the same EPD control plane.
    pub fn start_http_rvq(
        config: SenderConfig,
        metrics: Option<Arc<ts_metrics::EncoderTransferMetrics>>,
    ) -> Result<Self, StartError> {
        Self::start_transport(config, metrics, true)
    }

    fn start_transport(
        config: SenderConfig,
        metrics: Option<Arc<ts_metrics::EncoderTransferMetrics>>,
        http_rvq: bool,
    ) -> Result<Self, StartError> {
        let starting;
        let (incoming, messages) = mpsc::channel::<Vec<Bytes>>();
        let transport = if http_rvq {
            DataTransport::Http {
                sockets: net::Sockets::start(&config.peer.local_ip, incoming)?,
                client: http_data::client(config.transfer_workers),
            }
        } else {
            DataTransport::Mooncake(Transport::start(&config.peer, incoming)?)
        };
        starting = match &transport {
            DataTransport::Mooncake(transport) => Some(crate::StartingPeer::new(transport)),
            DataTransport::Http { .. } => None,
        };
        let stop = starting
            .as_ref()
            .map(|guard| guard.stop.clone())
            .unwrap_or_default();
        let port = transport.sockets().port();
        let shared = Arc::new(Shared {
            sender_id: crate::new_instance_id()?,
            transport,
            stop: stop.clone(),
            engine_rank: config.peer.engine_rank,
            bootstrap_timeout: config.bootstrap_timeout,
            state: Mutex::new(State {
                unsafe_retirement_timeout: crate::control::unsafe_retirement_timeout(),
                ..State::default()
            }),
            metrics,
        });
        let mut queues = Vec::with_capacity(config.transfer_workers.max(1));
        for index in 0..config.transfer_workers.max(1) {
            let (queue, chunks) = mpsc::channel();
            let shared = shared.clone();
            thread::Builder::new()
                .name(format!("ts-epd-send-{index}"))
                .spawn(move || shared.run_worker(&chunks))?;
            queues.push(queue);
        }
        let queues = Arc::new(queues);
        {
            let shared = shared.clone();
            let queues = queues.clone();
            let stop = stop.clone();
            thread::Builder::new()
                .name("ts-epd-requests".to_owned())
                .spawn(move || {
                    let mut swept = Instant::now();
                    loop {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        match messages.recv_timeout(SOCKET_POLL) {
                            Ok(frames) => shared.handle(&frames, &queues),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                        if swept.elapsed() >= SOCKET_POLL {
                            swept = Instant::now();
                            shared.expire();
                        }
                    }
                })?;
        }
        let payload = json!({
            // The bootstrap server's role for a node others read from.
            "role": "Prefill",
            "world_size": config.tp_size,
            "dp_size": 1,
            "rank_ip": config.peer.local_ip,
            "rank_port": port,
            "epd_sender_id": shared.sender_id,
            "engine_rank": config.peer.engine_rank,
        });
        let mut registered = Err(String::new());
        for _ in 0..REGISTER_ATTEMPTS {
            registered = http::put_json(&config.bootstrap_url, &payload, Duration::from_secs(5));
            if registered.is_ok() {
                break;
            }
            thread::sleep(REGISTER_RETRY);
        }
        if let Err(error) = registered {
            // Without the registration no prefill rank finds this one.
            tracing::error!(
                url = config.bootstrap_url,
                error,
                "the encode rank failed to register with the bootstrap server"
            );
        }
        tracing::info!(port, http_rvq, "EPD embedding sender up");
        if let Some(starting) = starting {
            starting.started();
        }
        Ok(Self { shared, queues })
    }

    /// Completes after every sender worker and its native transport have stopped.
    /// HTTP delivery has no native registered memory to wait for.
    pub fn shutdown_completion(&self) -> Option<mpsc::Receiver<()>> {
        match &self.shared.transport {
            DataTransport::Mooncake(transport) => Some(transport.shutdown_completion()),
            DataTransport::Http { .. } => None,
        }
    }

    /// The control socket's port.
    pub fn port(&self) -> u16 {
        self.shared.transport.sockets().port()
    }

    /// Whether `room`'s transfer was cancelled by a receiver; for the tests
    /// that check a cancellation reached the encode rank.
    #[cfg(test)]
    pub(crate) fn cancelled(&self, room: u64) -> bool {
        self.shared
            .state()
            .rooms
            .get(&room)
            .is_some_and(|entry| entry.cancelled)
    }

    /// How many prefill ranks asked for `room`'s rows; for the tests that
    /// wait until a room is parked or transferred.
    #[cfg(test)]
    pub(crate) fn asks(&self, room: u64) -> usize {
        self.shared
            .state()
            .rooms
            .get(&room)
            .map_or(0, |entry| entry.infos.len())
    }
}

impl Drop for Sender {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
    }
}

impl EmbeddingSender for Sender {
    fn wants_rvq_bytes(&self) -> bool {
        self.shared.transport.uses_http()
    }

    fn begin(&mut self, room: u64) -> bool {
        let mut state = self.shared.state();
        if state.tombstones.contains(&room) {
            return false;
        }
        let entry = state
            .rooms
            .entry(room)
            .or_insert_with(|| Room::new(Instant::now()));
        if entry.begun {
            return false;
        }
        entry.begun = true;
        entry.input_pending = true;
        // The rendezvous budget runs from the admission: a destination ask
        // that arrived before it created the room and must not spend it.
        entry.since = Instant::now();
        true
    }

    fn send(&mut self, chunk: EmbeddingChunk) {
        let mut state = self.shared.state();
        let Some(entry) = state.rooms.get_mut(&chunk.room) else {
            return;
        };
        if !entry.input_pending {
            return;
        }
        entry.input_pending = false;
        if entry.cancelled {
            state.conclude(chunk.room);
        } else if entry.complete() {
            entry.sending = true;
            let infos = entry.infos.values().cloned().collect();
            drop(state);
            self.shared.dispatch(&self.queues, chunk, infos);
        } else {
            // The loop hands a room over only once its prefill ranks asked,
            // so this branch is reachable only if readiness and send
            // disagree: a stale room, failed at the deadline it already
            // passed instead of being granted a fresh bootstrap timeout.
            let until = entry.since + self.shared.bootstrap_timeout;
            entry.parked = Some((chunk, until));
        }
    }

    fn readiness(&self, room: u64) -> Readiness {
        let state = self.shared.state();
        // A failed or cancelled room keeps its tombstone after the loop
        // reclaims its state; a queued admission for it is never written.
        if state.tombstones.contains(&room) {
            return Readiness::Cancelled;
        }
        match state.rooms.get(&room) {
            // `concluded` removed the room; a queued admission for it (a
            // duplicate whose owner finished first) can never be written.
            None => Readiness::Concluded,
            Some(entry) if entry.ready() => Readiness::Ready,
            Some(entry) if entry.expired(self.shared.bootstrap_timeout) => Readiness::Expired,
            _ => Readiness::Waiting,
        }
    }

    fn fail(&mut self, room: u64, reason: &str) {
        let mut state = self.shared.state();
        if let Some(entry) = state.rooms.get_mut(&room) {
            entry.input_pending = false;
        }
        self.shared.fail(&mut state, room, reason, false, false);
    }

    fn timed_out(&mut self, room: u64) {
        let mut state = self.shared.state();
        let mut cancelled = false;
        if let Some(entry) = state.rooms.get_mut(&room) {
            entry.input_pending = false;
            cancelled = entry.cancelled;
        }
        if cancelled {
            // The prefill ranks already cancelled it: keep that outcome, but
            // conclude the room now. Its cancel could not while the admission
            // still held it, and nothing else will send or time it out.
            state.conclude(room);
            return;
        }
        self.shared
            .fail(&mut state, room, "EPD rendezvous timed out", true, true);
    }

    fn concluded(&mut self) -> Vec<u64> {
        let mut state = self.shared.state();
        let concluded = std::mem::take(&mut state.concluded);
        // Keep ownership until the loop consumes the completion; a new
        // begin cannot overwrite the admission that completion reclaims.
        for room in &concluded {
            state.rooms.remove(room);
        }
        concluded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(rows: i64, deepstack_width: i64) -> EmbeddingChunk {
        EmbeddingChunk {
            room: 7,
            source: 0x10_0000,
            rows,
            hidden: 64,
            dtype: "torch.bfloat16".to_owned(),
            nbytes: (rows * 64 * 2) as u64,
            deepstack_source: if deepstack_width > 0 { 0x20_0000 } else { 0 },
            deepstack_width,
            deepstack_nbytes: (rows * deepstack_width * 2) as u64,
            rvq_bytes: None,
        }
    }

    fn info(rows: i64, row_start: i64, span: i64) -> TransferInfo {
        TransferInfo {
            room: 7,
            receiver_id: "receiver".to_owned(),
            generation: 1,
            http_port: None,
            endpoint: "1.2.3.4".to_owned(),
            port: 5555,
            session_id: format!("s{row_start}"),
            embedding_ptr: 0x1000,
            deepstack_ptr: 0,
            rows,
            hidden: 64,
            dtype: "torch.bfloat16".to_owned(),
            has_deepstack: false,
            fanout: 4,
            row_start,
            span,
        }
    }

    #[test]
    fn a_full_request_takes_the_whole_chunk_and_a_shard_its_rows() {
        let deep = chunk(10, 128);
        let full = TransferInfo {
            has_deepstack: true,
            ..info(10, 0, 10)
        };
        assert_eq!(
            shard_payload(&deep, &full),
            (
                deep.source,
                deep.nbytes,
                deep.deepstack_source,
                deep.deepstack_nbytes
            )
        );
        let shard = TransferInfo {
            has_deepstack: true,
            ..info(3, 5, 10)
        };
        let (row, deep_row) = (deep.nbytes / 10, deep.deepstack_nbytes / 10);
        assert_eq!(
            shard_payload(&deep, &shard),
            (
                deep.source + 5 * row,
                3 * row,
                deep.deepstack_source + 5 * deep_row,
                3 * deep_row
            )
        );
    }

    #[test]
    fn a_fanout_that_breaks_the_contract_is_refused() {
        let plain = chunk(10, 0);
        let gap = [info(3, 0, 10), info(3, 5, 10)];
        let overlap = [info(5, 0, 10), info(5, 3, 10)];
        let out_of_range = [info(6, 5, 10)];
        let bad_dtype = [TransferInfo {
            dtype: "torch.float32".to_owned(),
            ..info(10, 0, 10)
        }];
        let mixed = [info(10, 0, 10), info(5, 5, 10)];
        // The token-count check holds even for a lone full request.
        let short_span = [info(6, 0, 6)];
        // A shard whose end does not fit an i64 is refused, not wrapped.
        let overflowing = [info(2, i64::MAX - 1, 10), info(2, i64::MAX, 10)];
        for infos in [
            &gap[..],
            &overlap,
            &out_of_range,
            &bad_dtype,
            &mixed,
            &short_span,
            &overflowing,
        ] {
            assert!(validate_fanout(infos, &plain).is_some(), "{infos:?}");
        }
        assert_eq!(validate_fanout(&[info(10, 0, 10)], &plain), None);
        assert_eq!(
            validate_fanout(
                &[
                    info(4, 0, 10),
                    info(3, 4, 10),
                    info(3, 7, 10),
                    info(0, 10, 10)
                ],
                &plain
            ),
            None
        );
        // Deepstack must agree on both ends.
        let deep = chunk(10, 128);
        let wants_deep = [TransferInfo {
            has_deepstack: true,
            deepstack_ptr: 0x2000,
            ..info(10, 0, 10)
        }];
        assert!(validate_fanout(&wants_deep, &plain).is_some());
        assert!(validate_fanout(&[info(10, 0, 10)], &deep).is_some());
        assert_eq!(validate_fanout(&wants_deep, &deep), None);
    }

    #[test]
    fn a_room_is_ready_only_once_every_prefill_rank_asked() {
        let timeout = Duration::from_secs(60);
        let mut room = Room::new(Instant::now());
        assert!(!room.ready());
        assert!(!room.expired(timeout));
        room.begun = true;
        room.input_pending = true;
        // One destination of a fanout of two.
        room.infos.insert(
            "s0".to_owned(),
            TransferInfo {
                fanout: 2,
                ..info(4, 0, 4)
            },
        );
        assert!(!room.ready());
        assert!(!room.expired(timeout));
        room.infos.insert(
            "s4".to_owned(),
            TransferInfo {
                fanout: 2,
                ..info(4, 4, 4)
            },
        );
        assert!(room.ready());
        // A cancelled room is never handed over: it cannot write, so the
        // loop drops its admission instead of encoding it.
        let mut cancelled = Room::new(Instant::now());
        cancelled.begun = true;
        cancelled.input_pending = true;
        cancelled.infos.insert(
            "s0".to_owned(),
            TransferInfo {
                fanout: 1,
                ..info(4, 0, 4)
            },
        );
        assert!(cancelled.complete());
        cancelled.cancelled = true;
        assert!(!cancelled.ready());
        assert!(!cancelled.expired(timeout));
        // One whose prefill ranks never asked expires once it is stale: it is
        // failed instead of taking a send slot.
        let mut stale = Room::new(Instant::now() - timeout);
        stale.begun = true;
        stale.input_pending = true;
        assert!(!stale.ready());
        assert!(stale.expired(timeout));
    }
}

#[cfg(test)]
#[path = "lifecycle_tests.rs"]
mod lifecycle_tests;
