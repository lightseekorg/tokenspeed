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

//! A prefill rank's receiver of the encode nodes' embeddings.
//!
//! Threads: one connects items to their encode ranks (the bootstrap
//! server's HTTP lookups, one registration per encode rank), one applies
//! the encode ranks' statuses. The scheduling loop stages requests, leases
//! each item a slot of the receive pool, sends its pre-allocation once both
//! are ready, and polls. An item is handed to the data plane as soon as its
//! rows land, and its slot returns once that copy finished, so the pool
//! bounds the items in flight instead of a request's item count. A slot
//! whose write was not confirmed retired waits for the encode rank's
//! remote retirement fence first: a failure notice alone never frees it.
//!
//! The connect thread's cached resolutions (a node's parallel sizes, an
//! encode rank's control address) carry a TTL and are dropped when a room
//! through them fails: an encode node restart binds new control ports, and
//! the next room must resolve it again from the bootstrap server.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, MutexGuard,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;

use super::{http_data, pool::SlotPool, registration_frames, shard_rows, Reply, TransferInfo};
use crate::{
    control::{EmbeddingItem, EmbeddingReceiver, LandedItem, LandedItems, Received},
    http, net,
    status::TransferPoll,
    PeerConfig, StartError, Transport,
};

/// How long a bootstrap-server lookup may take.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

/// Retry a lost cancellation or acknowledgment without blocking the loop.
const CANCEL_RETRY: Duration = Duration::from_secs(1);

/// How long a cached bootstrap resolution (a node's parallel sizes, an
/// encode rank's control address) stays trusted: an encode node restart
/// binds new control ports, so a resolution older than this is fetched
/// again from the bootstrap server even without a failure.
const RESOLUTION_TTL: Duration = Duration::from_secs(60);

/// How often an idle socket thread checks for shutdown.
const SOCKET_POLL: Duration = Duration::from_millis(100);

/// One receive pool: a device buffer of equal slots, registered for the
/// engine's lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolRegion {
    /// The buffer's base.
    pub base: u64,
    /// A slot's bytes.
    pub slot_bytes: u64,
    /// Its slots.
    pub slots: usize,
}

/// What a receiver needs of the rank and its model.
#[derive(Debug, Clone)]
pub struct ReceiverConfig {
    /// The prefill node's attention TP size.
    pub tp_size: i64,
    /// This rank's attention TP rank.
    pub tp_rank: i64,
    /// Elements per embedding row.
    pub hidden: i64,
    /// Deepstack levels per row; 0 for a model without deepstack.
    pub num_deepstack: i64,
    /// The rows' dtype (`str(torch.dtype)`).
    pub dtype: String,
    /// Bytes per element.
    pub element_size: i64,
    /// Each rank receives only its share of an image's rows.
    pub shard: bool,
    /// The receive pool; `None` when disabled, which fails every item.
    pub pool: Option<PoolRegion>,
    /// The deepstack rows' pool, with the main pool's slot count; for a
    /// model with deepstack.
    pub deepstack_pool: Option<PoolRegion>,
    /// How long a staged request may wait for its embeddings.
    pub timeout: Duration,
}

/// An encode node's parallel sizes, from its bootstrap server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Parallel {
    tp_size: i64,
    dp_size: i64,
}

/// A connections-cache key: the bootstrap address, the DP group and the
/// encode rank.
type EncodeRankKey = (String, i64, i64);

/// An encode rank's cached control address, with when it was resolved.
#[derive(Debug)]
struct Resolution {
    address: (String, u16),
    /// Only senders advertising an incarnation accept DropPendingEmbedding.
    sender_id: Option<Bytes>,
    resolved_at: Instant,
}

impl Resolution {
    fn notify_drop(&self, sockets: &net::Sockets, room: u64) {
        if let Some(id) = &self.sender_id {
            let (host, port) = &self.address;
            let _ = sockets.send_coalesced(host, *port, super::drop_pending_frames(id, room));
        }
    }
}

/// One item's room as the threads see it.
#[derive(Debug, Clone)]
struct Room {
    generation: u64,
    status: TransferPoll,
    /// The encode rank's control address, once connected.
    target: Option<Arc<Resolution>>,
    /// The connections-cache key this room resolved through, for the
    /// failure eviction.
    key: Option<EncodeRankKey>,
    /// The prefill ranks its encode rank serves.
    fanout: i64,
    failure: Option<String>,
}

struct Retiring {
    info: TransferInfo,
    target: (String, u16),
    rank: i64,
    /// Empty shards still retry cancellation but hold no receive memory.
    slot: Option<usize>,
    since: Instant,
    last_sent: Option<Instant>,
}

#[derive(Default)]
struct State {
    rooms: HashMap<u64, Room>,
    retiring: HashMap<u64, Retiring>,
    retired: Vec<usize>,
    /// Rooms whose item was handed over and whose slot still awaits the
    /// data plane's copy out: a duplicate naming one is refused until the
    /// slot returns, so it never waits on a room the encode rank closed.
    handed_rooms: HashSet<u64>,
    last_warning: Option<Instant>,
    unsafe_retirement_timeout: Option<Duration>,
    /// Bootstrap address -> its node's parallel sizes, with the time they
    /// were fetched; fetched again past RESOLUTION_TTL.
    parallel: HashMap<String, (Parallel, Instant)>,
    /// Encode rank -> its control address; re-resolved past
    /// RESOLUTION_TTL, and dropped when a room through it fails.
    connections: HashMap<EncodeRankKey, Arc<Resolution>>,
    /// No slot or write is outstanding. Retry once on the status thread,
    /// then leave an unreachable encoder to its normal rendezvous timeout.
    pending_drops: VecDeque<(Instant, Arc<Resolution>, u64)>,
}

impl State {
    fn fail(&mut self, room: u64, reason: impl Into<String>) {
        if let Some(entry) = self.rooms.get_mut(&room) {
            entry.status = TransferPoll::Failed;
            entry.failure.get_or_insert_with(|| reason.into());
        }
    }

    /// The cached parallel sizes when still fresh, None otherwise.
    fn cached_parallel(&self, addr: &str) -> Option<Parallel> {
        let (parallel, at) = self.parallel.get(addr)?;
        (at.elapsed() < RESOLUTION_TTL).then_some(*parallel)
    }

    fn cache_parallel(&mut self, addr: &str, parallel: Parallel) {
        self.parallel
            .insert(addr.to_owned(), (parallel, Instant::now()));
    }

    /// The cached control address of an encode rank when still fresh, None
    /// otherwise.
    fn cached_connection(&self, key: &EncodeRankKey) -> Option<Arc<Resolution>> {
        self.connections
            .get(key)
            .filter(|resolution| resolution.resolved_at.elapsed() < RESOLUTION_TTL)
            .cloned()
    }

    fn cache_connection(
        &mut self,
        key: EncodeRankKey,
        target: (String, u16),
        sender_id: Option<Bytes>,
    ) -> Arc<Resolution> {
        let resolution = Arc::new(Resolution {
            address: target,
            sender_id,
            resolved_at: Instant::now(),
        });
        self.connections.insert(key, resolution.clone());
        resolution
    }

    /// The connections-cache key a room resolves through, so a failure can
    /// evict it. A no-op once the room is gone.
    fn record_key(&mut self, room: u64, generation: u64, key: EncodeRankKey) {
        if let Some(entry) = self
            .rooms
            .get_mut(&room)
            .filter(|entry| entry.generation == generation)
        {
            entry.key = Some(key);
        }
    }

    /// Drop the resolution a failed room went through: the encode node may
    /// have restarted onto new ports, and the next room must resolve it
    /// again from the bootstrap server.
    fn evict(&mut self, key: &EncodeRankKey) {
        self.connections.remove(key);
        self.parallel.remove(&key.0);
    }
}

/// What the receiver asks its connect thread to do.
enum Connect {
    /// Connect a room to its encode rank through a bootstrap address.
    Room(u64, u64, String),
    /// Drop the cached resolution a failed room went through.
    Evict(EncodeRankKey),
}

struct Shared {
    receiver_id: String,
    local_ip: String,
    rdma: Option<Arc<Transport>>,
    sockets: net::Sockets,
    tp_size: i64,
    tp_rank: i64,
    state: Mutex<State>,
}

/// `host:port`, with an IPv6 host in brackets.
fn join_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn integer(value: &serde_json::Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
}

impl Shared {
    fn session_id(&self) -> String {
        self.rdma.as_ref().map_or_else(
            || self.receiver_id.clone(),
            |transport| transport.session_id(),
        )
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("the EPD state lock is poisoned")
    }

    /// The encode node's parallel sizes, fetched once a complete answer
    /// comes (`/route` may answer before the encode ranks registered).
    fn parallel(&self, addr: &str) -> Result<Parallel, String> {
        if let Some(parallel) = self.state().cached_parallel(addr) {
            return Ok(parallel);
        }
        let incomplete = || "no (complete) parallel info from bootstrap".to_owned();
        let body = http::get_text(
            &format!("http://{addr}/route?engine_rank=-1&target_dp_group=-1"),
            LOOKUP_TIMEOUT,
        )
        .map_err(|error| {
            tracing::error!(addr, error, "EPD bootstrap /route fetch failed");
            incomplete()
        })?;
        let info: serde_json::Value = serde_json::from_str(&body).map_err(|_| incomplete())?;
        let parallel = Parallel {
            tp_size: integer(&info["prefill_tp_size"]).ok_or_else(incomplete)?,
            dp_size: integer(&info["prefill_dp_size"]).ok_or_else(incomplete)?,
        };
        if parallel.tp_size <= 0 || parallel.dp_size <= 0 {
            return Err(incomplete());
        }
        self.state().cache_parallel(addr, parallel);
        Ok(parallel)
    }

    /// Connect `room` to the encode rank this rank pulls from: contiguous
    /// blocks of `fanout` prefill ranks share one encode rank. The first
    /// connection to an encode rank registers this rank with it.
    fn connect(
        &self,
        room: u64,
        generation: u64,
        addr: &str,
    ) -> Result<(Arc<Resolution>, i64), String> {
        let parallel = self.parallel(addr)?;
        if self.tp_size % parallel.tp_size != 0 {
            return Err(format!(
                "EPD requires prefill_tp to be a multiple of encode_tp (encode_tp={}, \
                 prefill_tp={})",
                parallel.tp_size, self.tp_size
            ));
        }
        let fanout = self.tp_size / parallel.tp_size;
        let encode_rank = self.tp_rank / fanout;
        let dp_group = (room % parallel.dp_size as u64) as i64;
        let key = (addr.to_owned(), dp_group, encode_rank);
        // The failure eviction drops this key when the room fails, so record
        // it whether the cache answers or the bootstrap does.
        self.state().record_key(room, generation, key.clone());
        if let Some(target) = self.state().cached_connection(&key) {
            return Ok((target, fanout));
        }
        let missing = || "no encode rank info from bootstrap".to_owned();
        let body = http::get_text(
            &format!("http://{addr}/route?engine_rank={encode_rank}&target_dp_group={dp_group}"),
            LOOKUP_TIMEOUT,
        )
        .map_err(|error| {
            tracing::error!(addr, error, "EPD bootstrap /route fetch failed");
            missing()
        })?;
        let info: serde_json::Value = serde_json::from_str(&body).map_err(|_| missing())?;
        let host = info["rank_ip"].as_str().ok_or_else(missing)?.to_owned();
        let port = integer(&info["rank_port"])
            .and_then(|port| u16::try_from(port).ok())
            .ok_or_else(missing)?;
        // The encode rank pushes this rank's statuses to the registered
        // socket; the pointers are informational.
        self.sockets
            .send(
                &host,
                port,
                registration_frames(
                    &self.local_ip,
                    self.sockets.port(),
                    &self.session_id(),
                    0,
                    0,
                ),
            )
            .map_err(|error| error.to_string())?;
        let sender_id = info["epd_sender_id"]
            .as_str()
            .map(|id| Bytes::copy_from_slice(id.as_bytes()));
        let target = self.state().cache_connection(key, (host, port), sender_id);
        Ok((target, fanout))
    }

    fn connected(&self, room: u64, generation: u64, target: Arc<Resolution>, fanout: i64) {
        let mut state = self.state();
        if let Some(entry) = state.rooms.get_mut(&room) {
            if entry.generation != generation {
                return;
            }
            if entry.status == TransferPoll::Bootstrapping {
                entry.status = TransferPoll::Bootstrapped;
            }
            entry.target = Some(target);
            entry.fanout = fanout;
        } else {
            // Only a failed request can leave staging before connect finishes.
            self.drop_pending(&mut state, target, room);
        }
    }

    fn drop_pending(&self, state: &mut State, target: Arc<Resolution>, room: u64) {
        if target.sender_id.is_some() {
            target.notify_drop(&self.sockets, room);
            state
                .pending_drops
                .push_back((Instant::now(), target, room));
        }
    }

    /// Only the lease's expected encode rank can establish success or
    /// retirement. Failure is a request outcome, never a write fence.
    fn apply(&self, frames: &[Bytes]) {
        let reply = match Reply::from_frames(frames) {
            Ok(reply) => reply,
            Err(error) => {
                tracing::error!(%error, "rejecting a malformed EPD reply");
                return;
            }
        };
        if reply.receiver_id != self.receiver_id {
            return;
        }
        let mut state = self.state();
        if let Some(retiring) = state.retiring.get(&reply.generation) {
            if retiring.info.room == reply.room
                && retiring.rank == reply.rank
                && matches!(reply.status, None | Some(TransferPoll::Success))
            {
                let retiring = state
                    .retiring
                    .remove(&reply.generation)
                    .expect("matched lease");
                state.retired.extend(retiring.slot);
            }
            return;
        }
        let Some(entry) = state.rooms.get_mut(&reply.room).filter(|entry| {
            entry.generation == reply.generation
                && entry.key.as_ref().is_some_and(|key| key.2 == reply.rank)
        }) else {
            return;
        };
        match reply.status {
            Some(TransferPoll::Success) if entry.status != TransferPoll::Failed => {
                entry.status = TransferPoll::Success;
            }
            Some(TransferPoll::Failed) => state.fail(reply.room, "encode failed to send embedding"),
            _ => {}
        }
    }

    /// The status thread owns retries, so retirement progresses even with
    /// no staged requests and while the scheduler is paused.
    fn retry_cancellations(&self) {
        let now = Instant::now();
        let mut state = self.state();
        if let Some(timeout) = state.unsafe_retirement_timeout {
            let mut rooms = Vec::new();
            let mut reclaimed = Vec::new();
            for (&generation, lease) in &mut state.retiring {
                if lease.slot.is_some() && now.saturating_duration_since(lease.since) >= timeout {
                    if let Some(slot) = lease.slot.take() {
                        reclaimed.push(slot);
                        if rooms.len() < 8 {
                            rooms.push((lease.info.room, generation));
                        }
                    }
                }
            }
            if !reclaimed.is_empty() {
                let reclaimed_slots = reclaimed.len();
                state.retired.extend(reclaimed);
                tracing::warn!(
                    rank = self
                        .rdma
                        .as_ref()
                        .map_or(self.tp_rank, |transport| transport.engine_rank),
                    stage = "epd_receive",
                    timeout_secs = timeout.as_secs_f64(),
                    reclaimed_slots,
                    ?rooms,
                    "event=ts_transfer_retirement_forced force-reclaiming stalled EPD receive slot(s) after unsafe retirement timeout; Cancel retries continue until acknowledged"
                );
            }
        }
        for retiring in state.retiring.values_mut() {
            if retiring.last_sent.is_none_or(|at| now - at >= CANCEL_RETRY) {
                let _ = self.sockets.send_coalesced(
                    &retiring.target.0,
                    retiring.target.1,
                    retiring.info.cancel_frames(),
                );
                retiring.last_sent = Some(now);
            }
        }
        while let Some((at, target, room)) = state.pending_drops.front() {
            if now.saturating_duration_since(*at) < CANCEL_RETRY {
                break;
            }
            target.notify_drop(&self.sockets, *room);
            state.pending_drops.pop_front();
        }
        if state
            .last_warning
            .is_none_or(|at| now - at >= crate::control::DRAIN_STALL)
        {
            let stalled: Vec<_> = state
                .retiring
                .values()
                .filter(|lease| {
                    lease.slot.is_some() && now - lease.since >= crate::control::DRAIN_STALL
                })
                .map(|lease| (lease.info.room, lease.info.generation))
                .take(8)
                .collect();
            if !stalled.is_empty() {
                if let Some(transport) = &self.rdma {
                    transport.report_retirement_stall("epd_receive", &stalled);
                    state.last_warning = Some(now);
                }
            }
        }
    }
}

/// An item's place in its request's receive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemState {
    /// Waiting for a slot or for its encode rank's write.
    Receiving,
    /// Handed to the data plane: its rows are being copied out, and its
    /// slot returns through [`EmbeddingReceiver::release`].
    Handed,
}

/// One item of a staged request.
#[derive(Debug)]
struct StagedItem {
    item: EmbeddingItem,
    generation: u64,
    row_start: i64,
    row_count: i64,
    slot: Option<usize>,
    state: ItemState,
    preallocated: Option<TransferInfo>,
    failure: Option<String>,
}

#[derive(Debug)]
struct Staged {
    failure: Option<String>,
    rid: String,
    since: Instant,
    items: Vec<StagedItem>,
}

/// A prefill rank's receiver of the encode nodes' embeddings.
pub struct Receiver {
    shared: Arc<Shared>,
    connect: mpsc::Sender<Connect>,
    stop: Arc<AtomicBool>,
    config: ReceiverConfig,
    http: Option<http_data::Listener>,
    pool: Option<SlotPool>,
    staged: Vec<Staged>,
    /// Handed slots whose rows the data plane has yet to copy out, and the
    /// room each serves.
    awaiting: HashMap<usize, u64>,
    timeout_logged: bool,
    next_generation: u64,
}

impl Receiver {
    /// Receive encoder embeddings without a P/D KV-transfer peer.
    pub fn start_standalone(config: ReceiverConfig, peer: PeerConfig) -> Result<Self, StartError> {
        let (incoming, _unused) = mpsc::channel();
        let transport = Transport::start(&peer, incoming)?;
        Self::start(config, transport)
    }

    /// Receive native RVQ through HTTP, without allocating a Mooncake peer.
    pub fn start_http_rvq(config: ReceiverConfig, local_ip: String) -> Result<Self, StartError> {
        if config.dtype != "torch.int32" || config.element_size != 4 || config.num_deepstack != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "HTTP EPD requires int32 RVQ without deepstack",
            )
            .into());
        }
        Self::start_transport(config, local_ip, None)
    }

    /// Register the pools with `transport`'s engine, open the status socket
    /// and start the threads.
    pub(crate) fn start(
        config: ReceiverConfig,
        transport: Arc<Transport>,
    ) -> Result<Self, StartError> {
        Self::start_transport(config, transport.local_ip.clone(), Some(transport))
    }

    fn start_transport(
        config: ReceiverConfig,
        local_ip: String,
        rdma: Option<Arc<Transport>>,
    ) -> Result<Self, StartError> {
        let receiver_id = crate::new_instance_id()?;
        let http = if let Some(transport) = &rdma {
            for region in config.pool.iter().chain(&config.deepstack_pool) {
                transport.engine().register(
                    region.base as usize,
                    region.slot_bytes as usize * region.slots,
                )?;
            }
            None
        } else {
            Some(http_data::Listener::start(&local_ip, &receiver_id)?)
        };
        let (incoming, statuses) = mpsc::channel::<Vec<Bytes>>();
        let sockets = net::Sockets::start(&local_ip, incoming)?;
        let shared = Arc::new(Shared {
            receiver_id,
            local_ip,
            rdma,
            sockets,
            tp_size: config.tp_size,
            tp_rank: config.tp_rank,
            state: Mutex::new(State {
                unsafe_retirement_timeout: crate::control::unsafe_retirement_timeout(),
                ..State::default()
            }),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let status_thread = {
            let shared = shared.clone();
            let stop = stop.clone();
            thread::Builder::new()
                .name("ts-epd-status".to_owned())
                .spawn(move || loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    match statuses.recv_timeout(SOCKET_POLL) {
                        Ok(frames) => shared.apply(&frames),
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    shared.retry_cancellations();
                })?
        };
        let (connect, messages) = mpsc::channel::<Connect>();
        {
            let shared = shared.clone();
            let connect_stop = stop.clone();
            let started = thread::Builder::new()
                .name("ts-epd-connect".to_owned())
                .spawn(move || {
                    while let Ok(message) = messages.recv() {
                        if connect_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        match message {
                            Connect::Room(room, generation, addr) => {
                                match shared.connect(room, generation, &addr) {
                                    Ok((target, fanout)) => {
                                        shared.connected(room, generation, target, fanout)
                                    }
                                    Err(reason) => {
                                        let mut state = shared.state();
                                        if state
                                            .rooms
                                            .get(&room)
                                            .is_some_and(|entry| entry.generation == generation)
                                        {
                                            state.fail(room, reason);
                                        }
                                    }
                                }
                            }
                            Connect::Evict(key) => shared.state().evict(&key),
                        }
                    }
                });
            if let Err(error) = started {
                stop.store(true, Ordering::Relaxed);
                let _ = status_thread.join();
                return Err(error.into());
            }
        }
        let pool = config
            .pool
            .map(|region| SlotPool::new(region.slots, region.slot_bytes));
        tracing::info!(
            pool = ?config.pool,
            deepstack_pool = ?config.deepstack_pool,
            port = shared.sockets.port(),
            http_port = http.as_ref().map(|listener| listener.port),
            "EPD embedding receiver up"
        );
        Ok(Self {
            shared,
            connect,
            stop,
            config,
            http,
            pool,
            staged: Vec::new(),
            awaiting: HashMap::new(),
            timeout_logged: false,
            next_generation: 0,
        })
    }

    /// The status socket's port.
    pub fn port(&self) -> u16 {
        self.shared.sockets.port()
    }

    /// Completes after the receiver's shared native transport is torn down.
    /// HTTP receivers have no native transport to wait for.
    pub fn shutdown_completion(&self) -> Option<mpsc::Receiver<()>> {
        self.shared
            .rdma
            .as_ref()
            .map(|transport| transport.shutdown_completion())
    }

    #[cfg(test)]
    pub(super) fn set_unsafe_retirement_timeout(&self, timeout: Option<Duration>) {
        self.shared.state().unsafe_retirement_timeout = timeout;
    }

    #[cfg(test)]
    pub(super) fn has_slotless_retiring(&self, room: u64) -> bool {
        self.shared
            .state()
            .retiring
            .values()
            .any(|lease| lease.info.room == room && lease.slot.is_none())
    }

    /// Bytes of `rows` rows of the main and the deepstack pool.
    fn bytes(&self, rows: i64) -> Result<(u64, u64), String> {
        receive_bytes(
            rows,
            self.config.hidden,
            self.config.element_size,
            self.config.num_deepstack,
        )
    }

    /// Advance one item: lease its slot, then send its pre-allocation once
    /// its encode rank is connected. Returns its room's state.
    fn advance(&mut self, request: usize, index: usize) -> TransferPoll {
        let (main_bytes, deep_bytes) = match self.bytes(self.staged[request].items[index].row_count)
        {
            Ok(bytes) => bytes,
            Err(reason) => {
                self.staged[request].items[index].failure = Some(reason);
                return TransferPoll::Failed;
            }
        };
        let item = &mut self.staged[request].items[index];
        if item.failure.is_some() {
            return TransferPoll::Failed;
        }
        if self.http.is_some() && main_bytes > http_data::MAX_BODY_BYTES as u64 {
            item.failure = Some("EPD RVQ HTTP shard exceeds its byte limit".to_owned());
            return TransferPoll::Failed;
        }
        let room = self.shared.state().rooms.get(&item.item.room).cloned();
        let Some(room) = room else {
            return TransferPoll::Failed;
        };
        if room.status == TransferPoll::Failed {
            item.failure = room
                .failure
                .or_else(|| Some("the encode node failed".to_owned()));
            return TransferPoll::Failed;
        }
        if item.slot.is_none() && item.row_count > 0 {
            let Some(pool) = &mut self.pool else {
                item.failure = Some(
                    "EPD receive pool is disabled (TOKENSPEED_EPD_RECV_POOL_SLOTS=0)".to_owned(),
                );
                return TransferPoll::Failed;
            };
            let deep_slot = self
                .config
                .deepstack_pool
                .map_or(0, |region| region.slot_bytes);
            if deep_bytes > deep_slot && self.config.num_deepstack > 0 {
                item.failure = Some(format!(
                    "EPD item's {deep_bytes} deepstack bytes exceed the receive pool's \
                     {deep_slot}-byte slots; raise TOKENSPEED_EPD_RECV_POOL_SLOT_MB"
                ));
                return TransferPoll::Failed;
            }
            match pool.lease(main_bytes) {
                Ok(Some(slot)) => item.slot = Some(slot),
                // Every slot is taken: wait, within the request's deadline.
                Ok(None) => return room.status,
                Err(oversized) => {
                    item.failure = Some(if self.http.is_some() {
                        format!(
                            "EPD RVQ HTTP item's {} bytes exceed the {}-byte receive slot limit",
                            oversized.bytes, oversized.slot_bytes
                        )
                    } else {
                        format!(
                            "EPD item's {} bytes exceed the receive pool's {}-byte slots; raise \
                             TOKENSPEED_EPD_RECV_POOL_SLOT_MB",
                            oversized.bytes, oversized.slot_bytes
                        )
                    });
                    return TransferPoll::Failed;
                }
            }
        }
        if item.preallocated.is_none() && room.status >= TransferPoll::Bootstrapped {
            if let Some(target) = &room.target {
                let (host, port) = &target.address;
                let pointer = |region: Option<PoolRegion>| {
                    region.map_or(0, |region| {
                        region.base + item.slot.unwrap_or(0) as u64 * region.slot_bytes
                    })
                };
                let info = TransferInfo {
                    room: item.item.room,
                    receiver_id: self.shared.receiver_id.clone(),
                    generation: item.generation,
                    endpoint: self.shared.local_ip.clone(),
                    port: self.shared.sockets.port(),
                    session_id: self.shared.session_id(),
                    http_port: self.http.as_ref().map(|listener| listener.port),
                    embedding_ptr: if self.http.is_some() {
                        item.slot.map_or(0, |slot| slot as u64 + 1)
                    } else {
                        pointer(self.config.pool)
                    },
                    deepstack_ptr: if self.config.num_deepstack > 0 {
                        pointer(self.config.deepstack_pool)
                    } else {
                        0
                    },
                    rows: item.row_count,
                    hidden: self.config.hidden,
                    dtype: self.config.dtype.clone(),
                    has_deepstack: self.config.num_deepstack > 0,
                    fanout: room.fanout,
                    row_start: item.row_start,
                    span: item.item.rows,
                };
                if let Some(listener) = &self.http {
                    if main_bytes > 0 {
                        listener
                            .inbox
                            .expect(info.room, info.generation, main_bytes as usize);
                    }
                }
                // An empty shard still asks: the encode rank counts its
                // block's requests, not their bytes.
                if let Err(error) = self.shared.sockets.send(host, *port, info.to_frames()) {
                    if let Some(listener) = &self.http {
                        listener.inbox.take(info.room, info.generation);
                    }
                    tracing::warn!(%error, "could not publish an EPD destination");
                    item.failure = Some(error.to_string());
                    self.shared.state().fail(item.item.room, error.to_string());
                    return TransferPoll::Failed;
                }
                item.preallocated = Some(info);
            }
        }
        room.status
    }

    /// Forget a failed request. A handed item already left its room and
    /// keeps its slot in `awaiting` until the copy out finished. A failed
    /// published destination remains leased until its sender retires it;
    /// slots that were never published need no remote fence. Only the rooms
    /// this request created are removed: a duplicate room never staged here.
    fn forget_failed(&mut self, staged: &Staged, now: Instant) {
        let mut state = self.shared.state();
        let mut failed_keys = Vec::new();
        for item in &staged.items {
            if item.state == ItemState::Handed {
                continue;
            }
            let entry = state.rooms.remove(&item.item.room).expect("staged room");
            debug_assert_eq!(entry.generation, item.generation);
            if let Some(key) = &entry.key {
                failed_keys.push(key.clone());
            }
            if let Some(info) = &item.preallocated {
                if let Some(listener) = &self.http {
                    // Revoking the lease fences uncommitted bodies here. We can
                    // return the credit without a remote memory retirement ACK.
                    listener.inbox.take(info.room, info.generation);
                    if let Some(target) = entry.target {
                        let (host, port) = &target.address;
                        let _ =
                            self.shared
                                .sockets
                                .send_coalesced(host, *port, info.cancel_frames());
                    }
                    state.retired.extend(item.slot);
                } else if entry.status == TransferPoll::Success {
                    // This rank's writer retired even if another rank failed
                    // after `poll` saw the success.
                    state.retired.extend(item.slot);
                } else {
                    state.retiring.insert(
                        item.generation,
                        Retiring {
                            info: info.clone(),
                            target: entry
                                .target
                                .expect("published destination has a target")
                                .address
                                .clone(),
                            rank: entry.key.expect("published destination has a rank").2,
                            slot: item.slot,
                            since: now,
                            last_sent: None,
                        },
                    );
                }
            } else {
                state.retired.extend(item.slot);
                if let Some(target) = entry.target {
                    self.shared.drop_pending(&mut state, target, item.item.room);
                }
            }
        }
        drop(state);
        for key in failed_keys {
            let _ = self.connect.send(Connect::Evict(key));
        }
        self.shared.retry_cancellations();
        self.reclaim_retired();
    }

    /// A handed room without a slot (an empty shard) has no slot return that
    /// could forget it; the settled request is its last reference.
    fn forget_empty_shards(&mut self, staged: &Staged) {
        let mut state = self.shared.state();
        for item in &staged.items {
            if item.state == ItemState::Handed && item.row_count == 0 {
                state.handed_rooms.remove(&item.item.room);
            }
        }
    }

    fn reclaim_retired(&mut self) {
        let retired = std::mem::take(&mut self.shared.state().retired);
        if let Some(pool) = &mut self.pool {
            for slot in retired {
                pool.release(slot);
            }
        }
    }
}

/// Bytes of `rows` rows of the main and the deepstack pool. A shape whose
/// byte count does not fit an i64 is an error rather than a wrapped count: a
/// wrapped one can pass a slot-capacity comparison.
fn receive_bytes(
    rows: i64,
    hidden: i64,
    element_size: i64,
    num_deepstack: i64,
) -> Result<(u64, u64), String> {
    let invalid = || {
        format!("EPD item's {rows} rows x {hidden} x {element_size} bytes do not fit a byte count")
    };
    if rows < 0 || hidden <= 0 || element_size <= 0 || num_deepstack < 0 {
        return Err(invalid());
    }
    let rows = u64::try_from(rows).map_err(|_| invalid())?;
    let width = u64::try_from(hidden).map_err(|_| invalid())?;
    let element = u64::try_from(element_size).map_err(|_| invalid())?;
    let levels = u64::try_from(num_deepstack).map_err(|_| invalid())?;
    let bound = i64::MAX as u64;
    let main = rows
        .checked_mul(width)
        .and_then(|bytes| bytes.checked_mul(element))
        .filter(|bytes| *bytes <= bound)
        .ok_or_else(invalid)?;
    let deep = main
        .checked_mul(levels)
        .filter(|bytes| *bytes <= bound)
        .ok_or_else(|| "EPD item's deepstack byte count does not fit an i64".to_owned())?;
    Ok((main, deep))
}

impl Drop for Receiver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl EmbeddingReceiver for Receiver {
    fn stage(&mut self, rid: &str, items: &[EmbeddingItem]) {
        // Reject the whole conflicting request before publishing any address.
        // It must never overwrite or later remove the first request's room.
        let mut seen = HashSet::new();
        let conflict = {
            let state = self.shared.state();
            items
                .iter()
                .find(|item| {
                    !seen.insert(item.room)
                        || state.rooms.contains_key(&item.room)
                        || state
                            .retiring
                            .values()
                            .any(|lease| lease.info.room == item.room)
                        || state.handed_rooms.contains(&item.room)
                })
                .map(|item| item.room)
        };
        if let Some(room) = conflict {
            self.staged.push(Staged {
                rid: rid.to_owned(),
                since: Instant::now(),
                items: Vec::new(),
                failure: Some(format!("duplicate EPD room {room}")),
            });
            return;
        }
        let sharded = self.config.shard && self.config.tp_size > 1;
        let mut staged_items = Vec::with_capacity(items.len());
        for item in items {
            self.next_generation = self
                .next_generation
                .checked_add(1)
                .expect("EPD lease counter exhausted");
            let generation = self.next_generation;
            let (row_start, row_count) = if sharded {
                shard_rows(item.rows, self.config.tp_rank, self.config.tp_size)
            } else {
                (0, item.rows)
            };
            self.shared.state().rooms.insert(
                item.room,
                Room {
                    generation,
                    status: TransferPoll::Bootstrapping,
                    target: None,
                    key: None,
                    fanout: 0,
                    failure: None,
                },
            );
            if self
                .connect
                .send(Connect::Room(
                    item.room,
                    generation,
                    join_host_port(&item.host, item.port),
                ))
                .is_err()
            {
                self.shared
                    .state()
                    .fail(item.room, "the EPD connect thread stopped");
            }
            staged_items.push(StagedItem {
                item: item.clone(),
                generation,
                row_start,
                row_count,
                slot: None,
                state: ItemState::Receiving,
                preallocated: None,
                failure: None,
            });
        }
        self.staged.push(Staged {
            failure: None,
            rid: rid.to_owned(),
            since: Instant::now(),
            items: staged_items,
        });
    }

    fn poll(&mut self) -> Received {
        self.reclaim_retired();
        let now = Instant::now();
        let mut received = Received {
            codes: Vec::with_capacity(self.staged.len()),
            landed: Vec::new(),
            failures: Vec::with_capacity(self.staged.len()),
        };
        for request in 0..self.staged.len() {
            if let Some(reason) = self.staged[request].failure.clone() {
                received.codes.push(0);
                received.failures.push(Some(reason));
                continue;
            }
            let mut all_landed = true;
            let mut failed = false;
            let mut newly = Vec::new();
            for index in 0..self.staged[request].items.len() {
                if self.staged[request].items[index].state == ItemState::Handed {
                    continue;
                }
                match self.advance(request, index) {
                    TransferPoll::Success => {
                        // Hand the item to the data plane right away: its
                        // slot returns once the copy finished, and the next
                        // item leases it. The room served this item only, so
                        // it ends here; its slot is a handed one now.
                        let (room, generation) = {
                            let item = &self.staged[request].items[index];
                            (item.item.room, item.generation)
                        };
                        let rvq_bytes = self
                            .http
                            .as_ref()
                            .and_then(|listener| listener.inbox.take(room, generation));
                        if self.http.is_some()
                            && self.staged[request].items[index].row_count > 0
                            && rvq_bytes.is_none()
                        {
                            self.staged[request].items[index].failure =
                                Some("RVQ HTTP success without a committed body".to_owned());
                            failed = true;
                            continue;
                        }
                        {
                            let mut state = self.shared.state();
                            if state
                                .rooms
                                .get(&room)
                                .is_some_and(|entry| entry.generation == generation)
                            {
                                state.rooms.remove(&room);
                            }
                        }
                        let item = &mut self.staged[request].items[index];
                        item.state = ItemState::Handed;
                        newly.push(LandedItem {
                            index: item.item.index,
                            slot: item.slot,
                            row_start: item.row_start,
                            row_count: item.row_count,
                            rows: item.item.rows,
                            rvq_bytes,
                        });
                        // The room is handed over even without a slot (an
                        // empty shard): a request naming it must still be
                        // refused until this one is done. Only a handed
                        // slot's return forgets it later; an empty shard's
                        // room is forgotten when the request settles.
                        self.shared.state().handed_rooms.insert(room);
                        if let Some(slot) = item.slot.take() {
                            self.awaiting.insert(slot, room);
                        }
                    }
                    TransferPoll::Failed => failed = true,
                    _ => all_landed = false,
                }
            }
            if !newly.is_empty() {
                received.landed.push(LandedItems {
                    rid: self.staged[request].rid.clone(),
                    items: newly,
                });
            }
            let staged = &self.staged[request];
            let mut failure = failed.then(|| {
                staged
                    .items
                    .iter()
                    .find_map(|item| item.failure.clone())
                    .unwrap_or_else(|| "an encode node failed the item".to_owned())
            });
            let code = if failed {
                0
            } else if all_landed {
                2
            } else if now.duration_since(staged.since) > self.config.timeout {
                failure = Some(format!(
                    "EPD embeddings timed out after {:?}; raise \
                     TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT if a longer TTFT is acceptable",
                    self.config.timeout
                ));
                if !self.timeout_logged {
                    self.timeout_logged = true;
                    tracing::warn!(
                        rid = staged.rid,
                        timeout = ?self.config.timeout,
                        "an EPD embedding receive timed out; raise \
                         TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT if a longer TTFT is acceptable"
                    );
                }
                0
            } else {
                1
            };
            received.codes.push(code);
            received.failures.push(failure);
        }
        received
    }

    fn settle(&mut self, codes: &[i64]) {
        let now = Instant::now();
        let mut leftover = Vec::new();
        for (staged, &code) in std::mem::take(&mut self.staged).into_iter().zip(codes) {
            match code {
                // Every item of a landed request was handed by `poll`; only
                // their slots wait for the copy out.
                2 => self.forget_empty_shards(&staged),
                0 => {
                    let reasons: Vec<&str> = staged
                        .items
                        .iter()
                        .filter_map(|item| item.failure.as_deref())
                        .chain(staged.failure.as_deref())
                        .collect();
                    tracing::warn!(rid = staged.rid, ?reasons, "EPD embedding receive failed");
                    self.forget_failed(&staged, now);
                    self.forget_empty_shards(&staged);
                }
                _ => leftover.push(staged),
            }
        }
        self.staged = leftover;
    }

    fn release(&mut self, slots: &[usize]) {
        self.reclaim_retired();
        self.release_slots(slots);
    }

    fn awaiting_release(&self) -> bool {
        let state = self.shared.state();
        !self.awaiting.is_empty()
            || state.retiring.values().any(|lease| lease.slot.is_some())
            || !state.retired.is_empty()
    }

    fn shards(&self) -> bool {
        self.config.shard
    }

    fn copies_pending(&self) -> bool {
        !self.awaiting.is_empty()
    }
}

impl Receiver {
    fn release_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if let Some(room) = self.awaiting.remove(&slot) {
                self.shared.state().handed_rooms.remove(&room);
                if let Some(pool) = &mut self.pool {
                    pool.release(slot);
                }
            }
        }
    }

    /// Free every handed slot as if the data plane had copied its rows out;
    /// for the tests that do not run a data plane.
    #[cfg(test)]
    pub(crate) fn release_awaiting(&mut self) {
        let slots: Vec<usize> = self.awaiting.keys().copied().collect();
        self.release_slots(&slots);
        self.reclaim_retired();
    }

    /// The pool's `(free, retiring)` slots: the second counts slots a
    /// retirement lease or a pending reclaim still owns. For the tests that
    /// check a slot's ownership; neither count leases to a new item.
    #[cfg(test)]
    pub(crate) fn pool_counts(&self) -> (usize, usize) {
        let state = self.shared.state();
        let free = self.pool.as_ref().map_or(0, |pool| pool.free());
        let held = state
            .retiring
            .values()
            .filter(|lease| lease.slot.is_some())
            .count()
            + state.retired.len();
        (free, held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parallel(tp_size: i64, dp_size: i64) -> Parallel {
        Parallel { tp_size, dp_size }
    }

    fn key(addr: &str, dp_group: i64, encode_rank: i64) -> EncodeRankKey {
        (addr.to_owned(), dp_group, encode_rank)
    }

    /// An instant older than the resolution TTL, as the tests' stale entries
    /// carry.
    fn stale() -> Instant {
        Instant::now()
            .checked_sub(RESOLUTION_TTL + Duration::from_secs(1))
            .unwrap()
    }

    #[test]
    fn an_oversized_item_fails_instead_of_wrapping() {
        assert!(receive_bytes(1, i64::MAX, 8, 0).is_err());
        assert!(receive_bytes(-1, 8, 4, 0).is_err());
        assert!(receive_bytes(1, 0, 4, 0).is_err());
        assert_eq!(receive_bytes(2, 8, 4, 3), Ok((64, 192)));
        // The deepstack rows push a fitting main count past an i64.
        assert!(receive_bytes(i64::MAX / 2, 2, 1, 1).is_ok());
        assert!(receive_bytes(i64::MAX / 2, 2, 1, 2).is_err());
    }

    #[test]
    fn cached_resolutions_expire() {
        let mut state = State::default();
        let addr = "10.0.0.9:8998";
        state.cache_parallel(addr, parallel(2, 1));
        assert_eq!(state.cached_parallel(addr), Some(parallel(2, 1)));
        // A stale entry reads as a miss, so the next room re-resolves.
        state
            .parallel
            .insert(addr.to_owned(), (parallel(2, 1), stale()));
        assert_eq!(state.cached_parallel(addr), None);

        let rank = key(addr, 0, 0);
        state.cache_connection(rank.clone(), ("10.0.0.9".to_owned(), 20001), None);
        assert_eq!(
            state.cached_connection(&rank).map(|r| r.address.clone()),
            Some(("10.0.0.9".to_owned(), 20001))
        );
        state.connections.insert(
            rank.clone(),
            Arc::new(Resolution {
                address: ("10.0.0.9".to_owned(), 20001),
                sender_id: None,
                resolved_at: stale(),
            }),
        );
        assert!(state.cached_connection(&rank).is_none());
    }

    #[test]
    fn an_eviction_drops_only_its_own_resolution() {
        let mut state = State::default();
        let node_a = key("10.0.0.9:8998", 0, 0);
        let node_b = key("10.0.0.8:8998", 1, 1);
        state.cache_parallel(&node_a.0, parallel(2, 1));
        state.cache_parallel(&node_b.0, parallel(4, 2));
        state.cache_connection(node_a.clone(), ("10.0.0.9".to_owned(), 20001), None);
        state.cache_connection(node_b.clone(), ("10.0.0.8".to_owned(), 20002), None);

        state.evict(&node_a);
        assert!(state.cached_connection(&node_a).is_none());
        assert_eq!(state.cached_parallel(&node_a.0), None);
        // Another node's resolution survives.
        assert_eq!(
            state.cached_connection(&node_b).map(|r| r.address.clone()),
            Some(("10.0.0.8".to_owned(), 20002))
        );
        assert_eq!(state.cached_parallel(&node_b.0), Some(parallel(4, 2)));
    }

    #[test]
    fn rooms_remember_the_key_their_failure_evicts() {
        let mut state = State::default();
        state.rooms.insert(
            7,
            Room {
                generation: 1,
                status: TransferPoll::Bootstrapping,
                target: None,
                key: None,
                fanout: 0,
                failure: None,
            },
        );
        let room = key("10.0.0.9:8998", 1, 2);
        state.record_key(7, 1, room.clone());
        assert_eq!(state.rooms[&7].key, Some(room.clone()));
        // Evicting the key clears the caches but leaves the room alone; the
        // room's failure handler removed it already.
        state.cache_connection(room.clone(), ("10.0.0.9".to_owned(), 20001), None);
        state.cache_parallel(&room.0, parallel(2, 1));
        state.evict(&room);
        assert!(state.cached_connection(&room).is_none());
        assert_eq!(state.cached_parallel(&room.0), None);
        assert_eq!(state.rooms[&7].key, Some(room));
        // Recording for a room that settled before its connect completed is
        // a no-op.
        state.record_key(99, 1, key("10.0.0.9:8998", 0, 0));
        assert!(!state.rooms.contains_key(&99));
    }

    #[test]
    fn stalled_epd_retirement_reports_errors_with_throttling_and_no_reclamation() {
        use crate::tests_support::NativeLibrary;
        use std::{io::Read, os::unix::net::UnixStream};

        let library = NativeLibrary::new();
        let (incoming, _messages) = mpsc::channel();
        let transport = Transport::start(
            &PeerConfig {
                library: library.path().to_owned(),
                local_ip: "127.0.0.1".to_owned(),
                protocol: "ascend_direct".to_owned(),
                ib_device: String::new(),
                regions: Vec::new(),
                engine_rank: 2,
                metrics: Some(library.retirement_metrics()),
            },
            incoming,
        )
        .unwrap();
        let (incoming, _statuses) = mpsc::channel();
        let shared = Shared {
            receiver_id: "receiver".to_owned(),
            local_ip: "127.0.0.1".to_owned(),
            rdma: Some(transport),
            sockets: net::Sockets::start("127.0.0.1", incoming).unwrap(),
            tp_size: 4,
            tp_rank: 2,
            state: Mutex::new(State::default()),
        };
        let since = Instant::now() - crate::control::DRAIN_STALL;
        shared.state().retiring.insert(
            1,
            Retiring {
                info: TransferInfo {
                    room: 42,
                    receiver_id: "receiver".to_owned(),
                    generation: 1,
                    http_port: None,
                    endpoint: "127.0.0.1".to_owned(),
                    port: shared.sockets.port(),
                    session_id: "session".to_owned(),
                    embedding_ptr: 4096,
                    deepstack_ptr: 0,
                    rows: 1,
                    hidden: 1,
                    dtype: "torch.uint8".to_owned(),
                    has_deepstack: false,
                    fanout: 1,
                    row_start: 0,
                    span: 1,
                },
                target: ("127.0.0.1".to_owned(), shared.sockets.port()),
                rank: 1,
                slot: Some(0),
                since,
                last_sent: None,
            },
        );
        let empty = TransferInfo {
            room: 43,
            generation: 2,
            rows: 0,
            row_start: 1,
            ..shared.state().retiring[&1].info.clone()
        };
        shared.state().retiring.insert(
            2,
            Retiring {
                info: empty,
                target: ("127.0.0.1".to_owned(), shared.sockets.port()),
                rank: 1,
                slot: None,
                since,
                last_sent: None,
            },
        );
        let (writer, mut reader) = UnixStream::pair().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || writer.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            shared.retry_cancellations();
            shared.retry_cancellations();
            assert_eq!(library.retirement_samples()[0]["value"], 1.0);
            shared.state().last_warning = Some(since);
            shared.retry_cancellations();
        });
        let samples = library.retirement_samples();
        assert_eq!(
            samples,
            vec![serde_json::json!({"value": 2.0, "labels": {
                "model_name": "model", "app_key": "app", "protocol": "ascend_direct",
                "stage": "epd_receive", "rank": "2"
            }})]
        );
        // A report never stands in for the expected writer's retirement ACK.
        let info = shared.state().retiring[&1].info.clone();
        shared.apply(&Reply::new(&info, 1, None).to_frames());
        assert_eq!(shared.state().retired, vec![0]);
        // The slotless cancellation still retries but cannot report pinned
        // memory after the sole physical receive slot retired.
        assert_eq!(shared.state().retiring.len(), 1);
        assert!(shared.state().retiring[&2].last_sent.is_some());
        shared.state().last_warning = Some(since);
        shared.retry_cancellations();
        assert_eq!(library.retirement_samples(), samples);
        let mut log = String::new();
        reader.read_to_string(&mut log).unwrap();
        assert_eq!(
            log.matches("event=ts_transfer_retirement_stalled").count(),
            2
        );
        assert!(
            log.contains("ERROR") && log.contains("ascend_direct") && log.contains("epd_receive")
        );
        assert!(log.contains("42") && log.contains("memory remains pinned"));
        assert!(!log.contains("43"));
    }
}
