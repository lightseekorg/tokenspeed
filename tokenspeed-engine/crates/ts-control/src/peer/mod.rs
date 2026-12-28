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

//! Replica members agree on a registered layout and progress each peer lease
//! together. The replica leader routes messages, and each member retires its own DMA.
mod attempt;
mod autonomous;
mod coordinated;
mod offers;
mod progress;
pub use autonomous::Peer;
pub(crate) use progress::CacheWait;
/// Default last-access bound shared by the versioned reader and Disk holder.
pub const DEFAULT_RETIREMENT_BOUND_MS: u32 = 300_000;

pub mod geometry;
pub mod landing;
pub mod layout;
pub mod net;
pub mod push;
mod push_stream;
pub mod read;
pub mod registered;
pub mod servicer;
pub mod v1;
pub mod wire;

use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use parking_lot::Mutex;
use ts_collective::{Group, Mesh};
use ts_scheduler::{PeerEventKind, PeerEventView, PeerFetchView, PeerLookupView, Scheduler};

use self::{
    landing::Timeouts, net::PeerNet, push::PagePusher, read::PageReader, servicer::empty_event,
};
const READ_CONCURRENCY: NonZeroUsize = NonZeroUsize::new(4).unwrap();
// Fallback teardown budget used by `Reads::drop`; `ts-host` seals and drains
// peer reads before drop so cancel-freeze grace does not spuriously quarantine.
const SHUTDOWN_BUDGET: Duration = Duration::from_secs(2);

fn join_before(worker: thread::JoinHandle<()>, deadline: Instant) -> bool {
    while !worker.is_finished() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        thread::sleep(remaining.min(Duration::from_millis(1)));
    }
    worker.join().is_ok()
}

/// Data-transfer endpoints owned by this member's peer read workers.
pub struct PeerTransfers {
    /// Read remote Device and Host pages into local destinations.
    pub reader: Arc<dyn PageReader>,
    /// Request a holder-side push for Disk pages.
    pub pusher: Arc<dyn PagePusher>,
}

/// The device-side description of the mapped peer arena and its ABI.
pub struct RegistrationGeometry {
    /// The device fields of this member.
    pub device: Vec<geometry::DeviceField>,
    /// The host pool, when present.
    pub host: Option<geometry::HostPool>,
    /// All local transfer registrations, including the host pool.
    pub regions: Vec<(usize, usize)>,
    /// The layout contract serialized by the device-side cache builder.
    pub contract: Vec<u8>,
    /// Virtual block capacities of the host cache groups.
    pub host_bounds: Vec<i64>,
    /// The cache ABI and committed checkpoint identity.
    pub semantic: [u8; 32],
}

/// Owns the native transport of a peer that follows KV memory transitions.
pub trait Registration: Send {
    /// Complete transport setup after every member has registered and before
    /// publishing any layout. Called collectively across the memory domain.
    fn preconnect(&mut self, _mesh: &mut Mesh, _domain: &Group) -> Result<(), String> {
        Ok(())
    }

    /// Retire the old registrations while their memory is still mapped.
    fn release(&mut self) -> Result<(), String>;
    /// Register the restored arena under a fresh native session.
    fn prepare(
        &mut self,
        geometry: RegistrationGeometry,
    ) -> Result<Arc<registered::Replica>, String>;
}

type PublishedLayout = Arc<Mutex<Option<(v1::Generation, Arc<registered::Replica>)>>>;

/// What a replica's peer sharing runs with.
#[derive(Debug, Clone)]
pub struct PeerSettings {
    /// The replica's name: its endpoint, `host:port`.
    pub name: String,
    /// The process's incarnation.
    pub incarnation: u64,
    /// The cache namespace's deployment id: everything that shapes a
    /// cached page's bytes but the weights.
    pub deployment_id: String,
    /// The weight version the namespace starts at.
    pub weight_version: String,
    /// The waits a landing allows itself.
    pub timeouts: Timeouts,
    /// Kept for settings compatibility. Registered offers use their own deadlines.
    pub record_lifetime: Duration,
}

/// Canonicalize DP0's non-canonical `"<host>:<port>/0"`, `"/00"`, `"/+0"`, etc.
/// aliases to `"<host>:<port>"`, matching `PeerNet::send` `u32::parse` routing.
pub fn normalize_peer_holder(endpoint: &str) -> &str {
    match endpoint.split_once('/') {
        Some((base, rank)) if !base.is_empty() && rank.parse::<u32>() == Ok(0) => base,
        _ => endpoint,
    }
}

/// A round's agreement could not be reached.
#[derive(Debug, thiserror::Error)]
pub enum PeerError {
    /// An autonomous worker exited without reporting a result.
    #[error("peer worker disconnected")]
    WorkerExited,
    /// The native scheduler rejected an operation on the worker.
    #[error("peer worker: {0}")]
    Worker(String),
    /// Remote DMA retirement could not be established. Do not recycle these pages.
    #[error(
        "peer hard pin {0:?} was not released; replace the holder engine before reusing its cache"
    )]
    UnreleasedPin(ts_scheduler::PeerLeaseView),
    /// A member's report did not decode.
    #[error("a malformed peer report")]
    Report,
    /// The endpoint did not start.
    #[error("the peer endpoint: {0}")]
    Net(#[from] ts_pd::NetError),
    /// Only the first member owns the replica's listener.
    #[error("the first peer member must own a listener, and other members must not")]
    Listener,
    /// The local replica leaders could not exchange endpoints.
    #[error("peer node listener setup: {0}")]
    Mesh(#[from] ts_collective::Error),
    /// The configured peer driver cannot serve this replica.
    #[error("incompatible peer landing tier or replica size")]
    Topology,
    /// The scheduler or registered control cannot support the requested peer operation.
    #[error("peer configuration: {0}")]
    Configuration(&'static str),
    /// A thread did not start.
    #[error("starting a peer thread: {0}")]
    Thread(#[from] std::io::Error),
}

/// Scheduler feedback agreed by all replica members.
#[derive(Default)]
pub struct PeerRound {
    /// The agreed peer clock.
    pub now_us: i64,
    /// Reader feedback in agreed order. The offer protocol applies holder votes separately.
    pub events: Vec<PeerEventView>,
    /// Confirmed remote intervals for per-request usage attribution.
    pub landed: Vec<(String, i32, i32)>,
    /// Attribution for lookup decisions and failed landings on the reporting owner.
    pub decisions: Vec<(String, &'static str)>,
}

impl PeerRound {
    fn only_landings(&self) -> bool {
        !self.events.is_empty()
            // A sibling reservation start only updates admission timing. The
            // gate records it together with these completions after publish.
            && self.decisions.iter().all(|(_, reason)| *reason == "landing")
            && self.events.len() == self.landed.len()
            && self
                .events
                .iter()
                .zip(&self.landed)
                .all(|(e, (rid, start, end))| {
                    e.kind == PeerEventKind::FetchDone
                        && &e.request_id == rid
                        && *start >= 0
                        && start < end
                        && e.num_tokens == *end
                })
    }

    fn has_feedback(&self) -> bool {
        !self.events.is_empty() || !self.decisions.is_empty() || !self.landed.is_empty()
    }
}

/// A bound peer endpoint, owned continuously from binding through startup.
pub struct PeerListener {
    net: Arc<PeerNet>,
    received: mpsc::Receiver<Vec<Bytes>>,
    inbox: Arc<Mutex<VecDeque<(Instant, v1::Message)>>>,
    versioned_wake: Arc<DriverWake>,
}

/// The public listener dispatches both holder requests and reader replies.
struct NodeRoutes {
    own_rank: u32,
    local_ports: HashMap<u32, u16>,
}

impl NodeRoutes {
    fn dispatch(&self, net: &PeerNet, mut frames: Vec<Bytes>) -> Option<Vec<Bytes>> {
        let rank = match frames.as_slice() {
            // The original two-frame address names DP rank zero.
            [_, _] => 0,
            [destination, _, _] => {
                let Ok(bytes) = destination.as_ref().try_into() else {
                    tracing::warn!(
                        bytes = destination.len(),
                        "invalid peer destination rank frame"
                    );
                    return None;
                };
                let rank = u32::from_be_bytes(bytes);
                frames.remove(0);
                rank
            }
            _ => {
                tracing::warn!(frames = frames.len(), "unexpected peer message frame count");
                return None;
            }
        };
        if rank == self.own_rank {
            return Some(frames);
        }
        if let Some(port) = self.local_ports.get(&rank) {
            if let Err(error) = net.forward(*port, frames) {
                tracing::warn!(rank, %error, "peer message could not be forwarded");
            }
        } else {
            tracing::warn!(
                rank,
                own_rank = self.own_rank,
                "peer destination rank is not on this node"
            );
        }
        None
    }

    /// Route public traffic independently of the local holder's scheduler lock.
    fn start(
        self,
        net: &Arc<PeerNet>,
        incoming: mpsc::Receiver<Vec<Bytes>>,
    ) -> std::io::Result<mpsc::Receiver<Vec<Bytes>>> {
        let net = Arc::downgrade(net);
        let (local, received) = mpsc::channel();
        thread::Builder::new()
            .name("ts-peer-router".into())
            .spawn(move || {
                for frames in incoming {
                    let Some(net) = net.upgrade() else { break };
                    if let Some(frames) = self.dispatch(&net, frames) {
                        if local.send(frames).is_err() {
                            break;
                        }
                    }
                }
            })?;
        Ok(received)
    }
}

impl PeerListener {
    /// Bind on `host` at `port` (0 lets the OS choose) and return the listener.
    /// Its port stays reserved while the caller prepares the replica's name
    /// and scheduler, then moves the listener into `Peer::start`.
    pub fn bind(host: &str, port: u16) -> Result<Self, PeerError> {
        let (incoming, received) = mpsc::channel();
        let net = Arc::new(PeerNet::start(host, port, incoming)?);
        Ok(Self {
            net,
            received,
            inbox: Arc::default(),
            versioned_wake: Arc::default(),
        })
    }

    /// Bind one public control endpoint for the node. Its replica leaders
    /// exchange private loopback ports once, before they advertise readiness.
    pub fn bind_node(
        mesh: &mut Mesh,
        group_id: u32,
        leaders: &[(usize, u32)],
        host: &str,
        port: u16,
    ) -> Result<Self, PeerError> {
        let ranks = leaders.iter().map(|&(rank, _)| rank).collect();
        let group = Group::new(group_id, ranks, mesh.rank())?;
        // Reserve the public port before the OS assigns any loopback ports.
        let public = if group.index() == 0 {
            Some(Self::bind(host, port)?)
        } else {
            None
        };
        mesh.broadcast(&group, 0, Vec::new())?;
        let mut listener = match public {
            Some(listener) => listener,
            None => Self::bind("127.0.0.1", 0)?,
        };
        let ports = mesh.all_gather_i64(&group, &[i64::from(listener.port())])?;
        if group.index() == 0 {
            let routes = NodeRoutes {
                own_rank: leaders[0].1,
                local_ports: leaders
                    .iter()
                    .zip(ports)
                    .skip(1)
                    .map(|(&(_, rank), row)| (rank, row[0] as u16))
                    .collect(),
            };
            listener.received = routes.start(&listener.net, listener.received)?;
        }
        Ok(listener)
    }

    /// Return the bound port, including the OS-selected port when binding to 0.
    pub fn port(&self) -> u16 {
        self.net.port()
    }

    /// Leader's versioned traffic, already routed by DP.
    pub fn versioned_channel(&self) -> VersionedChannel {
        VersionedChannel {
            net: self.net.clone(),
            inbox: self.inbox.clone(),
            versioned_wake: self.versioned_wake.clone(),
        }
    }
}

/// Communication endpoints owned by a registered replica leader.
pub struct VersionedChannel {
    net: Arc<PeerNet>,
    inbox: Arc<Mutex<VecDeque<(Instant, v1::Message)>>>,
    versioned_wake: Arc<DriverWake>,
}

#[derive(Default)]
struct DriverWake(std::sync::OnceLock<thread::Thread>);

impl DriverWake {
    fn register(&self) {
        // Earlier arrivals are in the queue; arrivals after the first drain must wake us.
        self.0.set(thread::current()).expect("one protocol worker");
    }

    fn notify(&self) {
        if let Some(worker) = self.0.get() {
            worker.unpark();
        }
    }
}

/// Where a member's data plane reports, in plan order, that a plan with
/// landings ran its device prerequisites: the stores reading blocks the plan
/// granted, its copies and zeroing, the forwards in flight. Only then may the
/// holder's pages be read into the plan's blocks.
#[derive(Debug, Clone)]
pub struct PeerFence(mpsc::Sender<Instant>);

impl PeerFence {
    /// The oldest such plan not yet reported ran its device work.
    pub fn ready(&self) {
        // A stopped loop has nothing left to read.
        let _ = self.0.send(Instant::now());
    }
}

fn start_endpoint(
    listener: PeerListener,
    published: PublishedLayout,
) -> Result<VersionedChannel, PeerError> {
    let channel = listener.versioned_channel();
    let PeerListener {
        net,
        received,
        inbox,
        versioned_wake,
        ..
    } = listener;
    let net = Arc::downgrade(&net);
    thread::Builder::new()
        .name("ts-peer-demux".into())
        .spawn(move || {
            for frames in received {
                if let [kind, payload] = frames.as_slice() {
                    if kind.as_ref() == b"q" && payload.first() == Some(&0x10) {
                        if let Some(v1::Message::LayoutReq(id, to)) =
                            v1::Message::decode(payload, false)
                        {
                            let published = published.lock();
                            let Some((generation, layout)) = published.as_ref() else {
                                continue;
                            };
                            let reply = v1::Message::LayoutReply(
                                id,
                                generation.clone(),
                                layout.semantic,
                                layout.digest,
                                layout.descriptor.clone(),
                            );
                            let Some(net) = net.upgrade() else { return };
                            if let Err(error) = net.versioned(&to, &reply) {
                                tracing::warn!(to, %error, "peer layout reply not sent");
                            }
                        } else {
                            tracing::debug!(
                                bytes = payload.len(),
                                version = payload.get(1),
                                "dropped unrecognized or cross-version peer layout request"
                            );
                        }
                        continue;
                    }
                    if payload
                        .first()
                        .is_some_and(|tag| (0x11..=0x18).contains(tag))
                    {
                        if matches!(kind.as_ref(), b"q" | b"r") {
                            if let Some(message) =
                                v1::Message::decode(payload, kind.as_ref() == b"r")
                            {
                                let mut queue = inbox.lock();
                                if queue.len() < 128 {
                                    queue.push_back((Instant::now(), message));
                                    versioned_wake.notify();
                                }
                            } else {
                                tracing::debug!(
                                    kind = ?kind,
                                    bytes = payload.len(),
                                    version = payload.get(1),
                                    "dropped unrecognized or cross-version peer v1 frame"
                                );
                            }
                        }
                        continue;
                    }
                }
            }
        })?;
    Ok(channel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_arrival_after_an_empty_drain_wakes_the_new_worker() {
        let wake = DriverWake::default();
        let (send, queue) = mpsc::channel();
        let (empty, drained) = mpsc::channel();
        let (handled, result) = mpsc::channel();
        thread::scope(|scope| {
            let wake_ref = &wake;
            let worker = scope.spawn(move || {
                wake_ref.register();
                assert!(queue.try_recv().is_err());
                empty.send(()).unwrap();
                loop {
                    thread::park();
                    if let Ok(message) = queue.try_recv() {
                        handled.send(message).unwrap();
                        break;
                    }
                }
            });
            drained.recv().unwrap();
            send.send(17).unwrap();
            wake.notify();
            let received = result.recv_timeout(Duration::from_secs(3));
            // Let a broken worker exit as well, so a regression fails instead of hanging CI.
            worker.thread().unpark();
            assert_eq!(received.unwrap(), 17);
        });
    }
}

#[cfg(test)]
mod gate_batch_checks {
    use super::*;

    pub(super) fn done(rid: &str) -> PeerRound {
        let mut b = PeerRound::default();
        let mut e = servicer::empty_event();
        e.kind = PeerEventKind::FetchDone;
        e.request_id = rid.to_string();
        e.num_tokens = 8;
        b.events.push(e);
        b.landed.push((rid.to_string(), 0, 8));
        b
    }

    #[test]
    fn complete_acks_may_publish_together() {
        let mut starts = PeerRound::default();
        assert!(!starts.only_landings());
        starts.decisions.push(("sibling".to_owned(), "landing"));
        assert!(!starts.only_landings());
        let mut b = done("one");
        assert!(b.only_landings());
        let mut c = done("two");
        b.events.append(&mut c.events);
        b.landed.append(&mut c.landed);
        assert!(b.only_landings());
        b.landed.swap(0, 1);
        assert!(!b.only_landings());
    }

    #[test]
    fn mixed_or_failed_batches_stay_at_the_head() {
        let mut b = done("one");
        b.decisions.push(("two".to_owned(), "lookup_miss"));
        assert!(!b.only_landings());
        b.decisions.clear();
        b.events[0].num_tokens = 0;
        assert!(!b.only_landings());
        b.events[0].num_tokens = 8;
        b.events[0].kind = PeerEventKind::FetchFrozen;
        assert!(!b.only_landings());
        b.events.push(servicer::empty_event());
        assert!(!b.only_landings());
    }
}
