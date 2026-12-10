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

//! TokenSpeed's PD transfer peer (RFC 0002): one rank's half of moving a
//! request's KV from the prefill node to the decode node.
//!
//! The peer owns the Mooncake transfer engine, the P/D handshake over ZMQ,
//! the bootstrap-server HTTP calls, the room states, the transfer workers
//! and the per-round agreement on transfer progress. It also plans
//! everything that needs the ranks' cache layouts ([`layout`]): the routes
//! between unequal Prefill and Decode rank sets, the block manifests read
//! off the plans' block tables, and the copies one transfer makes. The data
//! plane only builds the rank's cache transfer contract at startup and
//! tells the forward thread when a plan's remote stream may go out
//! ([`PrefillOutbox`], [`DecodeOutbox`]). The bootstrap server the nodes
//! rendezvous through is here too ([`bootstrap`]). Cache registrations carry
//! an independent cache identity as well as a transport address; both P/D
//! nodes must use this protocol version.
//!
//! Completion metadata carries the prefill's first-token logprob and optional
//! packed full-vocabulary Top-K row beside the token and draft candidates. The
//! row is owned CPU bytes, retained for the room's lifetime and copied into the
//! completion frame. Decode moves it into the request's output; the transfer
//! peer does not normalize scores or publish application-owned blobs.

mod batch;
pub mod bootstrap;
mod control;
mod decode;
pub mod epd;
mod http;
pub mod layout;
mod net;
mod prefill;
pub mod readiness;
mod status;
mod watchdog;
mod wire;

#[cfg(test)]
mod tests_support;

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

pub use batch::BatchRows;
pub use bootstrap::{BootstrapServer, Registry};
pub use control::{
    BootstrapInfo, EmbeddingChunk, EmbeddingItem, EmbeddingReceiver, EmbeddingSender, LandedItem,
    LandedItems, PdError, PdEvent, Readiness, Received, RemotePrefill, TransferPeer,
};
pub use decode::{
    DecodeConfig, DecodeOutbox, DecodePeer, PendingRemotePrefill, RemotePrefillHandoverError,
};
pub use layout::{
    registration::{PrefillLayout, PrefillRoute},
    LayoutError,
};
pub use net::{NetError, SendError, Sockets};
pub use prefill::{Layerwise, PrefillConfig, PrefillOutbox, PrefillPeer};
pub use status::TransferPoll;
use ts_mooncake::{Engine, PageGrid};
pub use wire::StatusMessage;

/// An incarnation must not inherit the identity of a reused address.
fn new_instance_id() -> std::io::Result<String> {
    use std::io::Read;
    let mut random = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
    Ok(format!("{:032x}", u128::from_be_bytes(random)))
}

/// What one transfer copies, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Copy {
    /// A pages x fields grid.
    Pages(PageGrid),
    /// Contiguous spans: source, destination, length each.
    Spans {
        /// Local addresses.
        sources: Vec<u64>,
        /// The peer's addresses.
        destinations: Vec<u64>,
        /// Byte counts.
        lengths: Vec<u64>,
    },
}

impl Copy {
    /// Whether this descriptor issues a native call: every page grid issues
    /// one, while spans with no sources issue none.
    pub(crate) fn issues_call(&self) -> bool {
        match self {
            Copy::Pages(_) => true,
            Copy::Spans { sources, .. } => !sources.is_empty(),
        }
    }

    /// Bytes this descriptor moves.
    pub fn bytes(&self) -> u64 {
        match self {
            Copy::Pages(grid) => {
                let per_page: u64 = grid
                    .fields
                    .iter()
                    .map(|field| {
                        debug_assert!(field[4] >= 0, "negative per-page byte length");
                        u64::try_from(field[4]).unwrap_or(0)
                    })
                    .sum();
                grid.src_pages.len() as u64 * per_page
            }
            Copy::Spans { lengths, .. } => lengths.iter().sum(),
        }
    }
}

/// The most descriptors one WRITE batch carries.
const DESCRIPTOR_BATCH: usize = 4096;

/// A peer that failed to start.
#[derive(Debug, thiserror::Error)]
pub enum StartError {
    /// The transfer engine failed.
    #[error(transparent)]
    Engine(#[from] ts_mooncake::Error),
    /// The control sockets failed.
    #[error(transparent)]
    Net(#[from] NetError),
    /// A thread did not start.
    #[error("starting a PD thread: {0}")]
    Thread(#[from] std::io::Error),
    /// The cache incarnation could not get an independent identity.
    #[error("creating a cache identity: {0}")]
    CacheIdentity(std::io::Error),
    /// The rank's cache transfer contract is malformed.
    #[error(transparent)]
    Layout(#[from] LayoutError),
    /// The role's configuration is inconsistent with its transport.
    #[error("invalid PD configuration: {0}")]
    Config(String),
}

/// What both roles start from.
#[derive(Debug, Clone)]
pub struct PeerConfig {
    /// The Mooncake library (`libtokenspeed_transfer_engine.so`).
    pub library: PathBuf,
    /// This rank's address peers reach it at (`get_local_ip_by_remote`).
    pub local_ip: String,
    /// The native transport selected by the data plane at startup.
    pub protocol: String,
    /// The RDMA devices to use, comma-separated; empty for all.
    pub ib_device: String,
    /// The device ranges to register: the cache arena or its regions.
    pub regions: Vec<(usize, usize)>,
    /// This rank's global rank, for messages.
    pub engine_rank: i64,
    /// The transfer metrics, when the engine exports metrics.
    pub metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
}

/// Why a cache write failed, as far as the room's pages are concerned.
#[derive(Debug, thiserror::Error)]
pub(crate) enum WriteFailure {
    /// The call failed before it submitted anything: creating or registering
    /// the engine that would carry it, or argument validation before this
    /// batch's first native call. No remote write can reach the pages, so the
    /// room's cancellation needs no fence.
    #[error(transparent)]
    NotSubmitted(ts_mooncake::Error),
    /// A native copy may have been issued and its outcome is unknown,
    /// including a partial batch. Only a write fence retires such a room.
    #[error(transparent)]
    Uncertain(ts_mooncake::Error),
}

impl WriteFailure {
    /// Whether the state must withhold the room's cancellation until the rank
    /// restarts (`crate::prefill::State::uncertain`).
    pub(crate) fn may_have_landed(&self) -> bool {
        matches!(self, Self::Uncertain(_))
    }

    /// The native error, whatever its classification.
    pub(crate) fn into_error(self) -> ts_mooncake::Error {
        match self {
            Self::NotSubmitted(error) | Self::Uncertain(error) => error,
        }
    }
}

/// The engine and sockets both roles share.
struct Transport {
    library: Arc<ts_mooncake::Library>,
    local_ip: String,
    protocol: String,
    pub(crate) engine_rank: i64,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    ib_device: String,
    /// The device ranges registered with the engine.
    regions: Vec<(usize, usize)>,
    /// Replaced when a sleeping Decode rank wakes under a fresh session.
    engine: RwLock<Arc<Engine>>,
    /// Cache writes can replace their engine without changing the address
    /// advertised to EPD senders that still use the public engine.
    cache_sender: Mutex<CacheSender>,
    sockets: net::Sockets,
}

struct CacheSender {
    engine: Arc<Engine>,
    /// The cache incarnation last addressed through each transport endpoint.
    sessions: HashMap<String, String>,
}

/// Whether a transport's deregistration is a write fence.
pub(crate) fn transport_fences_writes(protocol: &str) -> bool {
    protocol == "rdma"
}

impl Transport {
    fn start(
        config: &PeerConfig,
        incoming: std::sync::mpsc::Sender<Vec<bytes::Bytes>>,
    ) -> Result<Arc<Self>, StartError> {
        let library = ts_mooncake::Library::load(&config.library)?;
        let engine = Engine::start(
            library.clone(),
            &config.local_ip,
            &config.protocol,
            &config.ib_device,
        )?;
        for &(addr, length) in &config.regions {
            engine.register(addr, length)?;
        }
        tracing::info!(
            session = engine.session_id(),
            protocol = config.protocol,
            ib_device = config.ib_device,
            "Mooncake transfer engine ready"
        );
        let sockets = net::Sockets::start(&config.local_ip, incoming)?;
        let engine = Arc::new(engine);
        Ok(Arc::new(Self {
            library,
            local_ip: config.local_ip.clone(),
            protocol: config.protocol.clone(),
            engine_rank: config.engine_rank,
            metrics: config.metrics.clone(),
            ib_device: config.ib_device.clone(),
            regions: config.regions.clone(),
            engine: RwLock::new(engine.clone()),
            cache_sender: Mutex::new(CacheSender {
                engine,
                sessions: HashMap::new(),
            }),
            sockets,
        }))
    }

    /// The engine transfers run on.
    fn engine(&self) -> Arc<Engine> {
        self.engine
            .read()
            .expect("the engine lock is poisoned")
            .clone()
    }

    /// The id peers address this rank's memory by.
    fn session_id(&self) -> String {
        self.engine().session_id().to_owned()
    }

    /// Deregister the cache before a sleep unmaps its memory.
    fn release_regions(&self) -> Result<(), String> {
        let engine = self.engine();
        let sender = self
            .cache_sender
            .lock()
            .expect("the cache sender lock is poisoned");
        let mut engines = vec![engine.clone()];
        if !Arc::ptr_eq(&engine, &sender.engine) {
            engines.push(sender.engine.clone());
        }
        self.unregister_regions(&engines, "memory_release")
    }

    /// Register the re-mapped cache after a wake; with `fresh_session`
    /// under a new engine, so no peer keeps writing with the keys of the
    /// pages the sleep freed.
    fn restore_regions(&self, fresh_session: bool) -> Result<(), String> {
        let engine = if fresh_session {
            Arc::new(
                Engine::start(
                    self.library.clone(),
                    &self.local_ip,
                    &self.protocol,
                    &self.ib_device,
                )
                .map_err(|error| error.to_string())?,
            )
        } else {
            self.engine()
        };
        let mut sender = self
            .cache_sender
            .lock()
            .expect("the cache sender lock is poisoned");
        let mut failed = self
            .regions
            .iter()
            .filter(|&&(addr, length)| engine.register(addr, length).is_err())
            .count();
        if !fresh_session && !Arc::ptr_eq(&engine, &sender.engine) {
            failed += self
                .regions
                .iter()
                .filter(|&&(addr, length)| sender.engine.register(addr, length).is_err())
                .count();
        }
        if failed > 0 {
            return Err(format!(
                "Mooncake failed to register {failed} cache region(s) after the memory resume"
            ));
        }
        if fresh_session {
            tracing::info!(session = engine.session_id(), "a fresh transfer session");
            *self.engine.write().expect("the engine lock is poisoned") = engine.clone();
            sender.engine = engine;
            sender.sessions.clear();
        }
        Ok(())
    }

    /// Whether deregistering the cache from an engine stops every peer
    /// write through that engine's keys. An RDMA NIC checks each incoming
    /// write against the destination's registration, and deregistration
    /// returns only once the NIC no longer uses it (the kernel may unpin and
    /// reuse the pages right after). This relies on `ts_mooncake_unregister`
    /// returning success only after it deregistered the range on every
    /// device.
    ///
    /// The Ascend direct transport (`ascend_direct`, built on ADXL) is not
    /// such a fence: Mooncake disconnects an engine's peer sessions before
    /// deregistering, but ADXL's deregistration only unregisters the range
    /// locally and neither waits for nor refuses writes already submitted,
    /// and its engine teardown drains only local bookkeeping. No ADXL or
    /// HIXL postcondition on outstanding writes is documented; the HIXL
    /// build states a precondition instead (clients disconnected before
    /// deregistration), which its callers must uphold.
    fn deregistration_fences_writes(&self) -> bool {
        crate::transport_fences_writes(&self.protocol)
    }

    /// A new engine with the cache registered, not yet addressed by peers.
    fn fresh_engine(&self) -> Result<Arc<Engine>, String> {
        let engine = Engine::start(
            self.library.clone(),
            &self.local_ip,
            &self.protocol,
            &self.ib_device,
        )
        .map_err(|error| error.to_string())?;
        for &(addr, length) in &self.regions {
            engine
                .register(addr, length)
                .map_err(|error| error.to_string())?;
        }
        Ok(Arc::new(engine))
    }

    /// Run transfers on `engine` and tell peers its session from now on.
    /// Returns the engines it replaced.
    fn install_engine(&self, engine: Arc<Engine>) -> Vec<Arc<Engine>> {
        let mut sender = self
            .cache_sender
            .lock()
            .expect("the cache sender lock is poisoned");
        tracing::info!(session = engine.session_id(), "a fresh transfer session");
        let public = std::mem::replace(
            &mut *self.engine.write().expect("the engine lock is poisoned"),
            engine.clone(),
        );
        let private = std::mem::replace(&mut sender.engine, engine);
        sender.sessions.clear();
        if Arc::ptr_eq(&public, &private) {
            vec![public]
        } else {
            vec![public, private]
        }
    }

    /// Deregister the cache from `engines`, which [`Transport::install_engine`]
    /// replaced. On success no peer write through their keys lands any more
    /// where [`Transport::deregistration_fences_writes`].
    fn deregister(&self, engines: &[Arc<Engine>]) -> Result<(), String> {
        self.unregister_regions(engines, "revocation")
    }

    fn unregister_regions(&self, engines: &[Arc<Engine>], stage: &str) -> Result<(), String> {
        let mut failed = 0;
        let mut errors = Vec::new();
        for engine in engines {
            for &(addr, _) in &self.regions {
                if let Err(error) = engine.unregister(addr) {
                    failed += 1;
                    if errors.len() < 8 {
                        errors.push(format!("session={} {error}", engine.session_id()));
                    }
                }
            }
        }
        if failed == 0 {
            return Ok(());
        }
        let error = format!("Mooncake failed to deregister {failed} cache region(s) during {stage}; memory must remain allocated");
        tracing::error!(
            rank = self.engine_rank,
            protocol = self.protocol,
            stage,
            failed_regions = failed,
            ?errors,
            %error,
            "event=ts_transfer_deregistration_failed"
        );
        if let Some(metrics) = &self.metrics {
            metrics.record_retirement_error(&self.protocol, stage, self.engine_rank);
        }
        Err(error)
    }

    /// Called only by each owner's throttled drain diagnostic. A stall
    /// is not an attempted deregistration or a safe memory-release fence.
    fn report_retirement_stall(&self, stage: &str, stalled: impl std::fmt::Debug) {
        tracing::error!(
            rank = self.engine_rank,
            protocol = self.protocol,
            stage,
            ?stalled,
            "event=ts_transfer_retirement_stalled memory remains pinned; no write-retirement fence"
        );
        if let Some(metrics) = &self.metrics {
            metrics.record_retirement_error(&self.protocol, stage, self.engine_rank);
        }
    }

    /// Run one transfer's copies to `session`.
    fn write(&self, session: &str, copies: &[Copy]) -> Result<(), ts_mooncake::Error> {
        let engine = self.engine();
        Self::write_on_engine(&engine, session, copies, &|| {}).map_err(WriteFailure::into_error)
    }

    /// The engine that addresses `session`'s `cache_id` without retaining the
    /// native keys of an earlier cache that used the same endpoint. Mooncake's
    /// current C ABI has no segment invalidation call, so replace only the
    /// sender.
    ///
    /// Only creating or registering the fresh engine maps to
    /// [`WriteFailure::NotSubmitted`]: no copy is issued before it. That work
    /// happens under the sender lock and is part of the caller's transfer
    /// task, so a caller that bounds the task counts it.
    ///
    /// `on_sender_held` runs exactly once, after the lock is acquired and
    /// before any engine work: a caller that bounds the task's native work
    /// starts its clock there, so queueing behind another writer's slow but
    /// healthy sender replacement is not charged to its worker.
    fn cache_engine(
        &self,
        session: &str,
        cache_id: &str,
        on_sender_held: &mut dyn FnMut(),
    ) -> Result<Arc<Engine>, WriteFailure> {
        let mut sender = self
            .cache_sender
            .lock()
            .expect("the cache sender lock is poisoned");
        on_sender_held();
        if sender
            .sessions
            .get(session)
            .is_some_and(|previous| previous != cache_id)
        {
            let engine = Engine::start(
                self.library.clone(),
                &self.local_ip,
                &self.protocol,
                &self.ib_device,
            )
            .map_err(WriteFailure::NotSubmitted)?;
            for &(addr, length) in &self.regions {
                engine
                    .register(addr, length)
                    .map_err(WriteFailure::NotSubmitted)?;
            }
            sender.engine = Arc::new(engine);
            sender.sessions.clear();
        }
        sender
            .sessions
            .insert(session.to_owned(), cache_id.to_owned());
        Ok(sender.engine.clone())
    }

    /// Run one transfer's copies to `session`, reporting each native call's
    /// return through `progress`, so a caller that bounds a write task can
    /// restart its budget at the copy-call boundary rather than at the batch
    /// boundary. A call that fails after it reached its native entry point may
    /// have been submitted partway; one that fails argument validation before
    /// it, with no earlier call issued in this batch, submitted nothing.
    pub(crate) fn write_on_engine(
        engine: &Engine,
        session: &str,
        copies: &[Copy],
        progress: &dyn Fn(),
    ) -> Result<(), WriteFailure> {
        fn classify(error: ts_mooncake::Error, issued: bool) -> WriteFailure {
            if !issued && error.is_before_submission() {
                WriteFailure::NotSubmitted(error)
            } else {
                WriteFailure::Uncertain(error)
            }
        }
        let mut issued = false;
        for copy in copies {
            match copy {
                Copy::Pages(grid) => {
                    engine
                        .write_pages(session, grid, DESCRIPTOR_BATCH)
                        .map_err(|error| classify(error, issued))?;
                    issued = true;
                    progress();
                }
                Copy::Spans {
                    sources,
                    destinations,
                    lengths,
                } => {
                    // Validate before slicing: the wrapper rejects mismatched
                    // columns, and slicing first would panic instead.
                    if sources.len() != destinations.len() || sources.len() != lengths.len() {
                        return Err(classify(
                            ts_mooncake::Error::Shape("sources, destinations and lengths"),
                            issued,
                        ));
                    }
                    for start in (0..sources.len()).step_by(DESCRIPTOR_BATCH) {
                        let end = (start + DESCRIPTOR_BATCH).min(sources.len());
                        engine
                            .write(
                                session,
                                &sources[start..end],
                                &destinations[start..end],
                                &lengths[start..end],
                            )
                            .map_err(|error| classify(error, issued))?;
                        issued = true;
                        progress();
                    }
                }
            }
        }
        Ok(())
    }
}

/// Sleep `duration` unless `stop` fires first; returns whether it fired.
fn sleep_or_stop(stop: &std::sync::mpsc::Receiver<()>, duration: Duration) -> bool {
    !matches!(
        stop.recv_timeout(duration),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "negative per-page byte length")]
    fn negative_per_page_length_triggers_debug_assertion() {
        Copy::Pages(PageGrid {
            src_pages: vec![1],
            dst_pages: vec![2],
            fields: vec![[0, 0, 0, 0, -1]],
        })
        .bytes();
    }

    #[test]
    fn copy_bytes_counts_pages_and_spans() {
        let grid = Copy::Pages(PageGrid {
            src_pages: vec![1, 2],
            dst_pages: vec![3, 4],
            fields: vec![[0, 0, 0, 0, 128], [0, 0, 0, 0, 64]],
        });
        assert_eq!(grid.bytes(), 2 * (128 + 64));
        let spans = Copy::Spans {
            sources: vec![0, 0],
            destinations: vec![0, 0],
            lengths: vec![10, 20],
        };
        assert_eq!(spans.bytes(), 30);
    }
}

#[cfg(test)]
#[path = "../tests/unit/transport.rs"]
mod transport_tests;
