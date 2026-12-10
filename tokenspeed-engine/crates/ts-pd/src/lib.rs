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
    /// Decode was asked to reuse unfenced KV without a positive deadline.
    #[error("unsafe Decode retirement requires a positive Decode waiting timeout")]
    InvalidRetirementTimeout,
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

/// The engine and sockets both roles share.
struct Transport {
    library: Arc<ts_mooncake::Library>,
    local_ip: String,
    protocol: String,
    engine_rank: i64,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    ib_device: String,
    /// The device ranges registered with the engine.
    regions: Vec<(usize, usize)>,
    /// Replaced when a sleeping Decode rank wakes under a fresh session.
    engine: RwLock<Arc<Engine>>,
    /// Cache writes can replace their engine without changing the address
    /// advertised to EPD senders that still use the public engine.
    cache_sender: Mutex<CacheSender>,
    /// An opaque failed WRITE may outlive its call, even on a sender
    /// replaced by another worker. Keep those exact registrations alive
    /// until the failed Prefill instance exits. This lock never covers
    /// native initialization, registration, or transfer.
    untracked_engines: Mutex<Vec<Arc<Engine>>>,
    sockets: net::Sockets,
}

struct CacheSender {
    engine: Arc<Engine>,
    /// The cache incarnation last addressed through each transport endpoint.
    sessions: HashMap<String, String>,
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
            untracked_engines: Mutex::new(Vec::new()),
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
        if !self.untracked_engines.lock().unwrap().is_empty() {
            return Err("cannot release regions after an untracked cache WRITE".to_owned());
        }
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
    /// reuse the pages right after). Other transports are not known to fence
    /// a remote writer this way. This relies on `ts_mooncake_unregister`
    /// returning success only after it deregistered the range on every
    /// device.
    fn deregistration_fences_writes(&self) -> bool {
        self.protocol == "rdma"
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
        Self::write_on_engine(&engine, session, copies, || true)
    }

    /// Address one cache incarnation without retaining the native keys of
    /// an earlier cache that used the same endpoint. Mooncake's current C
    /// ABI has no segment invalidation call, so replace only the sender.
    fn write_cache(
        &self,
        session: &str,
        cache_id: &str,
        copies: &[Copy],
        may_submit: impl Fn() -> bool,
    ) -> Result<(), ts_mooncake::Error> {
        if session.is_empty() {
            return Err(ts_mooncake::Error::InvalidWrite("empty target session"));
        }
        let engine = {
            let mut sender = self
                .cache_sender
                .lock()
                .expect("the cache sender lock is poisoned");
            if !self.untracked_engines.lock().unwrap().is_empty() {
                return Err(ts_mooncake::Error::WriteCancelled);
            }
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
                )?;
                for &(addr, length) in &self.regions {
                    engine.register(addr, length)?;
                }
                sender.engine = Arc::new(engine);
                sender.sessions.clear();
            }
            sender
                .sessions
                .insert(session.to_owned(), cache_id.to_owned());
            sender.engine.clone()
        };
        let result = Self::write_on_engine(&engine, session, copies, may_submit);
        if matches!(result, Err(ts_mooncake::Error::Transfer { .. })) {
            let mut untracked = self.untracked_engines.lock().unwrap();
            if !untracked.iter().any(|old| Arc::ptr_eq(old, &engine)) {
                untracked.push(engine);
            }
        }
        result
    }

    fn write_on_engine(
        engine: &Engine,
        session: &str,
        copies: &[Copy],
        may_submit: impl Fn() -> bool,
    ) -> Result<(), ts_mooncake::Error> {
        for copy in copies {
            match copy {
                Copy::Pages(grid) => {
                    engine.write_pages_while(session, grid, DESCRIPTOR_BATCH, &may_submit)?
                }
                Copy::Spans {
                    sources,
                    destinations,
                    lengths,
                } => {
                    if sources.len() != destinations.len() || sources.len() != lengths.len() {
                        return Err(ts_mooncake::Error::Shape(
                            "sources, destinations and lengths",
                        ));
                    }
                    for ((sources, destinations), lengths) in sources
                        .chunks(DESCRIPTOR_BATCH)
                        .zip(destinations.chunks(DESCRIPTOR_BATCH))
                        .zip(lengths.chunks(DESCRIPTOR_BATCH))
                    {
                        if !may_submit() {
                            return Err(ts_mooncake::Error::WriteCancelled);
                        }
                        engine.write(session, sources, destinations, lengths)?;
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
