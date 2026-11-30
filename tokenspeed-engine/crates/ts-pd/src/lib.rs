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
    LandedRequest, PdError, PdEvent, RemotePrefill, TransferPeer,
};
pub use decode::{DecodeConfig, DecodeOutbox, DecodePeer};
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

/// Default maximum descriptors per `Copy::Spans` WRITE batch when the
/// sub-page burst heuristic triggers (more than `512` spans `<= 4096 B`).
/// Splitting large bursts of tiny RDMA WRITE WQEs (e.g. DFLASH SWA 256B
/// head-sharded slices) avoids overflowing shallow RoCE switch egress buffers
/// while leaving `Copy::Pages` and pure large-span transfers at
/// `DESCRIPTOR_BATCH` by default.
///
/// Setting `TOKENSPEED_PD_SPAN_BATCH` explicitly bypasses the heuristic and
/// caps every `Copy::Spans` batch to `1..=4096` unconditionally (`0` disables
/// splitting and forces `DESCRIPTOR_BATCH`).
const DEFAULT_SPAN_DESCRIPTOR_BATCH: usize = 512;

/// Span byte length at or below which a descriptor counts as a small sub-page
/// span when deciding whether to apply `DEFAULT_SPAN_DESCRIPTOR_BATCH`.
const SMALL_SPAN_MAX_BYTES: u64 = 4096;

fn parse_span_descriptor_batch_value(raw: &str) -> Result<usize, String> {
    let parsed = raw.trim().parse::<usize>().map_err(|_| {
        format!(
            "TOKENSPEED_PD_SPAN_BATCH must be 0 (disable) or an integer in 1..={DESCRIPTOR_BATCH}, got {raw:?}"
        )
    })?;
    if parsed == 0 {
        return Ok(DESCRIPTOR_BATCH);
    }
    if parsed > DESCRIPTOR_BATCH {
        return Err(format!(
            "TOKENSPEED_PD_SPAN_BATCH must be 0 (disable) or an integer in 1..={DESCRIPTOR_BATCH}, got {parsed}"
        ));
    }
    Ok(parsed)
}

fn span_descriptor_batch_override_from_env() -> Result<Option<usize>, StartError> {
    match std::env::var("TOKENSPEED_PD_SPAN_BATCH") {
        Ok(raw) => parse_span_descriptor_batch_value(&raw)
            .map(Some)
            .map_err(StartError::Config),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(StartError::Config(format!(
            "TOKENSPEED_PD_SPAN_BATCH: {error}"
        ))),
    }
}

fn span_descriptor_batch_for(lengths: &[u64], override_batch: Option<usize>) -> usize {
    if let Some(batch) = override_batch {
        return batch.clamp(1, DESCRIPTOR_BATCH);
    }
    if lengths.len() <= DEFAULT_SPAN_DESCRIPTOR_BATCH {
        return DESCRIPTOR_BATCH;
    }
    // Count small spans rather than averaging across the whole Copy::Spans
    // list: a mixed transfer can combine large state spans (e.g. linear
    // attention) with thousands of 256B DFLASH SWA spans in one list.
    let small_spans = lengths
        .iter()
        .filter(|&&len| len <= SMALL_SPAN_MAX_BYTES)
        .count();
    if small_spans > DEFAULT_SPAN_DESCRIPTOR_BATCH {
        DEFAULT_SPAN_DESCRIPTOR_BATCH
    } else {
        DESCRIPTOR_BATCH
    }
}

/// Detect whether the configured PD transport runs over RoCE (Ethernet RDMA)
/// or `ascend_direct`, rather than lossless InfiniBand or a non-RDMA transport.
///
/// Supports optional RDMA `device:port` entries in `ib_device` (for example
/// `mlx5_0:1`). Fails closed (`false`) when sysfs is unavailable or when any
/// configured device/port reports `InfiniBand`, ensuring lossless IB clusters
/// incur zero default incast pacing.
fn detect_roce_transport_in(sysfs_root: &std::path::Path, protocol: &str, ib_device: &str) -> bool {
    if protocol == "ascend_direct" {
        return true;
    }
    if protocol != "rdma" {
        return false;
    }
    let configured: Vec<String> = ib_device
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let devices: Vec<String> = if configured.is_empty() {
        let Ok(entries) = std::fs::read_dir(sysfs_root) else {
            return false;
        };
        entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect()
    } else {
        configured
    };
    if devices.is_empty() {
        return false;
    }
    let mut saw_ethernet = false;
    let mut saw_infiniband = false;
    for dev in devices {
        let (dev_name, port_filter) = match dev.split_once(':') {
            Some((name, port)) if !name.is_empty() && !port.is_empty() => (name, Some(port)),
            _ => (dev.as_str(), None),
        };
        let ports_dir = sysfs_root.join(dev_name).join("ports");
        let port_paths: Vec<std::path::PathBuf> = match port_filter {
            Some(port) => vec![ports_dir.join(port)],
            None => {
                let Ok(ports) = std::fs::read_dir(&ports_dir) else {
                    continue;
                };
                ports.filter_map(|e| e.ok()).map(|e| e.path()).collect()
            }
        };
        for port_path in port_paths {
            let Ok(layer) = std::fs::read_to_string(port_path.join("link_layer")) else {
                continue;
            };
            match layer.trim() {
                "Ethernet" => saw_ethernet = true,
                "InfiniBand" => saw_infiniband = true,
                _ => {}
            }
        }
    }
    saw_ethernet && !saw_infiniband
}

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
    /// An environment-configured PD transport knob is malformed or out of range.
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

/// The engine and sockets both roles share.
struct Transport {
    library: Arc<ts_mooncake::Library>,
    local_ip: String,
    protocol: String,
    engine_rank: i64,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    ib_device: String,
    roce_transport: bool,
    span_batch_override: Option<usize>,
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

impl Transport {
    fn start(
        config: &PeerConfig,
        incoming: std::sync::mpsc::Sender<Vec<bytes::Bytes>>,
    ) -> Result<Arc<Self>, StartError> {
        let span_batch_override = span_descriptor_batch_override_from_env()?;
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
        let roce_transport = detect_roce_transport_in(
            std::path::Path::new("/sys/class/infiniband"),
            &config.protocol,
            &config.ib_device,
        );
        Ok(Arc::new(Self {
            library,
            local_ip: config.local_ip.clone(),
            protocol: config.protocol.clone(),
            engine_rank: config.engine_rank,
            metrics: config.metrics.clone(),
            ib_device: config.ib_device.clone(),
            roce_transport,
            span_batch_override,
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
    /// reuse the pages right after). Other transports are not known to fence
    /// a remote writer this way. This relies on `ts_mooncake_unregister`
    /// returning success only after it deregistered the range on every
    /// device.
    fn deregistration_fences_writes(&self) -> bool {
        self.protocol == "rdma"
    }

    /// Whether this transport was detected as Ethernet RDMA (RoCE) / Ascend direct.
    fn is_roce(&self) -> bool {
        self.roce_transport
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
        Self::write_on_engine(&engine, session, copies, self.span_batch_override)
    }

    /// Address one cache incarnation without retaining the native keys of
    /// an earlier cache that used the same endpoint. Mooncake's current C
    /// ABI has no segment invalidation call, so replace only the sender.
    fn write_cache(
        &self,
        session: &str,
        cache_id: &str,
        copies: &[Copy],
    ) -> Result<(), ts_mooncake::Error> {
        let engine = {
            let mut sender = self
                .cache_sender
                .lock()
                .expect("the cache sender lock is poisoned");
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
        Self::write_on_engine(&engine, session, copies, self.span_batch_override)
    }

    fn write_on_engine(
        engine: &Engine,
        session: &str,
        copies: &[Copy],
        span_batch_override: Option<usize>,
    ) -> Result<(), ts_mooncake::Error> {
        for copy in copies {
            match copy {
                Copy::Pages(grid) => engine.write_pages(session, grid, DESCRIPTOR_BATCH)?,
                Copy::Spans {
                    sources,
                    destinations,
                    lengths,
                } => {
                    let batch = span_descriptor_batch_for(lengths, span_batch_override);
                    for start in (0..sources.len()).step_by(batch) {
                        let end = (start + batch).min(sources.len());
                        engine.write(
                            session,
                            &sources[start..end],
                            &destinations[start..end],
                            &lengths[start..end],
                        )?;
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

    #[test]
    fn span_descriptor_batch_only_splits_large_subpage_bursts() {
        let small_short = vec![256u64; 512];
        assert_eq!(
            span_descriptor_batch_for(&small_short, None),
            DESCRIPTOR_BATCH
        );

        let small_burst = vec![256u64; 1536];
        assert_eq!(
            span_descriptor_batch_for(&small_burst, None),
            DEFAULT_SPAN_DESCRIPTOR_BATCH
        );

        let large_burst = vec![65_536u64; 1536];
        assert_eq!(
            span_descriptor_batch_for(&large_burst, None),
            DESCRIPTOR_BATCH
        );

        // Large spans mixed with a large burst of small spans must still split.
        let mut mixed_burst = vec![1_048_576u64; 64];
        mixed_burst.extend(std::iter::repeat_n(256u64, 1536));
        assert_eq!(
            span_descriptor_batch_for(&mixed_burst, None),
            DEFAULT_SPAN_DESCRIPTOR_BATCH
        );

        assert_eq!(span_descriptor_batch_for(&large_burst, Some(256)), 256);
        assert_eq!(
            span_descriptor_batch_for(&small_burst, Some(99_999)),
            DESCRIPTOR_BATCH
        );

        // Env parsing: 0 disables splitting (DESCRIPTOR_BATCH); malformed/out-of-range fails.
        assert_eq!(
            parse_span_descriptor_batch_value("0").unwrap(),
            DESCRIPTOR_BATCH
        );
        assert_eq!(parse_span_descriptor_batch_value("512").unwrap(), 512);
        assert_eq!(
            parse_span_descriptor_batch_value("4096").unwrap(),
            DESCRIPTOR_BATCH
        );
        assert!(parse_span_descriptor_batch_value("").is_err());
        assert!(parse_span_descriptor_batch_value("abc").is_err());
        assert!(parse_span_descriptor_batch_value("-1").is_err());
        assert!(parse_span_descriptor_batch_value("4097").is_err());
    }

    #[test]
    fn detect_roce_transport_distinguishes_ethernet_from_infiniband() {
        let root = std::env::temp_dir().join(format!(
            "ts_pd_roce_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let write_layer = |dev: &str, port: &str, layer: &str| {
            let dir = root.join(dev).join("ports").join(port);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("link_layer"), format!("{layer}\n")).unwrap();
        };
        write_layer("mlx5_0", "1", "Ethernet");
        write_layer("mlx5_1", "1", "InfiniBand");
        write_layer("mlx5_2", "1", "Ethernet");
        write_layer("mlx5_2", "2", "InfiniBand");

        assert!(detect_roce_transport_in(&root, "rdma", "mlx5_0"));
        assert!(detect_roce_transport_in(&root, "rdma", "mlx5_0:1"));
        assert!(!detect_roce_transport_in(&root, "rdma", "mlx5_1"));
        assert!(!detect_roce_transport_in(&root, "rdma", "mlx5_0,mlx5_1"));
        assert!(!detect_roce_transport_in(
            &root,
            "rdma",
            "mlx5_0:1,mlx5_1:1"
        ));
        assert!(detect_roce_transport_in(&root, "rdma", "mlx5_2:1"));
        assert!(!detect_roce_transport_in(&root, "rdma", "mlx5_2:2"));
        assert!(!detect_roce_transport_in(&root, "rdma", "mlx5_2"));
        assert!(!detect_roce_transport_in(&root, "rdma", ""));
        assert!(!detect_roce_transport_in(&root, "tcp", "mlx5_0"));
        assert!(detect_roce_transport_in(&root, "ascend_direct", ""));

        let _ = std::fs::remove_dir_all(root.join("mlx5_1"));
        let _ = std::fs::remove_dir_all(root.join("mlx5_2"));
        assert!(detect_roce_transport_in(&root, "rdma", ""));

        let _ = std::fs::remove_dir_all(&root);
        assert!(!detect_roce_transport_in(&root, "rdma", ""));
    }
}

#[cfg(test)]
#[path = "../tests/unit/transport.rs"]
mod transport_tests;
