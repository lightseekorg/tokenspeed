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

//! One TokenSpeed engine rank with its control plane in Rust.
//!
//! The launching Python interpreter imports this extension and enters the
//! scheduling loop on its main thread with the GIL released. The forward
//! thread runs the Python data plane; completion queries acquire the GIL.
//!
//! The extension also serves a shared L2 pool's owner, which is no rank
//! (`shared_l2_owner`).

mod cache_events;
mod data_plane;
mod encode;
mod host_spans;
mod logging;
mod pd;
mod peer;
mod shared_l2;
mod shared_l2_owner;

use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::Duration,
};

use pyo3::{
    prelude::*,
    types::{PyBytes, PyTuple},
};
use ts_collective::{Group, Listener, Mesh};
use ts_control::{
    batch_log::BatchLogConfig,
    control::ControlConfig,
    eplb::{Algorithm, Controller, EplbConfig, EplbSpecs, COMMIT_DELAY_FORWARDS},
    event_loop::{EventLoop, LoopConfig, LoopError, PrefillDelay, Ranks, Subsystems},
    grammar::{GrammarConfig, Grammars, ReasoningGrammar},
    ingress::{IngressLimits, LogprobServability},
    json_framing::{JsonFraming, MessageBoundary},
    kv_events::{KvEventPublisher, KvEventsConfig},
    output::{FinishLog, OutputProcessor, Role},
    startup,
    transport::{EngineTransport, TransportError},
};
use ts_metrics::{
    DiskMetrics, EngineLabels, EngineMetrics, Exporter, KvTransferMetrics, L3Labels, L3Metrics,
    MetricsConfig,
};
use ts_scheduler::Scheduler;
use ts_wire::EngineCoreReadyResponse;

use crate::data_plane::PythonDataPlane;

/// Rust's allocations go to mimalloc. The control thread allocates for every
/// row of every round (scheduler events, outputs, the batches' columns); with
/// glibc's allocator those allocations also contend with the forward thread's
/// frees of the C++ plans the control thread built, as glibc returns a chunk
/// to the arena that allocated it under that arena's lock. mimalloc frees
/// across threads without one, and allocates small objects faster. Python,
/// the C++ scheduler and the kernels keep the system allocator; nothing
/// allocated on one side is freed on the other, as every boundary copies.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// How long the host waits for the frontend's INIT and for the other ranks
/// to connect.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(600);

// Protocol 3 extends weight-load agreement with replica-wide memory transitions.
const WEIGHT_UPDATE_PROTOCOL: u32 = 2;
const WEIGHT_UPDATE_WITH_MEMORY_TRANSITIONS_PROTOCOL: u32 = 3;

/// Collective group ids. Replicas are disjoint, and so are pipelines, so each
/// kind shares one id.
const DP_GROUP: u32 = 0;
const REPLICA_GROUP: u32 = 1;
const PP_GROUP: u32 = 2;
const EP_GROUP: u32 = 3;
const PEER_NODE_GROUP: u32 = 4;

#[derive(Debug, thiserror::Error)]
enum HostError {
    #[error("{0}")]
    Interpreter(String),
    #[error("python:\n{0}")]
    Python(String),
    #[error("data plane: {0}")]
    DataPlane(String),
    #[error("the ready response does not decode: {0}")]
    Ready(#[from] ts_wire::Error),
    #[error("frontend: {0}")]
    Transport(#[from] TransportError),
    #[error("rank mesh: {0}")]
    Collective(#[from] ts_collective::Error),
    #[error(transparent)]
    Metrics(#[from] ts_metrics::MetricsError),
    #[error(transparent)]
    KvEvents(#[from] ts_control::kv_events::KvEventsError),
    #[error("the L3 store: {0}")]
    Storage(#[from] ts_mooncake::Error),
    #[error("the Disk tier: {0}")]
    Disk(#[from] ts_control::disk::DiskError),
    #[error(transparent)]
    Loop(#[from] LoopError),
    #[error("the EPD embedding sender: {0}")]
    Sender(#[from] ts_pd::StartError),
    #[error("the encode loop: {0}")]
    Encode(#[from] ts_control::encode::EncodeError),
    #[error("peer prefix sharing: {0}")]
    Peer(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

fn attr_is_mmap_register(settings: &Bound<'_, PyAny>) -> PyResult<bool> {
    if settings.is_none() {
        return Ok(false);
    }
    let value = settings.getattr("host_alloc_mode")?;
    if value.is_none() {
        return Ok(false);
    }
    Ok(value.extract::<String>()? == "mmap_register")
}

pub(crate) fn is_ascend_direct_protocol(protocol: &str) -> bool {
    matches!(protocol, "ascend_direct" | "ascend")
}

/// Whether Mooncake AscendDirect buffer-pool mode is active in this process.
/// Matches Mooncake's `TransferExecutorBase` check: any present
/// `ASCEND_BUFFER_POOL` value enables buffer-pool mode except the exact string
/// `"0:0"`. In buffer-pool mode Mooncake copies through its internal buffer
/// pool instead of calling `aclrtHostRegister` on external Host L2 mappings, so
/// Host L2 must not defer CANN registration to it. Keep in sync with
/// `python/tokenspeed/runtime/cache/l3/config.py::MooncakeStoreConfig.ascend_direct_buffer_pool_enabled`.
pub(crate) fn ascend_direct_buffer_pool_enabled() -> bool {
    std::env::var_os("ASCEND_BUFFER_POOL").is_some_and(|raw| raw != "0:0")
}

fn l3_registers_cann_host(l3: Option<&ts_l3::Settings>) -> bool {
    !ascend_direct_buffer_pool_enabled()
        && l3.is_some_and(|settings| {
            matches!(
                &settings.store,
                ts_l3::StoreSettings::Mooncake { setup, .. }
                    if is_ascend_direct_protocol(&setup.protocol)
            )
        })
}

fn l3_cann_host_region_lengths(l3: Option<&ts_l3::Settings>) -> Option<Vec<usize>> {
    l3.and_then(|settings| (settings.host.len > 0).then(|| vec![settings.host.len]))
}

/// Complete external CANN Host L2 registration and deferred restore warm-up.
/// If warm-up fails after submitting DMA and the device fence cannot prove
/// retirement, quarantine both the native registration owner and the backing
/// Python allocation until process exit rather than unregistering live DMA.
fn finish_cann_host_registration<Owner>(
    owner: Owner,
    mark_registered: impl FnOnce() -> Result<(), HostError>,
    sync_host_cache: impl FnOnce() -> Result<(), HostError>,
    retain_backing: impl FnOnce(),
) -> Result<Owner, HostError> {
    match mark_registered() {
        Ok(()) => Ok(owner),
        Err(error) => {
            if let Err(sync_error) = sync_host_cache() {
                tracing::error!(
                    %sync_error,
                    "Host cache device fence failed after deferred registration error; \
                     quarantining native registration and backing Host mapping until process exit"
                );
                std::mem::forget(owner);
                retain_backing();
            }
            Err(error)
        }
    }
}

/// Maximum time rank shutdown waits for queued Decode PD handoffs to flush
/// before treating retirement as unproven and quarantining native state.
const PD_SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

/// Stop the forward thread, drain PD handoffs, fence Host cache DMA when
/// required, and release native subsystems. When PD flush times out or the
/// device fence fails, DMA retirement is unproven: quarantine both the event
/// loop (preventing L3/Peer/Disk unregistration) and the backing Python Host
/// mapping until process exit.
fn shutdown_event_loop<Loop>(
    mut event_loop: Loop,
    join_and_flush: impl FnOnce(&mut Loop) -> bool,
    needs_host_cache_sync: bool,
    sync_host_cache: impl FnOnce() -> Result<(), HostError>,
    retain_backing: impl FnOnce(),
    close_python: impl FnOnce() -> Result<(), HostError>,
) -> Result<(), HostError> {
    if !join_and_flush(&mut event_loop) {
        tracing::warn!(
            "PD handoff flush timed out during shutdown; \
             quarantining native registrations and backing Host mapping until process exit"
        );
        std::mem::forget(event_loop);
        retain_backing();
        return Err(HostError::Interpreter(
            "PD handoff flush timed out during shutdown".into(),
        ));
    }
    if needs_host_cache_sync {
        if let Err(sync_error) = sync_host_cache() {
            tracing::error!(
                %sync_error,
                "Host cache device fence failed during shutdown; \
                 quarantining native registrations and backing Host mapping until process exit"
            );
            std::mem::forget(event_loop);
            retain_backing();
            return Err(sync_error);
        }
    }
    drop(event_loop);
    if ts_mooncake::teardown_failed() {
        tracing::warn!(
            "Mooncake native unregister failed during teardown; affected registrations were quarantined"
        );
    }
    close_python()
}

fn validate_cann_host_registration(
    host_mmap_register: bool,
    l3_registers: bool,
    peer_registers: bool,
) -> PyResult<()> {
    if host_mmap_register && l3_registers && peer_registers {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mmap_register Host L2 cannot be registered by both L3 Mooncake ascend_direct and peer sharing ascend_direct",
        ));
    }
    Ok(())
}

/// The data plane's `DiskSettings` (`cache/disk.py`), or None without the
/// Disk tier. Storage mismatches raise ValueError. Python inspection
/// exceptions propagate to the caller.
fn disk_settings(settings: &Bound<'_, PyAny>) -> PyResult<Option<ts_control::disk::DiskSettings>> {
    if settings.is_none() {
        return Ok(None);
    }
    let backend: String = settings.getattr("backend")?.extract()?;
    let host_mmap_register = attr_is_mmap_register(settings)?;
    let backend = match backend.as_str() {
        "psync" if host_mmap_register => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mmap_register requires io_uring with the Disk tier",
            ));
        }
        "io_uring" => ts_disk::Backend::IoUring,
        "psync" => ts_disk::Backend::Psync,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported Disk tier I/O backend {other:?}"
            )))
        }
    };
    let groups: Vec<(usize, usize, usize)> = settings.getattr("groups")?.extract()?;
    let layout = |num_lcm_blocks: usize| -> PyResult<ts_l3::HostLayout> {
        Ok(ts_l3::HostLayout {
            groups: groups
                .iter()
                .map(|&(packing, block_bytes, shard_count)| ts_l3::GroupLayout {
                    packing,
                    block_bytes,
                    shard_count,
                })
                .collect(),
            lcm_block_bytes: settings.getattr("lcm_block_bytes")?.extract()?,
            num_lcm_blocks,
            owner_rank: settings.getattr("owner_rank")?.extract()?,
            tp_rank: settings.getattr("tp_rank")?.extract()?,
        })
    };
    let host_buffer: usize = settings.getattr("host_buffer")?.extract()?;
    let host_buffer_bytes: usize = settings.getattr("host_buffer_bytes")?.extract()?;
    let host_owner = settings.getattr("host_owner")?;
    let matches_host_buffer =
        || -> PyResult<bool> {
            let torch = settings.py().import("torch")?;
            if !host_owner.is_instance(&torch.getattr("Tensor")?)?
                || host_owner
                    .getattr("device")?
                    .getattr("type")?
                    .extract::<String>()?
                    != "cpu"
                || !host_owner
                    .getattr("layout")?
                    .eq(torch.getattr("strided")?)?
                || !host_owner
                    .call_method0("is_contiguous")?
                    .extract::<bool>()?
                || host_owner.call_method0("is_neg")?.extract::<bool>()?
                || host_owner.call_method0("is_conj")?.extract::<bool>()?
            {
                return Ok(false);
            }
            let address = host_owner.call_method0("data_ptr")?.extract::<usize>()?;
            let elements = host_owner.call_method0("numel")?.extract::<usize>()?;
            let element_bytes = host_owner
                .call_method0("element_size")?
                .extract::<usize>()?;
            Ok(address == host_buffer
                && elements.checked_mul(element_bytes) == Some(host_buffer_bytes))
        };
    if !matches_host_buffer()? {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "host_owner must be a contiguous CPU tensor matching host_buffer and host_buffer_bytes",
        ));
    }
    // The tensor can be rebound independently of the registered address.
    let untyped_storage = host_owner.call_method0("untyped_storage")?;
    let storage_nbytes = untyped_storage.call_method0("nbytes")?.extract::<usize>()?;
    if storage_nbytes < host_buffer_bytes {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "host_owner storage is smaller than host_buffer_bytes",
        ));
    }
    if host_buffer_bytes > 0 {
        let storage_ptr = untyped_storage
            .call_method0("data_ptr")?
            .extract::<usize>()?;
        let in_storage = host_buffer != 0
            && storage_ptr != 0
            && host_buffer >= storage_ptr
            && host_buffer
                .checked_add(host_buffer_bytes)
                .zip(storage_ptr.checked_add(storage_nbytes))
                .is_some_and(|(buffer_end, storage_end)| buffer_end <= storage_end);
        if !in_storage {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "host_buffer byte range must lie within host_owner storage",
            ));
        }
    }
    let host_owner = PyTuple::new(settings.py(), [&host_owner, &untyped_storage])?
        .into_any()
        .unbind();
    Ok(Some(ts_control::disk::DiskSettings {
        file: std::path::PathBuf::from(settings.getattr("file")?.extract::<String>()?),
        file_bytes: settings.getattr("file_bytes")?.extract()?,
        executor: ts_disk::ExecutorConfig {
            backend,
            queue_depth: settings.getattr("queue_depth")?.extract()?,
            write_queue_depth: settings.getattr("write_queue_depth")?.extract()?,
            max_io_bytes: settings.getattr("max_io_bytes")?.extract()?,
            write_bytes_per_second: settings.getattr("write_bytes_per_second")?.extract()?,
        },
        host: ts_l3::HostBuffer {
            base: host_buffer,
            len: host_buffer_bytes,
        },
        host_owner: Arc::new(host_owner),
        host_layout: layout(settings.getattr("num_host_lcm_blocks")?.extract()?)?,
        disk_layout: layout(settings.getattr("num_disk_lcm_blocks")?.extract()?)?,
        max_operations: settings.getattr("max_operations")?.extract()?,
        push_ring_bytes: settings.getattr("push_ring_bytes")?.extract()?,
    }))
}

fn python_error(py: Python<'_>, error: PyErr) -> HostError {
    HostError::Python(data_plane::describe(py, &error))
}

struct Args {
    control_fd: i32,
    enable_async_logging: bool,
    cache_events: Option<cache_events::Settings>,
}

/// The control and forward threads report to the same launcher.
static LAUNCHER_FAILURE: OnceLock<LauncherFailure> = OnceLock::new();

struct LauncherFailure {
    notification: OnceLock<()>,
    logged: Mutex<HashSet<String>>,
    parent: Option<libc::pid_t>,
}

impl LauncherFailure {
    #[allow(unsafe_code)]
    fn for_parent() -> Self {
        // SAFETY: getppid has no preconditions.
        let parent = unsafe { libc::getppid() };
        Self {
            notification: OnceLock::new(),
            logged: Mutex::new(HashSet::new()),
            parent: (parent > 0).then_some(parent),
        }
    }

    /// Wait for the first signal attempt. Only its caller receives the error,
    /// so it can report it after publishing any failure state.
    #[allow(unsafe_code)]
    fn notify(&self) -> std::io::Result<bool> {
        let mut result = Ok(false);
        self.notification.get_or_init(|| {
            // Keep logging and Python outside this initialization: concurrent
            // reporters wait here until the signal attempt has completed.
            let failed = self.parent.is_some_and(|parent| {
                // SAFETY: parent is positive. A parent in an outer PID
                // namespace is 0 and must not become a process-group signal.
                // Only notify the launcher that originally owned this rank.
                unsafe { libc::getppid() == parent && libc::kill(parent, libc::SIGUSR1) != 0 }
            });
            result = if failed {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(true)
            };
        });
        result
    }

    fn log_signal_error(error: std::io::Error) {
        tracing::error!(%error, "could not notify the launcher");
    }

    fn report(&self, error: impl std::fmt::Display) {
        if let Err(error) = self.notify() {
            Self::log_signal_error(error);
        }
        let error = error.to_string();
        let distinct = self
            .logged
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(error.clone());
        if distinct {
            // Synchronous logging can stall on a blocked output stream.
            // Release the diagnostic lock before calling the writer.
            tracing::error!("{error}");
        }
    }
}

/// Load once at startup; Python is called only by the background exporter.
fn trace_provider(config: &Bound<'_, PyAny>) -> PyResult<Option<ts_control::trace::TraceProvider>> {
    let callback = config.getattr("trace_provider")?;
    if callback.is_none() {
        return Ok(None);
    }
    if !callback.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "trace provider must be callable",
        ));
    }
    let callback = callback.unbind();
    Ok(Some(Arc::new(move |rid| {
        Python::attach(|py| {
            match callback
                .call1(py, (rid,))
                .and_then(|value| value.extract::<Option<(String, Option<String>)>>(py))
            {
                Ok(context) => context,
                Err(error) => {
                    tracing::warn!(%error, "trace provider failed; retaining native context");
                    None
                }
            }
        })
    })))
}

/// OTLP tracing as the Python server args carry it.
struct TraceConfig {
    endpoint: String,
    sample_ratio: f64,
    provider: Option<ts_control::trace::TraceProvider>,
}

/// What `rust_host.HostConfig` carries.
struct HostConfig {
    handshake_address: String,
    engine_index: u16,
    ready_response: Vec<u8>,
    in_flight_depth: usize,
    limits: IngressLimits,
    stream_interval: i64,
    spec_num_tokens: Option<usize>,
    ngram_context_len: usize,
    request_token_history: bool,
    request_token_history_lookback: Option<usize>,
    physical_context_len: i64,
    kv_total_pages: i64,
    /// Effective token capacity of the usable KV pool.
    kv_token_capacity: i64,
    /// With `--enable-startup-requests`, what sizes the requests the engine
    /// serves itself before it registers.
    startup: Option<startup::Limits>,
    rank: usize,
    replica_ranks: Vec<usize>,
    pp_ranks: Option<Vec<usize>>,
    dp_ranks: Option<Vec<usize>>,
    collective_bind_host: String,
    controls: ControlConfig,
    metrics: Metrics,
    batch_log: BatchLogConfig,
    finish_log: FinishLog,
    /// OTLP tracing: the endpoint and sample ratio, when tracing is on.
    trace: Option<TraceConfig>,
    /// The scheduler records KV cache events.
    kv_events: bool,
    /// Where this rank publishes them, if it does.
    kv_events_publisher: Option<KvEventsConfig>,
    /// With the L3 storage tier, the executor's settings.
    l3: Option<ts_l3::Settings>,
    /// With the Disk tier, its file and executor's settings.
    disk: Option<ts_control::disk::DiskSettings>,
    /// Host L2 uses an Ascend `mmap_register` mapping that must outlive
    /// in-flight Host cache DMA at shutdown.
    host_mmap_register: bool,
    /// `--enable-eplb`: the rebalance's settings.
    eplb: Option<Eplb>,
    /// An EPD prefill node: it receives image embeddings from encode
    /// workers.
    epd_receive_enabled: bool,
    epd_admission: Option<(usize, std::time::Duration)>,
    /// Grammar-constrained decoding's settings, if it is on.
    grammar: Option<GrammarConfig>,
    /// The data plane fills bitmasks from the matchers' committed state.
    eager_grammar: bool,
    /// The fused role's prefill-delay gate, `(attempt_interval,
    /// any_interval)` in rounds plus `--prefill-single-round`, when
    /// `--prefill-attempt-interval` is set.
    prefill_delay: Option<PrefillDelay>,
}

/// `rust_host.HostConfig.eplb`.
struct Eplb {
    config: EplbConfig,
    /// The EP group in EP-rank order, when it has more than one rank.
    ep_ranks: Option<Vec<usize>>,
}

impl Eplb {
    fn specs(specs: &Bound<'_, PyAny>) -> PyResult<EplbSpecs> {
        Ok(EplbSpecs {
            num_layers: specs.getattr("num_layers")?.extract()?,
            num_logical_experts: specs.getattr("num_logical_experts")?.extract()?,
            num_physical_experts: specs.getattr("num_physical_experts")?.extract()?,
            ep_size: specs.getattr("ep_size")?.extract()?,
            ep_rank: specs.getattr("ep_rank")?.extract()?,
            ep_rank_nodes: specs.getattr("ep_rank_nodes")?.extract()?,
            all_to_all_ep: specs.getattr("all_to_all_ep")?.extract()?,
            num_groups: specs.getattr("num_groups")?.extract()?,
            num_nodes: specs.getattr("num_nodes")?.extract()?,
        })
    }

    fn from_python(eplb: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if eplb.is_none() {
            return Ok(None);
        }
        let specs = Self::specs(&eplb.getattr("specs")?)?;
        let draft_specs = eplb.getattr("draft_specs")?;
        let algorithm: String = eplb.getattr("algorithm")?.extract()?;
        let algorithm = Algorithm::resolve(
            &algorithm,
            specs.num_groups.map(|groups| groups as i64),
            specs.num_nodes as i64,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let ep_ranks: Vec<usize> = eplb.getattr("ep_ranks")?.extract()?;
        Ok(Some(Self {
            config: EplbConfig {
                specs,
                draft_specs: if draft_specs.is_none() {
                    None
                } else {
                    Some(Self::specs(&draft_specs)?)
                },
                rebalance_num_iterations: eplb.getattr("rebalance_num_iterations")?.extract()?,
                window_size: eplb.getattr("window_size")?.extract()?,
                layers_per_chunk: eplb.getattr("layers_per_chunk")?.extract()?,
                algorithm,
                commit_delay_forwards: COMMIT_DELAY_FORWARDS,
            },
            ep_ranks: (ep_ranks.len() > 1).then_some(ep_ranks),
        }))
    }
}

/// The host's reasoning parser settings (`rust_host.ReasoningGrammar`).
fn reasoning_grammar(reasoning: &Bound<'_, PyAny>) -> PyResult<Option<ReasoningGrammar>> {
    if reasoning.is_none() {
        return Ok(None);
    }
    let boundary = reasoning.getattr("boundary")?;
    let markers: Option<(i32, i32)> = reasoning.getattr("markers")?.extract()?;
    let bounded: Option<String> = reasoning.getattr("bounded")?.extract()?;
    if markers.is_some() != bounded.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ReasoningGrammar needs a bounded tag exactly when it has block markers",
        ));
    }
    Ok(Some(ReasoningGrammar {
        continues: reasoning.getattr("continues")?.extract()?,
        may_open: reasoning.getattr("may_open")?.extract()?,
        schema_slot: reasoning.getattr("schema_slot")?.extract()?,
        bounded,
        budget_slot: reasoning.getattr("budget_slot")?.extract()?,
        markers,
        implicit_closer: reasoning
            .getattr("implicit_closer")?
            .extract::<Vec<i32>>()?,
        boundary: if boundary.is_none() {
            None
        } else {
            Some(MessageBoundary {
                open_answer: boundary.getattr("open_answer")?.extract()?,
                closed: boundary.getattr("closed")?.extract()?,
            })
        },
    }))
}

/// The grammar settings' `json_framing` (`inkling2_json.JsonFraming`), if
/// set.
fn json_framing(grammar: &Bound<'_, PyAny>) -> PyResult<Option<JsonFraming>> {
    let framing = grammar.getattr("json_framing")?;
    if framing.is_none() {
        return Ok(None);
    }
    let reserved: Vec<i32> = framing.getattr("reserved_tokens")?.extract()?;
    JsonFraming::new(
        framing.getattr("answer_begin")?.extract()?,
        framing.getattr("answer_end")?.extract()?,
        framing.getattr("delimiters")?.extract()?,
        framing.getattr("text_token")?.extract()?,
        framing.getattr("end_token")?.extract()?,
        &reserved,
        framing.getattr("string_steps")?.extract()?,
    )
    .map(Some)
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Which metrics this rank exports, and where (`rust_host.HostConfig`'s
/// `metrics_*` fields).
struct Metrics {
    outputs: MetricsConfig,
    /// The scheduler loop's metrics, on the attention-TP group's first rank.
    engine: bool,
    /// The PD transfer metrics, on every rank of a disaggregated engine.
    transfer: bool,
    /// The L3 tier's metrics, on every rank with the tier.
    l3: bool,
    /// The Disk tier's metrics, on every rank with the tier.
    disk: bool,
    labels: EngineLabels,
    /// The L3 metrics' extra labels: the attention-TP rank and the role.
    tp_rank: i64,
    engine_role: String,
    /// Sorted positive `new_tokens` upper bounds for prefill execution time buckets.
    prefill_execution_time_new_tokens_buckets: Vec<u64>,
}

impl Metrics {
    fn from_python(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            outputs: MetricsConfig {
                prometheus_dir: config
                    .getattr("metrics_prometheus_dir")?
                    .extract::<Option<String>>()?
                    .map(Into::into),
                relay_endpoint: config.getattr("metrics_relay_endpoint")?.extract()?,
            },
            engine: config.getattr("engine_metrics")?.extract()?,
            transfer: config.getattr("transfer_metrics")?.extract()?,
            l3: config.getattr("l3_metrics")?.extract()?,
            disk: config.getattr("disk_metrics")?.extract()?,
            labels: EngineLabels {
                model_name: config.getattr("metrics_model_name")?.extract()?,
                app_key: config.getattr("metrics_app_key")?.extract()?,
                dp_rank: config.getattr("dp_rank")?.extract()?,
            },
            tp_rank: config.getattr("attn_tp_rank")?.extract()?,
            engine_role: config.getattr("engine_role")?.extract()?,
            prefill_execution_time_new_tokens_buckets: config
                .getattr("prefill_execution_time_new_tokens_buckets")?
                .extract()?,
        })
    }

    /// The storage metrics' labels.
    fn storage_labels(&self) -> L3Labels {
        L3Labels {
            model_name: self.labels.model_name.clone(),
            app_key: self.labels.app_key.clone(),
            dp_rank: self.labels.dp_rank,
            tp_rank: self.tp_rank,
            engine_role: self.engine_role.clone(),
        }
    }

    /// The L3 tier's metrics, on a rank that reports them.
    fn l3_metrics(&self, exporter: Option<&Arc<Exporter>>) -> Option<L3Metrics> {
        exporter
            .filter(|_| self.l3)
            .map(|exporter| L3Metrics::new(exporter, &self.storage_labels()))
    }

    /// The Disk tier's metrics, on a rank that reports them.
    fn disk_metrics(&self, exporter: Option<&Arc<Exporter>>) -> Option<DiskMetrics> {
        exporter
            .filter(|_| self.disk)
            .map(|exporter| DiskMetrics::new(exporter, &self.storage_labels()))
    }

    /// The exporter, when any metric of this rank is on.
    fn exporter(&self) -> Result<Option<Arc<Exporter>>, ts_metrics::MetricsError> {
        let any_output =
            self.outputs.prometheus_dir.is_some() || self.outputs.relay_endpoint.is_some();
        if !any_output || !(self.engine || self.transfer || self.l3 || self.disk) {
            return Ok(None);
        }
        Exporter::new(&self.outputs).map(Some)
    }
}

impl HostConfig {
    /// `requires_bootstrap`: the engine is disaggregated, so it serves only
    /// requests that name their peer; `role` is its PD role.
    fn from_python(
        config: &Bound<'_, PyAny>,
        requires_bootstrap: bool,
        role: Role,
        replica_memory_transitions: bool,
    ) -> PyResult<Self> {
        let l3 = {
            let l3 = config.getattr("l3")?;
            if l3.is_none() {
                None
            } else {
                Some(ts_l3::Settings::from_python(&l3)?)
            }
        };
        let disk_py = config.getattr("disk")?;
        let host_mmap_register = attr_is_mmap_register(config)? || attr_is_mmap_register(&disk_py)?;
        let disk = disk_settings(&disk_py)?;
        let reasoning = reasoning_grammar(&config.getattr("reasoning")?)?;
        let grammar_enabled = !config.getattr("grammar")?.is_none();
        Ok(Self {
            handshake_address: config.getattr("handshake_address")?.extract()?,
            engine_index: config.getattr("engine_index")?.extract()?,
            ready_response: config
                .getattr("ready_response")?
                .cast_into::<PyBytes>()?
                .as_bytes()
                .to_vec(),
            in_flight_depth: config.getattr("in_flight_depth")?.extract()?,
            limits: IngressLimits {
                vocab_size: config.getattr("vocab_size")?.extract()?,
                eos_token_ids: config.getattr("eos_token_ids")?.extract()?,
                top_k_exclusive_max: config.getattr("top_k_exclusive_max")?.extract()?,
                max_model_len: config.getattr("max_model_len")?.extract()?,
                max_req_input_len: config.getattr("max_req_input_len")?.extract()?,
                enable_output_logprobs: config
                    .getattr("logprob_servability")?
                    .getattr("enable_output_logprobs")?
                    .extract()?,
                requires_bootstrap,
                multimodal: config.getattr("multimodal")?.extract()?,
                grammar: grammar_enabled,
                reasoning: if grammar_enabled {
                    reasoning.clone()
                } else {
                    None
                },
                reasoning_usage: reasoning,
                logprobs: {
                    let servability = config.getattr("logprob_servability")?;
                    LogprobServability {
                        supports_prompt_logprobs: servability
                            .getattr("supports_prompt_logprobs")?
                            .extract()?,
                        logprob_order: servability.getattr("logprob_order")?.extract()?,
                        blockwise_logprob_order: servability
                            .getattr("blockwise_logprob_order")?
                            .extract()?,
                        full_vocab_top_k: servability.getattr("full_vocab_top_k")?.extract()?,
                        pipeline_parallel: servability.getattr("pipeline_parallel")?.extract()?,
                        disaggregated: servability.getattr("disaggregated")?.extract()?,
                        lm_head_tp_under_dp: config.getattr("lm_head_tp_under_dp")?.extract()?,
                        // The PD decode role's prefill node returns them.
                        computes_prompt_logprobs: role != Role::Decode,
                    }
                },
            },
            stream_interval: config.getattr("stream_interval")?.extract()?,
            spec_num_tokens: config.getattr("spec_num_tokens")?.extract()?,
            ngram_context_len: config.getattr("ngram_context_len")?.extract()?,
            request_token_history: config.getattr("request_token_history")?.extract()?,
            request_token_history_lookback: config
                .getattr("request_token_history_lookback")?
                .extract()?,
            physical_context_len: config.getattr("physical_context_len")?.extract()?,
            kv_total_pages: config.getattr("kv_total_pages")?.extract()?,
            kv_token_capacity: config.getattr("kv_token_capacity")?.extract()?,
            startup: if config.getattr("startup_requests")?.extract()? {
                Some(startup::Limits {
                    max_batch_size: config.getattr("max_batch_size")?.extract()?,
                    chunk_tokens: config.getattr("chunked_prefill_size")?.extract()?,
                    max_prompt_len: config.getattr("max_req_input_len")?.extract()?,
                    max_model_len: config.getattr("max_model_len")?.extract()?,
                    token_capacity: config.getattr("kv_token_capacity")?.extract()?,
                    page_tokens: config.getattr("prefix_granularity")?.extract()?,
                    decode_width: config
                        .getattr("spec_num_tokens")?
                        .extract::<Option<usize>>()?
                        .unwrap_or(1),
                })
            } else {
                None
            },
            rank: config.getattr("rank")?.extract()?,
            replica_ranks: config.getattr("replica_ranks")?.extract()?,
            pp_ranks: config.getattr("pp_ranks")?.extract()?,
            dp_ranks: config.getattr("dp_ranks")?.extract()?,
            collective_bind_host: config.getattr("collective_bind_host")?.extract()?,
            controls: ControlConfig {
                memory_saver: config.getattr("memory_saver")?.extract()?,
                replica_memory_transitions,
                memory_regions: config.getattr("memory_regions")?.extract()?,
                backup_device_kv: config.getattr("backup_device_kv")?.extract()?,
                // With L3, its namespace's weight version; peer sharing,
                // which excludes L3, sets its own in `serve`.
                shared_weight_version: l3.as_ref().map(|l3| l3.weight_version.clone()),
                allow_reload_forward: config.getattr("allow_reload_forward")?.extract()?,
            },
            l3,
            disk,
            host_mmap_register,
            eplb: Eplb::from_python(&config.getattr("eplb")?)?,
            epd_admission: config
                .getattr("epd_admission_max_waiting")?
                .extract::<Option<usize>>()?
                .map(|limit| -> PyResult<_> {
                    let secs: f64 = config.getattr("epd_admission_timeout_s")?.extract()?;
                    let timeout = std::time::Duration::try_from_secs_f64(secs)
                        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                    Ok((limit, timeout))
                })
                .transpose()?,
            epd_receive_enabled: config.getattr("epd_receive_enabled")?.extract()?,
            grammar: {
                let grammar = config.getattr("grammar")?;
                if grammar.is_none() {
                    None
                } else {
                    Some(GrammarConfig {
                        tokenizer_info: grammar.getattr("tokenizer_info")?.extract()?,
                        any_whitespace: grammar.getattr("any_whitespace")?.extract()?,
                        compile_timeout: Duration::from_secs_f64(
                            grammar.getattr("compile_timeout_s")?.extract()?,
                        ),
                        max_retries: grammar.getattr("max_retries")?.extract()?,
                        json_framing: json_framing(&grammar)?,
                    })
                }
            },
            eager_grammar: config.getattr("eager_grammar")?.extract()?,
            prefill_delay: match config
                .getattr("prefill_delay")?
                .extract::<Option<(u64, u64, bool)>>()?
            {
                None => None,
                Some((attempt_interval, any_interval, single_round)) => {
                    if attempt_interval < 1 || any_interval < attempt_interval {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "prefill delay needs 1 <= attempt_interval <= any_interval, got \
                             {attempt_interval} and {any_interval}"
                        )));
                    }
                    Some(PrefillDelay {
                        attempt_interval,
                        any_interval,
                        single_round,
                    })
                }
            },
            metrics: Metrics::from_python(config)?,
            batch_log: BatchLogConfig {
                enabled: config.getattr("batch_log")?.extract()?,
                decode_log_interval: config.getattr("decode_log_interval")?.extract()?,
                num_total_pages: config.getattr("kv_total_pages")?.extract()?,
                spec_num_steps: config.getattr("spec_num_steps")?.extract()?,
                dp_rank: config.getattr("dp_rank")?.extract()?,
                disaggregated: requires_bootstrap,
                cache_state_group_ids: config.getattr("cache_state_group_ids")?.extract()?,
                log_spec_accept_lengths: config.getattr("log_spec_accept_lengths")?.extract()?,
            },
            finish_log: FinishLog {
                enabled: config.getattr("finish_log")?.extract()?,
                request_stats: config.getattr("log_request_stats")?.extract()?,
            },
            trace: match config
                .getattr("otlp_traces_endpoint")?
                .extract::<Option<String>>()?
            {
                Some(endpoint) => Some(TraceConfig {
                    endpoint,
                    sample_ratio: config.getattr("trace_sample_ratio")?.extract()?,
                    provider: trace_provider(config)?,
                }),
                None => None,
            },
            kv_events: config.getattr("kv_events")?.extract()?,
            kv_events_publisher: {
                let publisher = config.getattr("kv_events_publisher")?;
                if publisher.is_none() {
                    None
                } else {
                    Some(KvEventsConfig {
                        endpoint: publisher.getattr("endpoint")?.extract()?,
                        replay_endpoint: publisher.getattr("replay_endpoint")?.extract()?,
                        buffer_steps: publisher.getattr("buffer_steps")?.extract()?,
                        max_queue_size: publisher.getattr("max_queue_size")?.extract()?,
                        topic: publisher.getattr("topic")?.extract()?,
                    })
                }
            },
        })
    }
}

/// Set `stop` on SIGTERM or SIGINT, so the loop finishes its round and the
/// host shuts down in order.
fn watch_signals(stop: Arc<AtomicBool>) -> std::io::Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()?;
    let (mut terminate, mut interrupt) = {
        let _entered = runtime.enter();
        use tokio::signal::unix::{signal, SignalKind};
        (
            signal(SignalKind::terminate())?,
            signal(SignalKind::interrupt())?,
        )
    };
    thread::Builder::new()
        .name("ts-signals".to_owned())
        .spawn(move || {
            runtime.block_on(async {
                tokio::select! {
                    _ = terminate.recv() => tracing::info!("SIGTERM: stopping"),
                    _ = interrupt.recv() => tracing::info!("SIGINT: stopping"),
                }
            });
            stop.store(true, Ordering::Relaxed);
        })?;
    Ok(())
}

/// Select the rank's memory protocol before Python initializes the device.
fn bootstrap_worker<'py>(
    runtime: &Bound<'py, pyo3::types::PyModule>,
    control_fd: i32,
    outbox: &Bound<'py, PyAny>,
    host_spans: &Bound<'py, PyAny>,
    peer_outbox: &Bound<'py, PyAny>,
    shared_l2_handle: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let prepared = runtime.call_method1("prepare_bootstrap", (control_fd,))?;
    let (replica_memory_transitions, start): (bool, Py<PyAny>) = prepared.extract()?;
    let protocol = if replica_memory_transitions {
        WEIGHT_UPDATE_WITH_MEMORY_TRANSITIONS_PROTOCOL
    } else {
        WEIGHT_UPDATE_PROTOCOL
    };
    let bootstrap = start.bind(runtime.py()).call1((
        outbox,
        protocol,
        host_spans,
        peer_outbox,
        shared_l2_handle,
    ))?;
    Ok((bootstrap, replica_memory_transitions))
}

fn serve(args: &Args, launcher: &LauncherFailure) -> Result<(), HostError> {
    let cache_writer = args
        .cache_events
        .as_ref()
        .map(|_| {
            logging::cache_event_writer().ok_or_else(|| {
                HostError::Interpreter(
                    "cache observations require the host nonblocking logger".to_owned(),
                )
            })
        })
        .transpose()?;
    let stop = Arc::new(AtomicBool::new(false));
    watch_signals(stop.clone())?;

    let (bootstrap, outbox, peer_outbox, shared_l2_handle, mode, replica_memory_transitions) =
        Python::attach(|py| {
            let built = (|| {
                let outbox = Bound::new(py, pd::Outbox::new())?;
                let peer_outbox = Bound::new(py, peer::Outbox::new())?;
                let shared_l2_handle = Bound::new(py, shared_l2::Handle::new())?;
                let host_spans = Bound::new(py, host_spans::HostSpans)?;
                let runtime = py.import("tokenspeed.runtime.engine.rust_host")?;
                let (bootstrap, replica_memory_transitions) = bootstrap_worker(
                    &runtime,
                    args.control_fd,
                    outbox.as_any(),
                    host_spans.as_any(),
                    peer_outbox.as_any(),
                    shared_l2_handle.as_any(),
                )?;
                let mode: String = bootstrap.getattr("mode")?.extract()?;
                Ok((
                    bootstrap.unbind(),
                    outbox.unbind(),
                    peer_outbox.unbind(),
                    shared_l2_handle.unbind(),
                    mode,
                    replica_memory_transitions,
                ))
            })();
            built.map_err(|error| python_error(py, error))
        })?;
    if mode == "encode" {
        let result = encode::serve(bootstrap, &stop);
        Python::attach(|py| {
            if let Err(error) = py
                .import("tokenspeed.runtime.metrics.service")
                .and_then(|module| module.getattr("metrics_service"))
                .and_then(|service| service.call_method1("close", (2.0,)))
            {
                tracing::warn!(%error, "closing encode metric sinks failed");
            }
        });
        return result;
    }

    let (bootstrap, mut scheduler, config, data_plane, role, peers, peer_sharing, exporter) =
        Python::attach(|py| {
            let built = (|| {
                let bootstrap = bootstrap.into_bound(py);
                let outbox = outbox.bind(py);
                let scheduler = Scheduler::from_python(&bootstrap.getattr("scheduler")?)?;
                let peer_sharing =
                    peer::Settings::from_python(&bootstrap.getattr("peer_sharing")?)?;
                let python_config = bootstrap.getattr("config")?;
                let metrics = Metrics::from_python(&python_config)?;
                let exporter = metrics.exporter().map_err(|error| {
                    pyo3::exceptions::PyRuntimeError::new_err(error.to_string())
                })?;
                let transfer_metrics =
                    exporter
                        .as_ref()
                        .filter(|_| metrics.transfer)
                        .map(|exporter| {
                            Arc::new(KvTransferMetrics::new(
                                exporter,
                                &metrics.labels.model_name,
                                &metrics.labels.app_key,
                            ))
                        });
                let peers = pd::start(
                    py,
                    bootstrap.getattr("transfer_peer")?,
                    bootstrap.getattr("epd_receive")?,
                    outbox.get(),
                    transfer_metrics,
                )?;
                let role = peers.role;
                let mut config = HostConfig::from_python(
                    &python_config,
                    peers.transfer.is_some(),
                    role,
                    replica_memory_transitions,
                )?;
                validate_cann_host_registration(
                    config.host_mmap_register,
                    l3_registers_cann_host(config.l3.as_ref()),
                    peer_sharing
                        .as_ref()
                        .is_some_and(peer::Settings::owns_cann_host_registration),
                )?;
                if let Some(peer) = &peer_sharing {
                    config.controls.shared_weight_version = Some(peer.weight_version().to_owned());
                }
                let data_plane = bootstrap.getattr("data_plane")?.unbind();
                Ok((
                    bootstrap.unbind(),
                    scheduler,
                    config,
                    data_plane,
                    role,
                    peers,
                    peer_sharing,
                    exporter,
                ))
            })();
            built.map_err(|error| python_error(py, error))
        })?;

    // Install before startup requests or client admissions. Scheduler RAII
    // retains this context through the last slot release, including teardown.
    let cache_events = args
        .cache_events
        .clone()
        .zip(cache_writer)
        .map(|(settings, writer)| {
            cache_events::CacheEvents::install(
                settings,
                &config.metrics.engine_role,
                config.metrics.labels.dp_rank,
                config.rank,
                writer,
                &mut scheduler,
            )
            .map_err(HostError::Interpreter)
        })
        .transpose()?;

    // The ranks find each other through the data plane's rendezvous, then
    // connect: every rank is past startup once the mesh is up.
    let listener = Listener::bind(&config.collective_bind_host)?;
    let port = listener.port()?;
    let addresses: Vec<String> = Python::attach(|py| {
        bootstrap
            .call_method1(py, "collective_addresses", (port,))
            .and_then(|addresses| addresses.extract(py))
            .map_err(|error| python_error(py, error))
    })?;
    let mesh = Mesh::connect(config.rank, listener, &addresses, HANDSHAKE_TIMEOUT)?;
    let mut ranks = Ranks {
        mesh,
        replica: Group::new(REPLICA_GROUP, config.replica_ranks.clone(), config.rank)?,
        pp: config
            .pp_ranks
            .clone()
            .map(|ranks| Group::new(PP_GROUP, ranks, config.rank))
            .transpose()?,
        dp: config
            .dp_ranks
            .clone()
            .map(|ranks| Group::new(DP_GROUP, ranks, config.rank))
            .transpose()?,
        ep: config
            .eplb
            .as_ref()
            .and_then(|eplb| eplb.ep_ranks.clone())
            .map(|ranks| Group::new(EP_GROUP, ranks, config.rank))
            .transpose()?,
    };

    // The replica's first member speaks for it.
    let speaks = ranks.replica.index() == 0;
    let call = |method: &str| {
        Python::attach(|py| {
            bootstrap
                .call_method0(py, method)
                .map(drop)
                .map_err(|error| python_error(py, error))
        })
    };

    if config.grammar.is_some() {
        // The data plane drives the matchers through these.
        Python::attach(|py| {
            let entries: Vec<(&str, usize)> = ts_grammar::table::entries();
            data_plane
                .call_method1(py, "set_grammar_entries", (entries,))
                .map(drop)
                .map_err(|error| python_error(py, error))
        })?;
    }
    let replay_retirement = Python::attach(|py| {
        data_plane
            .call_method0(py, "replay_retirement_enabled")?
            .extract::<bool>(py)
    })
    .map_err(|error| Python::attach(|py| python_error(py, error)))?;
    // With a shared L2 pool as the Host tier, the client the rank started
    // when it joined the pool at device build is the loop's; the data plane
    // keeps the handle, for the acknowledgments of the rank's loads.
    let shared_l2_client = shared_l2_handle.get().take_client();
    let data_plane = PythonDataPlane::start(
        data_plane,
        peers.streams,
        cache_events,
        replay_retirement,
        shared_l2_handle,
    )
    .map_err(HostError::DataPlane)?;
    let metrics = exporter
        .as_ref()
        .filter(|_| config.metrics.engine)
        .map(|exporter| {
            EngineMetrics::new(exporter, &config.metrics.labels)
                .with_prefill_execution_time_new_tokens_buckets(
                    config
                        .metrics
                        .prefill_execution_time_new_tokens_buckets
                        .clone(),
                )
        });
    let trace = config
        .trace
        .as_ref()
        .filter(|trace| {
            if trace.sample_ratio <= 0.0 {
                tracing::warn!(
                    endpoint = %trace.endpoint,
                    "--otlp-traces-endpoint without --trace-sample-ratio traces nothing"
                );
            }
            trace.sample_ratio > 0.0
        })
        .and_then(|trace| {
            // The reporting rank alone traces: the finish line's rank, so a
            // replicated engine exports one span per request, not one per rank.
            (config.finish_log.enabled).then(|| {
                ts_control::trace::TracePublisher::new(
                    trace.endpoint.clone(),
                    trace.sample_ratio,
                    config.metrics.labels.model_name.clone(),
                    trace.provider.clone(),
                )
            })
        });
    let outputs = OutputProcessor::new(
        config.spec_num_tokens,
        config.stream_interval,
        Some(config.physical_context_len),
        role,
        scheduler.defers_decode_state(),
        config.finish_log,
        metrics.is_some(),
        trace,
    )
    .with_timing_ranks(config.metrics.labels.dp_rank, config.metrics.tp_rank);
    let loop_config = LoopConfig {
        in_flight_depth: config.in_flight_depth,
        limits: config.limits,
        kv_total_pages: config.kv_total_pages,
        kv_token_capacity: config.kv_token_capacity,
        ngram_context_len: config.ngram_context_len,
        request_token_history: config.request_token_history,
        request_token_history_lookback: config.request_token_history_lookback,
        controls: config.controls.clone(),
        batch_log: config.batch_log.clone(),
        kv_events: config.kv_events,
        epd_receive_enabled: config.epd_receive_enabled,
        epd_admission: config.epd_admission,
        eager_grammar: config.eager_grammar,
        prefill_delay: config.prefill_delay,
    };
    tracing::info!(
        rank = config.rank,
        engine_index = config.engine_index,
        replica_ranks = ?config.replica_ranks,
        pp_ranks = ?config.pp_ranks,
        dp_ranks = ?config.dp_ranks,
        in_flight_depth = config.in_flight_depth,
        "serving"
    );
    let retain_host_backing = || {
        Python::attach(|py| std::mem::forget(bootstrap.clone_ref(py)));
    };
    let mark_cann_host_registered = |region_lengths: Option<Vec<usize>>| {
        Python::attach(|py| {
            bootstrap
                .call_method1(py, "mark_cann_host_registered", (region_lengths,))
                .map(drop)
                .map_err(|error| python_error(py, error))
        })
    };
    // The L3 tier's executor connects its store before serving starts.
    let l3_registers_cann_host = l3_registers_cann_host(config.l3.as_ref());
    let l3_host_region_lengths = l3_cann_host_region_lengths(config.l3.as_ref());
    if l3_registers_cann_host {
        call("handoff_cann_host_registration")?;
    }
    let l3 = config.l3.as_ref().map(ts_l3::Settings::start).transpose()?;
    let l3 = if l3_registers_cann_host {
        finish_cann_host_registration(
            l3,
            || mark_cann_host_registered(l3_host_region_lengths),
            || call("synchronize_host_cache"),
            retain_host_backing,
        )?
    } else {
        l3
    };
    // The Disk tier's file is allocated before serving starts.
    let disk_metrics = config.metrics.disk_metrics(exporter.as_ref());
    let disk = config
        .disk
        .as_ref()
        .map(|settings| {
            ts_control::disk::DiskTier::start(
                settings,
                disk_metrics.as_ref().map(DiskMetrics::jobs),
            )
        })
        .transpose()?;
    if let Some(disk) = &disk {
        // Keep the Python Host cache allocation alive until the Disk executor
        // confirms every worker exited and every kernel I/O retired.
        let host_lease = Python::attach(|py| bootstrap.clone_ref(py));
        disk.retain_until_retired(host_lease);
    }
    let grammars = config
        .grammar
        .clone()
        .map(Grammars::new)
        .transpose()
        .map_err(HostError::Interpreter)?;
    let eplb = config
        .eplb
        .as_ref()
        .map(|eplb| Controller::new(eplb.config.clone()))
        .transpose()
        .map_err(HostError::Interpreter)?;
    let kv_events = config
        .kv_events_publisher
        .as_ref()
        .map(|publisher| KvEventPublisher::start(publisher, config.metrics.labels.dp_rank))
        .transpose()?;
    // Its endpoint serves the scheduler between the loop's rounds.
    let scheduler = Arc::new(parking_lot::Mutex::new(scheduler));
    let peer_registers_cann_host = peer_sharing
        .as_ref()
        .is_some_and(peer::Settings::owns_cann_host_registration);
    let peer_host_region_lengths = peer_sharing
        .as_ref()
        .and_then(peer::Settings::cann_host_region_lengths);
    if peer_registers_cann_host {
        call("handoff_cann_host_registration")?;
    }
    let peer = peer_sharing
        .map(|settings| {
            let cache_owner = Arc::new(Python::attach(|py| bootstrap.clone_ref(py)));
            peer::start(
                settings,
                &mut ranks.mesh,
                &ranks.replica,
                scheduler.clone(),
                peer_outbox.get(),
                disk.as_ref(),
                config.controls.replica_memory_transitions,
                cache_owner,
            )
        })
        .transpose()
        .map_err(HostError::Peer)?;
    let (mut peer, disk) = if peer_registers_cann_host {
        finish_cann_host_registration(
            (peer, disk),
            || mark_cann_host_registered(peer_host_region_lengths),
            || call("synchronize_host_cache"),
            retain_host_backing,
        )?
    } else {
        (peer, disk)
    };
    if let Some(peer) = &mut peer {
        let logical = metrics.as_ref().map(|m| Arc::clone(&m.peer));
        let physical = exporter
            .as_ref()
            .filter(|_| config.metrics.transfer)
            .map(|exporter| {
                logical.clone().unwrap_or_else(|| {
                    Arc::new(ts_metrics::PeerMetrics::new(
                        exporter,
                        &config.metrics.labels,
                    ))
                })
            });
        peer.set_metrics(logical, physical);
    }
    let mut event_loop = EventLoop::new(
        scheduler,
        data_plane,
        None::<EngineTransport>,
        outputs,
        loop_config,
        ranks,
        Subsystems {
            transfer: peers.transfer,
            embeddings: peers.embeddings,
            metrics,
            kv_events,
            eplb,
            grammars,
            l3_metrics: config.metrics.l3_metrics(exporter.as_ref()),
            l3,
            shared_l2: shared_l2_client,
            disk_metrics,
            disk,
            peer,
        },
    );
    // The engine registers only once its own requests ran: no client
    // request can reach it before then.
    let registered = (|| -> Result<bool, HostError> {
        if let Some(limits) = config.startup {
            let phases = limits.phases();
            let started = std::time::Instant::now();
            let requests = startup::requests(&phases, limits.output_tokens());
            if event_loop.warm_up(requests, &stop)? {
                return Ok(false);
            }
            tracing::info!(
                ?phases,
                elapsed_ms = started.elapsed().as_millis(),
                "served the startup requests"
            );
        }
        if speaks {
            let mut ready: EngineCoreReadyResponse = ts_wire::decode_bytes(&config.ready_response)?;
            ready.declare_scheduler();
            *event_loop.frontend_mut() = Some(EngineTransport::connect(
                &config.handshake_address,
                config.engine_index,
                ready,
                HANDSHAKE_TIMEOUT,
            )?);
        }
        call("report_ready")?;
        call("enter_serving")?;
        Ok(true)
    })();
    let needs_host_cache_sync =
        config.host_mmap_register || l3_registers_cann_host || peer_registers_cann_host;
    let close = |event_loop: EventLoop<PythonDataPlane, Option<EngineTransport>>| {
        // Stop the forward thread, drain queued PD landing-fence handoffs, and
        // finish Host cache DMA before peer/L3/Disk engines release fixed
        // Host registrations.
        shutdown_event_loop(
            event_loop,
            |event_loop| {
                event_loop.data_plane_mut().join_forward_thread();
                outbox.get().flush_within(PD_SHUTDOWN_FLUSH_TIMEOUT)
            },
            needs_host_cache_sync,
            || call("synchronize_host_cache"),
            retain_host_backing,
            || call("close"),
        )
    };
    let served = match registered {
        Ok(true) => event_loop.run(&stop),
        // Stopped while serving the startup requests.
        Ok(false) => Ok(()),
        Err(error) => {
            // Startup is not generation serving: its failure reaches the
            // final error handler after cleanup.
            if let Err(close_error) = close(event_loop) {
                tracing::error!(%close_error, "rank cleanup also failed");
            }
            return Err(error);
        }
    };
    finish_serving(served, launcher, || close(event_loop))
}

fn finish_serving(
    served: Result<(), LoopError>,
    launcher: &LauncherFailure,
    close: impl FnOnce() -> Result<(), HostError>,
) -> Result<(), HostError> {
    let served = served.map_err(HostError::from);
    if let Err(error) = &served {
        // Joining the forward thread and closing Python can wait on device
        // work. Let the launcher start failure handling before either.
        launcher.report(error);
    }
    let closed = close();
    if served.is_err() {
        if let Err(error) = &closed {
            tracing::error!(%error, "rank cleanup also failed");
        }
    }
    served.and(closed)
}

/// Run one rank on the calling (main) thread and exit without Python finalization.
#[pyfunction]
fn run_host(py: Python<'_>, control_fd: i32, enable_async_logging: bool) -> PyResult<()> {
    // Reject explicit incompatible settings before any Python model bootstrap.
    let cache_events = cache_events::Settings::from_env(enable_async_logging)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    // Triton-Ascend exit handlers may release Python objects even without memory saving.
    let restore_gil_for_exit = std::env::var("TS_HOST_DEVICE").as_deref() == Ok("npu");
    let code = py.detach(|| {
        let args = Args {
            control_fd,
            enable_async_logging,
            cache_events,
        };
        let log_guard = logging::init(args.enable_async_logging);
        let launcher = LAUNCHER_FAILURE.get_or_init(LauncherFailure::for_parent);
        let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Outside serve: reacquiring the GIL here drains its deferred
            // bootstrap/scheduler decrefs, so their last ownership callbacks
            // can finish the cache trace before the native log guard flushes.
            let _python_logs = logging::PythonLogGuard;
            serve(&args, launcher)
        }));
        let code = match served {
            Ok(Ok(())) => 0,
            Ok(Err(error)) => {
                launcher.report(error);
                1
            }
            Err(_) => {
                launcher.report("host panicked");
                1
            }
        };
        // process::exit skips Rust drops and Python finalization. Drain native
        // logging explicitly; stuck Python threads must not keep a rank alive.
        drop(log_guard);
        if !restore_gil_for_exit {
            std::process::exit(code);
        }
        code
    });
    // Returning through detach restores the calling Python thread's saved
    // state and GIL before native Ascend exit handlers can release objects.
    std::process::exit(code)
}

/// Cache observation protocol implemented by the linked native scheduler.
/// This probe does not bootstrap a model or initialize a device.
#[pyfunction]
fn cache_event_protocol() -> String {
    cache_events::protocol()
}

/// The rank's native control loop and its single scheduler implementation.
#[pymodule]
fn _host(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add("scheduler", ts_scheduler::python_module(module.py())?)?;
    module.add_function(wrap_pyfunction!(run_host, module)?)?;
    module.add_function(wrap_pyfunction!(
        shared_l2_owner::run_shared_l2_owner,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(cache_event_protocol, module)?)?;
    Ok(())
}

#[cfg(test)]
#[path = "tests/main.rs"]
mod tests;
