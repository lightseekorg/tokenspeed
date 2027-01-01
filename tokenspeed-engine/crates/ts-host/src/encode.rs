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

//! An EPD encode rank: the host's encode mode (`epd/encode_host.py` is its
//! Python half).
//!
//! The rank's interpreter loads the vision tower and allocates the send
//! ring. The host then starts the embedding sender over the ring (the
//! attention-TP group's first rank also hosts the node's bootstrap server
//! and dials the frontend, which sends it the encode requests), connects the
//! group's mesh, and runs `ts-control`'s encode loop, whose data-plane calls
//! go to the forward thread; the completion query runs on this, the control
//! thread.

use std::{
    num::NonZeroU64,
    sync::{atomic::AtomicBool, mpsc, Arc, Mutex, MutexGuard},
    thread,
    time::Duration,
};

use bytes::Bytes;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyList, PyTuple},
};
use ts_collective::{Group, Listener, Mesh};
use ts_control::{
    encode::{
        CachePlan, EmbeddingStorage, EncodeConfig, EncodeDataPlane, EncodeLoop, EncodedRows,
        InputLease, InputLimits, Intake, Ring, StorageConfig, StorageTransfer,
    },
    event_loop::DataPlaneError,
    transport::EncodeIntake,
};
use ts_metrics::{
    EncoderMetrics, EncoderTransferMetrics, EngineLabels, Exporter, L3Labels, L3Metrics,
    MetricsConfig,
};
use ts_pd::{
    bootstrap::{BootstrapServer, Registry},
    epd::sender::{Sender, SenderConfig},
    PeerConfig,
};
use ts_wire::EngineCoreReadyResponse;

use crate::{data_plane::describe, python_error, HostError, HANDSHAKE_TIMEOUT};

/// The attention-TP group's collective id.
const TP_GROUP: u32 = 0;

/// Where the first rank dials its frontend, as which engine, and the ready
/// response it registers with.
struct FrontendDial {
    handshake_address: String,
    engine_index: u16,
    ready_response: Vec<u8>,
}

/// What `encode_host.EncodeSettings` carries.
struct Settings {
    rank: usize,
    tp_rank: usize,
    tp_ranks: Vec<usize>,
    collective_bind_host: String,
    cpu_collective_timeout: Option<Duration>,
    frontend: Option<FrontendDial>,
    bootstrap_port: Option<u16>,
    http_rvq: bool,
    sender: SenderConfig,
    config: EncodeConfig,
    cache: Option<(u64, usize, NonZeroU64)>,
    storage: Option<StorageSettings>,
    metrics_enabled: bool,
    outputs: MetricsConfig,
    labels: EngineLabels,
}

struct StorageSettings {
    store: ts_l3::Settings,
    policy: StorageConfig,
    arena: Py<PyAny>,
}

impl StorageSettings {
    fn from_python(value: Bound<'_, PyAny>) -> PyResult<Self> {
        let store = value.getattr("store")?;
        let scheduler = store.getattr("runtime")?.getattr("scheduler")?;
        let pressure = |name| -> PyResult<_> {
            let mark = scheduler.getattr(name)?;
            Ok(ts_l3::StoragePressure {
                queued_operations: mark.getattr("queued_operations")?.extract()?,
                queued_bytes: mark.getattr("queued_bytes")?.extract()?,
                oldest_operation_us: mark.getattr("oldest_operation_us")?.extract()?,
            })
        };
        let dtype = value.getattr("dtype")?;
        Ok(Self {
            store: ts_l3::Settings::from_python(&store)?,
            arena: value.getattr("arena")?.unbind(),
            policy: StorageConfig {
                widths: value.getattr("widths")?.extract()?,
                dtype: dtype.str()?.extract()?,
                element_bytes: dtype.getattr("itemsize")?.extract()?,
                timeouts_us: (
                    scheduler.getattr("wait_timeout_us")?.extract()?,
                    scheduler.getattr("ready_timeout_us")?.extract()?,
                ),
                max_host_blocks: scheduler.getattr("max_host_blocks")?.extract()?,
                pressure_high: pressure("pressure_high")?,
                pressure_low: pressure("pressure_low")?,
            },
        })
    }
}

impl Settings {
    fn from_python(settings: &Bound<'_, PyAny>) -> PyResult<Self> {
        let get = |name: &str| settings.getattr(name);
        let slots: usize = get("ring_slots")?.extract()?;
        let slot_bytes: u64 = get("ring_slot_bytes")?.extract()?;
        let base: u64 = get("ring_base")?.extract()?;
        let deepstack_base: u64 = get("ring_deepstack_base")?.extract()?;
        let ring_bytes = slots * slot_bytes as usize;
        let mut regions = vec![(base as usize, ring_bytes)];
        if deepstack_base != 0 {
            regions.push((deepstack_base as usize, ring_bytes));
        }
        let rank: usize = get("rank")?.extract()?;
        let tp_ranks: Vec<usize> = get("tp_ranks")?.extract()?;
        Ok(Self {
            metrics_enabled: get("metrics_enabled")?.extract()?,
            outputs: MetricsConfig {
                prometheus_dir: get("metrics_prometheus_dir")?
                    .extract::<Option<String>>()?
                    .map(Into::into),
                relay_endpoint: get("metrics_relay_endpoint")?.extract()?,
            },
            labels: EngineLabels {
                model_name: get("metrics_model_name")?.extract()?,
                app_key: get("metrics_app_key")?.extract()?,
                dp_rank: 0,
            },
            rank,
            tp_rank: get("attn_tp_rank")?.extract()?,
            collective_bind_host: get("collective_bind_host")?.extract()?,
            cpu_collective_timeout: super::collective_timeout(&get(
                "cpu_collective_timeout_seconds",
            )?)?,
            frontend: match get("handshake_address")?.extract::<Option<String>>()? {
                Some(handshake_address) => Some(FrontendDial {
                    handshake_address,
                    engine_index: get("engine_index")?.extract()?,
                    ready_response: get("ready_response")?.extract()?,
                }),
                None => None,
            },
            bootstrap_port: get("bootstrap_port")?.extract()?,
            http_rvq: settings
                .getattr_opt("http_rvq")?
                .map(|mode| mode.extract::<bool>())
                .transpose()?
                .unwrap_or(false),
            sender: SenderConfig {
                peer: PeerConfig {
                    library: get("library")?.extract::<String>()?.into(),
                    local_ip: get("local_ip")?.extract()?,
                    protocol: get("protocol")?.extract()?,
                    ib_device: get("ib_device")?.extract()?,
                    regions,
                    engine_rank: rank as i64,
                    metrics: None,
                },
                bootstrap_url: get("bootstrap_url")?.extract()?,
                tp_size: tp_ranks.len() as i64,
                bootstrap_timeout: Duration::from_secs_f64(get("bootstrap_timeout_s")?.extract()?),
                transfer_workers: get("transfer_workers")?.extract()?,
            },
            storage: settings
                .getattr_opt("storage")?
                .filter(|s| !s.is_none())
                .map(StorageSettings::from_python)
                .transpose()?,
            cache: settings
                .getattr_opt("cache_device_bytes")?
                .map(|capacity| -> PyResult<_> {
                    Ok((
                        capacity.extract()?,
                        get("cache_host_pages")?.extract()?,
                        get("cache_page_bytes")?.extract()?,
                    ))
                })
                .transpose()?,
            config: EncodeConfig {
                max_batch_tokens: get("max_batch_tokens")?.extract()?,
                max_batch_items: get("max_batch_items")?.extract()?,
                ring: Ring {
                    slots,
                    slot_bytes,
                    base,
                    deepstack_slot_bytes: if deepstack_base != 0 { slot_bytes } else { 0 },
                    deepstack_base,
                },
            },
            tp_ranks,
        })
    }
}

#[cfg(test)]
#[test]
fn legacy_admission_returns_the_python_exception() {
    Python::initialize();
    let plane = Python::attach(|py| {
        let source = c"
def enter_forward_thread():
    pass

def admit(requests):
    raise ValueError('invalid pixel segment')
";
        PyModule::from_code(py, source, c"legacy_plane.py", c"legacy_plane")
            .unwrap()
            .into_any()
            .unbind()
    });
    let mut device = PythonEncodePlane::start(plane, true).unwrap();
    let error = device.admit(&[(1, vec![])]).unwrap_err();
    assert!(
        error.0.contains("ValueError: invalid pixel segment"),
        "{error}"
    );
}

#[cfg(test)]
#[test]
fn legacy_encoder_settings_select_mooncake() {
    use pyo3::types::PyModule;

    Python::initialize();
    Python::attach(|py| {
        let source = c"
ring_slots = 2
ring_slot_bytes = 4096
ring_base = 4096
ring_deepstack_base = 0
rank = 0
tp_ranks = [0]
attn_tp_rank = 0
collective_bind_host = '127.0.0.1'
cpu_collective_timeout_seconds = None
handshake_address = None
bootstrap_port = None
library = 'libtokenspeed_transfer_engine.so'
local_ip = '127.0.0.1'
protocol = 'ascend_direct'
ib_device = ''
bootstrap_url = 'http://127.0.0.1:18000/route'
bootstrap_timeout_s = 30.0
transfer_workers = 1
max_batch_tokens = 1024
max_batch_items = 8
metrics_enabled = False
metrics_prometheus_dir = None
metrics_relay_endpoint = None
metrics_model_name = 'model'
metrics_app_key = 'app'
";
        let module =
            PyModule::from_code(py, source, c"legacy_encoder.py", c"legacy_encoder").unwrap();
        let legacy = Settings::from_python(module.as_any()).unwrap();
        assert_eq!(legacy.cpu_collective_timeout, None);
        assert!(!legacy.http_rvq);
        assert_eq!(legacy.sender.peer.protocol, "ascend_direct");

        module.setattr("http_rvq", true).unwrap();
        assert!(Settings::from_python(module.as_any()).unwrap().http_rvq);
        module.setattr("http_rvq", "invalid").unwrap();
        assert!(Settings::from_python(module.as_any()).is_err());
    });
}

fn input_limits() -> Result<InputLimits, HostError> {
    let read = |name, default| match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        value => value
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| HostError::DataPlane(format!("{name} must be a positive integer"))),
    };
    let defaults = InputLimits::default();
    let items = read(
        "TOKENSPEED_EPD_ENCODE_MAX_PENDING_ITEMS",
        defaults.items as u64,
    )?;
    let mb = read("TOKENSPEED_EPD_ENCODE_MAX_PENDING_MB", defaults.bytes >> 20)?;
    Ok(InputLimits {
        items: usize::try_from(items).map_err(|_| {
            HostError::DataPlane("TOKENSPEED_EPD_ENCODE_MAX_PENDING_ITEMS is too large".into())
        })?,
        bytes: mb.checked_mul(1 << 20).ok_or_else(|| {
            HostError::DataPlane("TOKENSPEED_EPD_ENCODE_MAX_PENDING_MB is too large".into())
        })?,
    })
}

/// Serve an encode rank built by `bootstrap` (an `EncodeBootstrap`) until
/// `stop` is set on the group's first rank.
pub fn serve(bootstrap: Py<PyAny>, stop: &AtomicBool) -> Result<(), HostError> {
    let limits = input_limits()?;
    let (settings, data_plane) = Python::attach(|py| {
        let built = (|| {
            let bootstrap = bootstrap.bind(py);
            let settings = Settings::from_python(&bootstrap.getattr("config")?)?;
            Ok::<_, PyErr>((settings, bootstrap.getattr("data_plane")?.unbind()))
        })();
        built.map_err(|error| python_error(py, error))
    })?;

    // The first rank hosts the node's bootstrap server, which every rank's
    // sender registers with.
    let _server = settings
        .bootstrap_port
        .map(|port| BootstrapServer::start(port, Registry::Addresses))
        .transpose()?;
    let exporter = if settings.metrics_enabled {
        Some(Exporter::for_serving(&settings.outputs)?)
    } else {
        None
    };
    let logical_metrics = exporter
        .as_ref()
        .filter(|_| settings.rank == settings.tp_ranks[0])
        .map(|exporter| Arc::new(EncoderMetrics::new(exporter, &settings.labels)));
    let transfer_metrics = exporter.as_ref().map(|exporter| {
        Arc::new(EncoderTransferMetrics::new(
            exporter,
            &settings.labels.model_name,
            &settings.labels.app_key,
            settings.tp_rank,
        ))
    });
    let mut shutdown = crate::pd::Shutdown::default();
    let sender = if settings.http_rvq {
        Sender::start_http_rvq(settings.sender, transfer_metrics)?
    } else {
        Sender::start_with_metrics(settings.sender, transfer_metrics)?
    };

    shutdown.track(sender.shutdown_completion());

    let listener = Listener::bind(&settings.collective_bind_host)?;
    let port = listener.port()?;
    let addresses: Vec<String> = Python::attach(|py| {
        bootstrap
            .call_method1(py, "collective_addresses", (port,))
            .and_then(|addresses| addresses.extract(py))
            .map_err(|error| python_error(py, error))
    })?;
    let mut mesh = Mesh::connect(settings.rank, listener, &addresses, HANDSHAKE_TIMEOUT)?;
    mesh.set_operation_timeout(settings.cpu_collective_timeout)?;
    let group = Group::new(TP_GROUP, settings.tp_ranks.clone(), settings.rank)?;
    let limits = limits.common(&mut mesh, &group)?;
    let storage = if let Some(storage) = settings.storage {
        let (capacity, _, page_bytes) = settings
            .cache
            .ok_or_else(|| HostError::DataPlane("encoder L3 requires an embedding cache".into()))?;
        let executor = storage
            .store
            .start()
            .map_err(|error| HostError::DataPlane(format!("starting encoder L3: {error}")))?;
        let mut storage = EmbeddingStorage::new(
            executor,
            storage.policy,
            group.index() == 0,
            page_bytes,
            capacity,
            Box::new(storage.arena),
        );
        if let Some(exporter) = &exporter {
            storage = storage.with_metrics(L3Metrics::new(
                exporter,
                &L3Labels {
                    model_name: settings.labels.model_name.clone(),
                    app_key: settings.labels.app_key.clone(),
                    dp_rank: settings.labels.dp_rank,
                    tp_rank: settings.tp_rank as i64,
                    engine_role: "encode".into(),
                },
            ));
        }
        Some(storage)
    } else {
        None
    };
    let intake = match &settings.frontend {
        Some(dial) => {
            let mut ready: EngineCoreReadyResponse = ts_wire::decode_bytes(&dial.ready_response)?;
            ready.declare_encoder();
            let capacity = ts_wire::handshake::EncoderCapacity {
                items: limits.items as u64,
                bytes: limits.bytes,
            };
            let intake = EncodeIntake::connect_with_capacity(
                &dial.handshake_address,
                dial.engine_index,
                ready,
                HANDSHAKE_TIMEOUT,
                Some(capacity),
            )?;
            Some(Box::new(intake) as Box<dyn Intake + Send>)
        }
        None => None,
    };

    for method in ["report_ready", "enter_serving"] {
        Python::attach(|py| {
            bootstrap
                .call_method0(py, method)
                .map(drop)
                .map_err(|error| python_error(py, error))
        })?;
    }
    let data_plane = PythonEncodePlane::start(data_plane, settings.cache.is_none())
        .map_err(HostError::DataPlane)?;
    tracing::info!(
        rank = settings.rank,
        tp_ranks = ?settings.tp_ranks,
        slots = settings.config.ring.slots,
        max_pending_items = limits.items,
        max_pending_bytes = limits.bytes,
        "encoding"
    );
    let mut encode = EncodeLoop::new(settings.config, data_plane, sender, intake, mesh, group)
        .with_input_limits(limits)
        .with_metrics(logical_metrics);
    if let Some((device_bytes, host_pages, page_bytes)) = settings.cache {
        encode = encode.with_embedding_cache(device_bytes, host_pages, page_bytes);
    }
    if let Some(storage) = storage {
        encode = encode.with_storage(storage);
    }
    let served = encode.run(stop);
    encode.shutdown();
    shutdown.wait();
    Ok(served?)
}

/// An operation for the forward thread.
enum Op {
    Admit {
        requests: Vec<(u64, Vec<Bytes>)>,
        legacy_reply: Option<mpsc::SyncSender<Result<Vec<bool>, String>>>,
    },
    Cache(CachePlan, Option<StorageTransfer>),
    Encode(Vec<(u64, usize)>),
    Release(Vec<u64>),
    RetireInputs(Vec<InputLease>),
}

/// The first failure of the data plane; nothing runs after it.
#[derive(Default)]
struct Failure(Mutex<Option<String>>);

impl Failure {
    fn get(&self) -> MutexGuard<'_, Option<String>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set(&self, failure: String) {
        self.get().get_or_insert(failure);
    }
}

/// The encode data plane: the forward thread and the control thread's
/// completion query, over a Python `EncodeDataPlane`.
struct PythonEncodePlane {
    legacy_admit: bool,
    plane: Py<PyAny>,
    ops: Option<mpsc::Sender<Op>>,
    failure: Arc<Failure>,
    thread: Option<thread::JoinHandle<()>>,
}

impl PythonEncodePlane {
    fn start(plane: Py<PyAny>, legacy_admit: bool) -> Result<Self, String> {
        let (ops, queue) = mpsc::channel::<Op>();
        let failure = Arc::new(Failure::default());
        let forward_plane = Python::attach(|py| plane.clone_ref(py));
        let thread = {
            let failure = failure.clone();
            thread::Builder::new()
                .name("ts-forward".to_owned())
                .spawn(move || {
                    Python::attach(|py| forward_loop(py, forward_plane.bind(py), queue, &failure));
                    failure.set("the forward thread exited".to_owned());
                })
                .map_err(|error| format!("starting the forward thread: {error}"))?
        };
        Ok(Self {
            legacy_admit,
            plane,
            ops: Some(ops),
            failure,
            thread: Some(thread),
        })
    }

    fn failed(&self) -> Result<(), DataPlaneError> {
        match self.failure.get().clone() {
            Some(failure) => Err(DataPlaneError(failure)),
            None => Ok(()),
        }
    }

    fn queue(&self, op: Op) -> Result<(), DataPlaneError> {
        self.failed()?;
        self.ops
            .as_ref()
            .expect("open until drop")
            .send(op)
            .map_err(|_| DataPlaneError("the forward thread exited".to_owned()))
    }
}

impl Drop for PythonEncodePlane {
    fn drop(&mut self) {
        self.ops.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
            Python::attach(|py| {
                if let Ok(Some(drain)) = self.plane.bind(py).getattr_opt("drain_cache") {
                    if let Err(error) = drain.call0() {
                        tracing::error!(%error, "draining the encoder copy stream");
                        std::mem::forget(self.plane.clone_ref(py));
                    }
                }
            });
        }
    }
}

fn forward_loop(
    py: Python<'_>,
    plane: &Bound<'_, PyAny>,
    mut queue: mpsc::Receiver<Op>,
    failure: &Failure,
) {
    if let Err(error) = plane.call_method0("enter_forward_thread") {
        failure.set(describe(py, &error));
        return;
    }
    loop {
        // Wait without the GIL: the control thread's query needs it.
        let (returned, op) = py.detach(move || {
            let op = queue.recv();
            (queue, op)
        });
        queue = returned;
        let Ok(op) = op else {
            return;
        };
        if failure.get().is_some() {
            break;
        }
        let ran: PyResult<()> = (|| match op {
            Op::Admit {
                requests,
                legacy_reply,
            } => {
                let requests = requests
                    .iter()
                    .map(|(admission, frames)| {
                        let frames =
                            PyList::new(py, frames.iter().map(|frame| PyBytes::new(py, frame)))?;
                        PyTuple::new(
                            py,
                            [admission.into_pyobject(py)?.into_any(), frames.into_any()],
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let result = plane.call_method1("admit", (requests,));
                if let Some(reply) = legacy_reply {
                    let _ = reply.send(match &result {
                        Ok(cached) => cached.extract().map_err(|error| describe(py, &error)),
                        Err(error) => Err(describe(py, error)),
                    });
                }
                result.map(drop)
            }
            Op::Cache(plan, transfer) => if let Some(transfer) = transfer {
                plane.call_method1(
                    "apply_cache",
                    (
                        plan.loads,
                        plan.hits,
                        plan.fill,
                        plan.evictions,
                        plan.discard,
                        (transfer.fence, transfer.mirror, transfer.restored),
                    ),
                )
            } else {
                plane.call_method1(
                    "apply_cache",
                    (
                        plan.loads,
                        plan.hits,
                        plan.fill,
                        plan.evictions,
                        plan.discard,
                    ),
                )
            }
            .map(drop),
            Op::Encode(batch) => plane.call_method1("encode", (batch,)).map(drop),
            Op::RetireInputs(inputs) => {
                drop(inputs);
                Ok(())
            }
            Op::Release(admissions) => plane.call_method1("release", (admissions,)).map(drop),
        })();
        if let Err(error) = ran {
            let error = describe(py, &error);
            tracing::error!("the encode data plane failed:\n{error}");
            failure.set(error);
        }
    }
}

/// One row of `EncodeDataPlane.encoded`.
type EncodedRow = (u64, Option<String>, i64, i64, String, u64, i64, u64);

impl EncodeDataPlane for PythonEncodePlane {
    fn admit(&mut self, requests: &[(u64, Vec<Bytes>)]) -> Result<Vec<bool>, DataPlaneError> {
        // During a runtime rollback the Python plane owns the cache and
        // consumes the pixels on hit. Only that interface needs a reply.
        if self.legacy_admit {
            let (reply, answer) = mpsc::sync_channel(1);
            self.queue(Op::Admit {
                requests: requests.to_vec(),
                legacy_reply: Some(reply),
            })?;
            return match answer.recv() {
                Ok(result) => result.map_err(DataPlaneError),
                Err(_) => {
                    self.failed()?;
                    Err(DataPlaneError("encode admission failed".into()))
                }
            };
        }
        self.queue(Op::Admit {
            requests: requests.to_vec(),
            legacy_reply: None,
        })?;
        // The native cache resolves hits after all ranks have voted.
        Ok(vec![false; requests.len()])
    }

    fn completed_copies(&mut self) -> Result<Vec<u64>, DataPlaneError> {
        self.failed()?;
        Python::attach(|py| {
            self.plane
                .call_method0(py, "completed_copies")
                .and_then(|done| done.extract(py))
                .map_err(|error| DataPlaneError(describe(py, &error)))
        })
    }

    fn apply_cache(&mut self, plan: CachePlan) -> Result<(), DataPlaneError> {
        self.queue(Op::Cache(plan, None))
    }

    fn apply_storage(
        &mut self,
        plan: CachePlan,
        transfer: StorageTransfer,
    ) -> Result<(), DataPlaneError> {
        self.queue(Op::Cache(plan, Some(transfer)))
    }

    fn encode(&mut self, batch: &[(u64, usize)]) -> Result<(), DataPlaneError> {
        self.queue(Op::Encode(batch.to_vec()))
    }

    fn release(&mut self, admissions: &[u64]) -> Result<(), DataPlaneError> {
        self.queue(Op::Release(admissions.to_vec()))
    }

    fn retire_inputs(&mut self, leases: Vec<InputLease>) -> Result<(), DataPlaneError> {
        // An event may complete before the forward call drops its tensors.
        self.queue(Op::RetireInputs(leases))
    }

    fn rvq_bytes(&mut self, slot: usize, nbytes: usize) -> Result<Bytes, DataPlaneError> {
        Python::attach(|py| {
            self.plane
                .call_method1(py, "rvq_bytes", (slot, nbytes))
                .and_then(|body| body.extract::<Vec<u8>>(py))
                .map(Bytes::from)
                .map_err(|error| DataPlaneError(describe(py, &error)))
        })
    }

    fn encoded(&mut self) -> Result<Vec<(u64, Result<EncodedRows, String>)>, DataPlaneError> {
        self.failed()?;
        let rows: Vec<EncodedRow> = Python::attach(|py| {
            self.plane
                .call_method0(py, "encoded")
                .and_then(|rows| rows.extract(py))
                .map_err(|error| describe(py, &error))
        })
        .map_err(|failure| {
            self.failure.set(failure.clone());
            DataPlaneError(failure)
        })?;
        Ok(rows
            .into_iter()
            .map(
                |(
                    admission,
                    failure,
                    rows,
                    hidden,
                    dtype,
                    nbytes,
                    deepstack_width,
                    deepstack_nbytes,
                )| {
                    let outcome = match failure {
                        Some(reason) => Err(reason),
                        None => Ok(EncodedRows {
                            rows,
                            hidden,
                            dtype,
                            nbytes,
                            deepstack_width,
                            deepstack_nbytes,
                        }),
                    };
                    (admission, outcome)
                },
            )
            .collect())
    }
}
