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

//! The PD transfer peer of a disaggregated rank (`ts_pd`), started from the
//! settings the data plane's peer object carries (`pd/host_peer.py`).
//!
//! Completed prefill sources publish directly from the control thread through
//! [`TransferPeer::send_remote_decode`]; their result fence covers target KV,
//! drafter KV, and bootstrap candidates. The forward thread arms layerwise
//! Prefill chunks and deferred page holds, and on a Decode rank stages each
//! receive before handing it over through [`Outbox`] once destination
//! preparation is complete. Nothing in the peer calls into Python.

use std::{
    path::PathBuf,
    sync::{mpsc, Arc, Weak},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use ts_control::{batch_rows, output::Role};
use ts_pd::{
    epd::receiver::{PoolRegion, ReceiverConfig},
    layout::contract::Contract,
    DecodeConfig, DecodeOutbox, DecodePeer, EmbeddingReceiver, Layerwise, PeerConfig,
    PendingRemotePrefill, PrefillConfig, PrefillLayout, PrefillOutbox, PrefillPeer,
    RemotePrefillHandoverError, TransferPeer,
};
use ts_scheduler::ExecutionPlan;

/// The forward thread's face of the peer.
#[derive(Clone)]
pub enum Streams {
    /// A Prefill rank's: layerwise chunks, deferred page holds, and
    /// registration lifecycle.
    Prefill(PrefillOutbox),
    /// A Decode rank's: remote prefills.
    Decode(DecodeOutbox),
}

impl Streams {
    /// Before the data plane runs `plan`: stage a Decode receive or arm a
    /// layerwise Prefill forward's chunks and deferred page holds.
    pub fn before_execute(
        &self,
        plan: &ExecutionPlan,
        launches_forward: bool,
    ) -> Result<(), String> {
        match self {
            Streams::Prefill(outbox) => {
                if launches_forward && outbox.streams_layerwise() {
                    if let Some(forward) = plan.forward_transfer() {
                        outbox.arm_layerwise(&batch_rows(forward))?;
                    }
                }
                if launches_forward && outbox.defers_allocation() {
                    outbox.mark_pages_held(&plan.completed_prompts());
                }
            }
            Streams::Decode(outbox) => {
                if let Some(remote_prefill) = plan.remote_prefill_transfer() {
                    outbox.stage_remote_prefill(batch_rows(remote_prefill))?;
                }
            }
        }
        Ok(())
    }

    /// A Decode receive must have left the data plane after preparation.
    pub fn after_execute(&self) -> Result<(), String> {
        let pending = match self {
            Streams::Prefill(_) => false,
            Streams::Decode(outbox) => outbox.remote_prefill_pending(),
        };
        if pending {
            return Err("the data plane never handed the plan's remote stream over".to_owned());
        }
        Ok(())
    }
}

trait RemotePrefillHandover: Send {
    fn hand_over(self: Box<Self>) -> Result<(), RemotePrefillHandoverError>;
    fn fail(self: Box<Self>, reason: &str);
}

impl RemotePrefillHandover for PendingRemotePrefill {
    fn hand_over(self: Box<Self>) -> Result<(), RemotePrefillHandoverError> {
        (*self).hand_over()
    }

    fn fail(self: Box<Self>, reason: &str) {
        (*self).fail(reason)
    }
}

enum HandoffJob {
    RemotePrefill {
        pending: Box<dyn RemotePrefillHandover>,
        fences: Vec<Py<PyAny>>,
        device: Option<(String, usize)>,
    },
    Flush(mpsc::Sender<()>),
}

fn parse_fence_device(
    device_type: Option<String>,
    device_index: Option<usize>,
) -> PyResult<Option<(String, usize)>> {
    match (device_type, device_index) {
        (Some(kind), Some(index)) => Ok(Some((kind, index))),
        (None, None) => Ok(None),
        _ => Err(PyValueError::new_err(
            "device_type and device_index must be supplied together",
        )),
    }
}

struct HandoffWorker {
    tx: mpsc::Sender<HandoffJob>,
}

impl HandoffWorker {
    fn start() -> Result<Self, String> {
        let (tx, rx) = mpsc::channel::<HandoffJob>();
        thread::Builder::new()
            .name("ts-pd-handoff".to_owned())
            .spawn(move || run_handoff_worker(rx))
            .map_err(|error| format!("failed to spawn PD handoff worker thread: {error}"))?;
        Ok(Self { tx })
    }
}

fn sync_and_drop_fences(
    fences: Vec<Py<PyAny>>,
    device: Option<(&str, usize)>,
    bound_device: &mut Option<(String, usize)>,
) -> Result<(), String> {
    Python::attach(|py| {
        let result = (|| -> PyResult<()> {
            if let Some((dev_type, dev_index)) = device {
                match bound_device {
                    Some((k, i)) if k == dev_type && *i == dev_index => {}
                    _ => {
                        let module = py
                            .import("torch")?
                            .call_method1("get_device_module", (dev_type,))?;
                        module.call_method1("set_device", (dev_index,))?;
                        *bound_device = Some((dev_type.to_owned(), dev_index));
                    }
                }
            }
            for fence in &fences {
                fence.call_method0(py, "synchronize")?;
            }
            Ok(())
        })();
        // Release Python fence handles while the GIL is held rather than queuing deferred decrefs.
        drop(fences);
        result.map_err(|error| format!("PD landing fence synchronization failed: {error}"))
    })
}

fn run_handoff_worker(rx: mpsc::Receiver<HandoffJob>) {
    let mut bound_device: Option<(String, usize)> = None;
    while let Ok(job) = rx.recv() {
        match job {
            HandoffJob::Flush(done) => {
                let _ = done.send(());
            }
            HandoffJob::RemotePrefill {
                pending,
                fences,
                device,
            } => {
                if !fences.is_empty() {
                    let target = device.as_ref().map(|(kind, idx)| (kind.as_str(), *idx));
                    if let Err(message) = sync_and_drop_fences(fences, target, &mut bound_device) {
                        tracing::error!(detail = %message, "event=ts_pd_handoff_fence_failed");
                        pending.fail(&message);
                        continue;
                    }
                }
                if let Err(error) = pending.hand_over() {
                    tracing::error!(detail = %error, "event=ts_pd_handoff_send_failed");
                }
            }
        }
    }
}

/// Where the data plane's peer hands the host its work (see
/// `pd/host_peer.py`).
#[pyclass(frozen, name = "PdOutbox")]
pub struct Outbox {
    // Python can keep this object until process exit. The forward thread
    // owns its live streams and drops them when its queue drains.
    streams: std::sync::OnceLock<Weak<Streams>>,
    handoff: Mutex<Option<HandoffWorker>>,
}

impl Outbox {
    /// An outbox whose peer starts later.
    pub fn new() -> Self {
        Self {
            streams: std::sync::OnceLock::new(),
            handoff: Mutex::new(None),
        }
    }

    fn streams(&self) -> PyResult<Arc<Streams>> {
        self.streams
            .get()
            .and_then(Weak::upgrade)
            .ok_or_else(|| PyRuntimeError::new_err("the host's PD peer is not running"))
    }

    fn handoff_sender(&self) -> Result<mpsc::Sender<HandoffJob>, String> {
        let mut guard = self.handoff.lock();
        if guard.is_none() {
            *guard = Some(HandoffWorker::start()?);
        }
        Ok(guard.as_ref().expect("worker initialized").tx.clone())
    }

    fn flush_handoff(&self) {
        let tx = {
            let guard = self.handoff.lock();
            guard.as_ref().map(|worker| worker.tx.clone())
        };
        let Some(tx) = tx else {
            return;
        };
        let (done_tx, done_rx) = mpsc::channel();
        if tx.send(HandoffJob::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }
}

#[pymethods]
impl Outbox {
    /// Hand off a Decode plan's remote prefill once its device prerequisites
    /// (`fences`) complete.
    ///
    /// When `fences` is non-empty on a Decode rank, the forward thread queues
    /// fence synchronization and manifest handover to an ordered worker thread
    /// (`ts-pd-handoff`) so it never stalls `ts-forward`. Prefill
    /// `remote_decode` transfers publish directly on the control thread and do
    /// not call this method.
    ///
    /// # Errors
    ///
    /// Returns a `ValueError` if only one of `device_type` / `device_index` is
    /// provided. Returns a `RuntimeError` if the outbox is not attached to a PD
    /// peer, if called on a Prefill rank, if taking the staged batch fails (for
    /// example no staged work or a mixed batch), if an immediate no-fence
    /// handover fails, if spawning the `ts-pd-handoff` worker thread fails, or
    /// if sending to a stopped worker queue fails.
    ///
    /// On the deferred Decode path (non-empty `fences`), `remote_stream_ready`
    /// returns once the job is queued; subsequent fence-wait or manifest
    /// handover errors occur asynchronously on `ts-pd-handoff`, failing every
    /// tracked room in the batch and logging the failure.
    #[pyo3(signature = (fences, device_type=None, device_index=None))]
    fn remote_stream_ready(
        &self,
        py: Python<'_>,
        fences: Vec<Py<PyAny>>,
        device_type: Option<String>,
        device_index: Option<usize>,
    ) -> PyResult<()> {
        let device = parse_fence_device(device_type, device_index)?;
        match self.streams()?.as_ref() {
            Streams::Prefill(_) => Err(PyRuntimeError::new_err(
                "prefill remote decodes are published on the control thread",
            )),
            Streams::Decode(outbox) => {
                let pending = outbox
                    .take_staged_remote_prefill()
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                if fences.is_empty() {
                    return py
                        .detach(|| pending.hand_over())
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()));
                }
                let tx = self.handoff_sender().map_err(PyRuntimeError::new_err)?;
                tx.send(HandoffJob::RemotePrefill {
                    pending: Box::new(pending),
                    fences,
                    device,
                })
                .map_err(|_| PyRuntimeError::new_err("PD handoff worker thread stopped"))
            }
        }
    }

    /// A sleep releases the cache: flush queued handoffs and deregister the
    /// cache from the transfer engine (refused while transfers are in flight).
    /// Blocks without the GIL.
    fn release_registration(&self, py: Python<'_>) -> PyResult<()> {
        let streams = self.streams()?;
        py.detach(|| {
            self.flush_handoff();
            match streams.as_ref() {
                Streams::Prefill(outbox) => outbox.release_registration(),
                Streams::Decode(outbox) => outbox.release_registration(),
            }
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// A wake re-mapped the cache: register it again (a Decode rank under a
    /// fresh session). Blocks without the GIL.
    fn restore_registration(&self, py: Python<'_>) -> PyResult<()> {
        let streams = self.streams()?;
        py.detach(|| match streams.as_ref() {
            Streams::Prefill(outbox) => outbox.restore_registration(),
            Streams::Decode(outbox) => outbox.restore_registration(),
        })
        .map_err(PyRuntimeError::new_err)
    }
}

fn seconds(value: f64) -> Duration {
    Duration::from_secs_f64(value.max(0.0))
}

fn contract(settings: &Bound<'_, PyAny>, name: &str) -> PyResult<Contract> {
    let wire = settings.getattr(name)?.cast_into::<PyBytes>()?;
    Contract::from_wire(wire.as_bytes()).map_err(|error| PyRuntimeError::new_err(error.0))
}

/// Wait outside the GIL for this rank's background users and the synchronous
/// native engine destructors they own. Also runs if host setup returns early.
#[derive(Default)]
pub struct Shutdown(Option<mpsc::Receiver<()>>);

impl Shutdown {
    pub fn track(&mut self, completion: Option<mpsc::Receiver<()>>) {
        self.0 = completion;
    }

    pub fn wait(&mut self) {
        if let Some(completion) = self.0.take() {
            let _ = completion.recv();
        }
    }
}

impl Drop for Shutdown {
    fn drop(&mut self) {
        self.wait();
    }
}

/// A rank's disaggregation peers.
pub struct Peers {
    /// The rank's role.
    pub role: Role,
    /// The PD transfer peer's control face, for the scheduling loop.
    pub transfer: Option<Box<dyn TransferPeer + Send>>,
    /// Its forward-thread face.
    pub streams: Option<Arc<Streams>>,
    /// EPD: the embedding receiver of a multimodal Prefill rank's first
    /// stage.
    pub embeddings: Option<Box<dyn EmbeddingReceiver + Send>>,
}

/// EPD: a receiver's settings (`EpdReceiveSettings`).
fn receiver_config(epd: &Bound<'_, PyAny>) -> PyResult<ReceiverConfig> {
    let slots: usize = epd.getattr("slots")?.extract()?;
    let region = |base: &str, slot_bytes: &str| -> PyResult<Option<PoolRegion>> {
        let slot_bytes: u64 = epd.getattr(slot_bytes)?.extract()?;
        Ok((slots > 0 && slot_bytes > 0).then_some(PoolRegion {
            base: epd.getattr(base)?.extract()?,
            slot_bytes,
            slots,
        }))
    };
    Ok(ReceiverConfig {
        tp_size: epd.getattr("tp_size")?.extract()?,
        tp_rank: epd.getattr("tp_rank")?.extract()?,
        hidden: epd.getattr("hidden")?.extract()?,
        num_deepstack: epd.getattr("num_deepstack")?.extract()?,
        dtype: epd.getattr("dtype")?.extract()?,
        element_size: epd.getattr("element_size")?.extract()?,
        shard: epd.getattr("shard")?.extract()?,
        pool: region("pool_base", "slot_bytes")?,
        deepstack_pool: region("deepstack_base", "deepstack_slot_bytes")?,
        timeout: seconds(epd.getattr("timeout_s")?.extract()?),
    })
}

#[cfg(test)]
#[test]
fn legacy_epd_receiver_bootstrap_reaches_mooncake_and_http_prefill_requires_barrier() {
    use pyo3::types::PyModule;

    Python::initialize();
    Python::attach(|py| {
        let source = c"
class TransferSettings:
    library = '/__tokenspeed_test__/legacy_mooncake.so'
    local_ip = '127.0.0.1'
    protocol = 'ascend_direct'
    ib_device = ''
    regions = []
    engine_rank = 0

class LegacyReceiveSettings:
    transport = TransferSettings()
    slots = 1
    slot_bytes = 4096
    pool_base = 4096
    deepstack_slot_bytes = 0
    deepstack_base = 0
    tp_size = 1
    tp_rank = 0
    hidden = 8
    num_deepstack = 0
    dtype = 'torch.int32'
    element_size = 4
    shard = False
    timeout_s = 1.0

class PrefillPeer:
    settings = TransferSettings()
    role_settings = None
    mode = 'prefill'

transfer_peer = None
epd_receive = LegacyReceiveSettings()
";
        let bootstrap =
            PyModule::from_code(py, source, c"epd_bootstrap.py", c"epd_bootstrap").unwrap();
        let error = start(
            py,
            bootstrap.as_any(),
            &Outbox::new(),
            &mut Shutdown::default(),
            None,
        )
        .err()
        .expect("the transfer library is unavailable in this test");
        assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
        assert!(error.to_string().contains("legacy_mooncake.so"), "{error}");

        bootstrap
            .getattr("epd_receive")
            .unwrap()
            .setattr("http_host", "127.0.0.1")
            .unwrap();
        // HTTP-only receive must start without loading the unavailable native
        // library, and closing it must not wait for a native engine.
        let mut shutdown = Shutdown::default();
        let peers = start(py, bootstrap.as_any(), &Outbox::new(), &mut shutdown, None)
            .expect("HTTP receive does not need a Mooncake engine");
        assert!(peers.embeddings.is_some());
        drop(peers);
        py.detach(|| shutdown.wait());

        bootstrap
            .setattr(
                "transfer_peer",
                bootstrap.getattr("PrefillPeer").unwrap().call0().unwrap(),
            )
            .unwrap();
        let error = start(
            py,
            bootstrap.as_any(),
            &Outbox::new(),
            &mut Shutdown::default(),
            None,
        )
        .err()
        .expect("HTTP Prefill requires its startup synchronization");
        assert!(error
            .to_string()
            .contains("requires the KV peer startup barrier"));
    });
}

/// The rank's role and peers, started from the settings of the peer object
/// the bootstrap built (`HostBootstrap.transfer_peer`) and, on an EPD
/// Prefill rank's first stage, of its embedding receive (`epd`); the PD
/// peer's outcomes are counted in `metrics`, and `outbox` reaches it from
/// then on. `Role::Plain` and no peer outside disaggregation.
pub fn start(
    py: Python<'_>,
    bootstrap: &Bound<'_, PyAny>,
    outbox: &Outbox,
    shutdown: &mut Shutdown,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
) -> PyResult<Peers> {
    let peer = bootstrap.getattr("transfer_peer")?;
    let epd = bootstrap.getattr("epd_receive")?;
    let refuse_epd =
        || PyRuntimeError::new_err("EPD embeddings are received only on a PD Prefill node");
    let http_host = match epd.getattr_opt("http_host")? {
        Some(host) => host.extract::<Option<String>>()?,
        None => None,
    };
    if peer.is_none() {
        let embeddings = if epd.is_none() {
            None
        } else if let Some(host) = http_host {
            let config = receiver_config(&epd)?;
            let receiver = py
                .detach(|| ts_pd::epd::receiver::Receiver::start_http_rvq(config, host))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Some(Box::new(receiver) as Box<dyn EmbeddingReceiver + Send>)
        } else {
            let settings = epd.getattr("transport")?;
            let peer = PeerConfig {
                library: PathBuf::from(settings.getattr("library")?.extract::<String>()?),
                local_ip: settings.getattr("local_ip")?.extract()?,
                protocol: settings.getattr("protocol")?.extract()?,
                ib_device: settings.getattr("ib_device")?.extract()?,
                regions: settings.getattr("regions")?.extract()?,
                engine_rank: settings.getattr("engine_rank")?.extract()?,
                memory_owner: Some(Arc::new(bootstrap.clone().unbind())),
                metrics,
            };
            let config = receiver_config(&epd)?;
            let receiver = py
                .detach(|| ts_pd::epd::receiver::Receiver::start_standalone(config, peer))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            shutdown.0 = receiver.shutdown_completion();
            Some(Box::new(receiver) as Box<dyn EmbeddingReceiver + Send>)
        };
        return Ok(Peers {
            role: Role::Plain,
            transfer: None,
            streams: None,
            embeddings,
        });
    }
    let settings = peer.getattr("settings")?;
    let role_settings = peer.getattr("role_settings")?;
    let config = PeerConfig {
        library: PathBuf::from(settings.getattr("library")?.extract::<String>()?),
        local_ip: settings.getattr("local_ip")?.extract()?,
        protocol: settings.getattr("protocol")?.extract()?,
        ib_device: settings.getattr("ib_device")?.extract()?,
        regions: settings.getattr("regions")?.extract()?,
        engine_rank: settings.getattr("engine_rank")?.extract()?,
        memory_owner: Some(Arc::new(bootstrap.clone().unbind())),
        metrics,
    };
    let mode: String = peer.getattr("mode")?.extract()?;
    let failed = |error: ts_pd::StartError| PyRuntimeError::new_err(error.to_string());
    match mode.as_str() {
        "prefill" => {
            let wait_for_peers = bootstrap.getattr_opt("wait_for_prefill_transfer_peers")?;
            if http_host.is_some() && wait_for_peers.is_none() {
                return Err(PyRuntimeError::new_err(
                    "HTTP EPD Prefill requires the KV peer startup barrier",
                ));
            }
            let payload: String = role_settings.getattr("bootstrap_payload")?.extract()?;
            let step_address: Option<usize> = peer.getattr("layerwise_step_address")?.extract()?;
            let layerwise = match step_address {
                Some(step_address) => Some(Layerwise {
                    step_address,
                    fields_by_step: role_settings.getattr("fields_by_step")?.extract()?,
                    interval: peer.getattr("layerwise_interval")?.extract()?,
                }),
                None => None,
            };
            let config = PrefillConfig {
                peer: config,
                layout: PrefillLayout {
                    local: contract(&role_settings, "layout")?,
                    wire: contract(&role_settings, "wire_layout")?,
                    arena_base: role_settings.getattr("arena_base")?.extract()?,
                    tp_size: role_settings.getattr("tp_size")?.extract()?,
                    tp_rank: role_settings.getattr("tp_rank")?.extract()?,
                    pp_rank: role_settings.getattr("pp_rank")?.extract()?,
                    fields_by_stage: role_settings.getattr("fields_by_stage")?.extract()?,
                },
                status_rank: role_settings.getattr("status_rank")?.extract()?,
                bootstrap_url: role_settings.getattr("bootstrap_url")?.extract()?,
                bootstrap_payload: serde_json::from_str(&payload)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
                bootstrap_timeout: seconds(
                    role_settings.getattr("bootstrap_timeout_s")?.extract()?,
                ),
                failed_session_ttl: seconds(
                    role_settings.getattr("failed_session_ttl_s")?.extract()?,
                ),
                transfer_workers: role_settings.getattr("transfer_workers")?.extract()?,
                layerwise,
            };
            let (peer, prefill_outbox) =
                py.detach(|| PrefillPeer::start(config)).map_err(failed)?;
            shutdown.0 = Some(peer.shutdown_completion());
            tracing::info!(
                port = peer.port(),
                session = peer.session_id(),
                "PD prefill peer up"
            );
            if let Some(wait) = wait_for_peers {
                wait.call0()?;
            }
            let embeddings = if epd.is_none() {
                None
            } else {
                let config = receiver_config(&epd)?;
                let receiver = py
                    .detach(|| match http_host {
                        Some(host) => ts_pd::epd::receiver::Receiver::start_http_rvq(config, host),
                        None => peer.embedding_receiver(config),
                    })
                    .map_err(failed)?;
                Some(Box::new(receiver) as Box<dyn EmbeddingReceiver + Send>)
            };
            let streams = Arc::new(Streams::Prefill(prefill_outbox));
            let _ = outbox.streams.set(Arc::downgrade(&streams));
            Ok(Peers {
                role: Role::Prefill,
                transfer: Some(Box::new(peer)),
                streams: Some(streams),
                embeddings,
            })
        }
        "decode" => {
            let config = DecodeConfig {
                peer: config,
                arena_base: role_settings.getattr("arena_base")?.extract()?,
                layout: role_settings
                    .getattr("layout")?
                    .cast_into::<PyBytes>()?
                    .as_bytes()
                    .to_vec(),
                tp_size: role_settings.getattr("tp_size")?.extract()?,
                tp_rank: role_settings.getattr("tp_rank")?.extract()?,
                waiting_timeout: seconds(role_settings.getattr("waiting_timeout_s")?.extract()?),
                retirement_timeout: role_settings
                    .getattr("retirement_timeout_s")?
                    .extract::<Option<f64>>()?
                    .map(seconds),
                heartbeat_interval: seconds(
                    role_settings.getattr("heartbeat_interval_s")?.extract()?,
                ),
                heartbeat_max_failures: role_settings
                    .getattr("heartbeat_max_failures")?
                    .extract()?,
            };
            if !epd.is_none() {
                return Err(refuse_epd());
            }
            let (peer, decode_outbox) = py.detach(|| DecodePeer::start(config)).map_err(failed)?;
            shutdown.0 = Some(peer.shutdown_completion());
            tracing::info!(
                port = peer.port(),
                session = peer.session_id(),
                "PD decode peer up"
            );
            let streams = Arc::new(Streams::Decode(decode_outbox));
            let _ = outbox.streams.set(Arc::downgrade(&streams));
            Ok(Peers {
                role: Role::Decode,
                transfer: Some(Box::new(peer)),
                streams: Some(streams),
                embeddings: None,
            })
        }
        other => Err(PyRuntimeError::new_err(format!(
            "no PD peer for mode {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::ffi::c_str;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct RecordingHandover {
        handed_over: Arc<AtomicBool>,
        failed: Arc<AtomicBool>,
    }

    impl RemotePrefillHandover for RecordingHandover {
        fn hand_over(self: Box<Self>) -> Result<(), RemotePrefillHandoverError> {
            self.handed_over.store(true, Ordering::Release);
            Ok(())
        }

        fn fail(self: Box<Self>, _reason: &str) {
            self.failed.store(true, Ordering::Release);
        }
    }

    #[test]
    fn parse_fence_device_rejects_partial_pair() {
        Python::initialize();
        assert_eq!(
            parse_fence_device(Some("cuda".to_owned()), Some(2)).unwrap(),
            Some(("cuda".to_owned(), 2))
        );
        assert_eq!(parse_fence_device(None, None).unwrap(), None);
        let err = parse_fence_device(Some("cuda".to_owned()), None).unwrap_err();
        Python::attach(|py| assert!(err.is_instance_of::<PyValueError>(py)));
        let err = parse_fence_device(None, Some(0)).unwrap_err();
        Python::attach(|py| assert!(err.is_instance_of::<PyValueError>(py)));
    }

    #[test]
    fn handoff_worker_flush_waits_for_prior_remote_prefill_job() {
        Python::initialize();
        let (fence, started, release) = Python::attach(|py| -> PyResult<_> {
            let locals = pyo3::types::PyDict::new(py);
            py.run(
                c_str!(
                    "
import threading

class BlockingFence:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def synchronize(self):
        self.started.set()
        if not self.release.wait(5.0):
            raise RuntimeError('blocking fence timed out')

fence = BlockingFence()
started = fence.started
release = fence.release
"
                ),
                Some(&locals),
                Some(&locals),
            )?;
            Ok((
                locals.get_item("fence")?.unwrap().unbind(),
                locals.get_item("started")?.unwrap().unbind(),
                locals.get_item("release")?.unwrap().unbind(),
            ))
        })
        .unwrap();

        let outbox = Arc::new(Outbox::new());
        // Flushing before the worker has been started is a no-op.
        outbox.flush_handoff();

        let handed_over = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let tx = outbox.handoff_sender().unwrap();
        tx.send(HandoffJob::RemotePrefill {
            pending: Box::new(RecordingHandover {
                handed_over: Arc::clone(&handed_over),
                failed: Arc::clone(&failed),
            }),
            fences: vec![fence],
            device: None,
        })
        .unwrap();

        // Wait until the worker thread enters `fence.synchronize()`.
        let entered: bool = Python::attach(|py| {
            started
                .bind(py)
                .call_method1("wait", (2.0,))?
                .extract::<bool>()
        })
        .unwrap();
        assert!(entered, "handoff worker never reached fence.synchronize()");

        let (flush_done_tx, flush_done_rx) = mpsc::channel();
        let flush_outbox = Arc::clone(&outbox);
        let flusher = thread::spawn(move || {
            flush_outbox.flush_handoff();
            let _ = flush_done_tx.send(());
        });

        assert!(
            matches!(
                flush_done_rx.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "flush_handoff returned while a prior RemotePrefill fence was still blocked"
        );
        assert!(!handed_over.load(Ordering::Acquire));

        Python::attach(|py| release.bind(py).call_method0("set").map(|_| ())).unwrap();
        flush_done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        flusher.join().unwrap();
        assert!(handed_over.load(Ordering::Acquire));
        assert!(!failed.load(Ordering::Acquire));
    }

    #[test]
    fn sync_and_drop_fences_runs_synchronize_and_propagates_errors() {
        Python::initialize();
        let (ok_fence, ok_called, bad_fence) = Python::attach(|py| -> PyResult<_> {
            let locals = pyo3::types::PyDict::new(py);
            py.run(
                c_str!(
                    "
class OkFence:
    def __init__(self):
        self.synced = False
    def synchronize(self):
        self.synced = True

class BadFence:
    def synchronize(self):
        raise RuntimeError('fence boom')

ok = OkFence()
bad = BadFence()
"
                ),
                None,
                Some(&locals),
            )?;
            let ok = locals.get_item("ok")?.unwrap();
            let bad = locals.get_item("bad")?.unwrap();
            Ok((ok.clone().unbind(), ok.unbind(), bad.unbind()))
        })
        .unwrap();

        let mut bound = None;
        sync_and_drop_fences(vec![ok_fence], None, &mut bound).unwrap();
        let synced: bool =
            Python::attach(|py| ok_called.bind(py).getattr("synced")?.extract()).unwrap();
        assert!(synced);

        let err = sync_and_drop_fences(vec![bad_fence], None, &mut bound).unwrap_err();
        assert!(err.contains("fence boom"), "{err}");
    }
}

#[cfg(test)]
#[path = "../../ts-pd/src/tests_support.rs"]
mod native;

#[cfg(test)]
#[test]
fn epd_bootstrap_owner_survives_failed_setup_and_native_unregister_failure() {
    use pyo3::types::PyModule;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[pyclass]
    struct Cache {
        bytes: Vec<u8>,
        alive: Arc<AtomicBool>,
    }
    impl Drop for Cache {
        fn drop(&mut self) {
            self.alive.store(false, Ordering::Release);
        }
    }
    Python::initialize();
    for fail in [false, true] {
        let library = native::NativeLibrary::new();
        let alive = Arc::new(AtomicBool::new(true));
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"
class Transport:
    local_ip = '127.0.0.1'
    protocol = 'tcp'
    ib_device = ''
    regions = []
    engine_rank = 0
class Receive:
    transport = Transport()
    slots = 1
    slot_bytes = 64
    deepstack_slot_bytes = 0
    deepstack_base = 0
    tp_size = 1
    tp_rank = 0
    hidden = 1
    num_deepstack = 0
    dtype = 'torch.uint8'
    element_size = 1
    shard = False
    timeout_s = 1.0
class Bootstrap:
    transfer_peer = None
    epd_receive = Receive()
",
                c"owned_epd.py",
                c"owned_epd",
            )
            .unwrap();
            let bootstrap = module.getattr("Bootstrap").unwrap().call0().unwrap();
            let cache = Bound::new(
                py,
                Cache {
                    bytes: vec![0; 64],
                    alive: alive.clone(),
                },
            )
            .unwrap();
            let epd = bootstrap.getattr("epd_receive").unwrap();
            epd.setattr("pool_base", cache.borrow().bytes.as_ptr() as usize)
                .unwrap();
            epd.getattr("transport")
                .unwrap()
                .setattr("library", library.path().to_str().unwrap())
                .unwrap();
            bootstrap.setattr("cache", cache).unwrap();
            let mut shutdown = Shutdown::default();
            let peers = start(py, &bootstrap, &Outbox::new(), &mut shutdown, None).unwrap();
            if fail {
                library.fail_unregistrations();
            } else {
                library.block_destroy();
            }
            // A later Host setup error can release every caller-owned Python
            // reference before background transport teardown finishes.
            drop(bootstrap);
            drop(peers);
            py.detach(|| {
                if !fail {
                    let entered = library.wait_destroy_entered(Duration::from_secs(3));
                    let retained = alive.load(Ordering::Acquire);
                    library.release_destroy();
                    assert!(entered && retained);
                }
                shutdown.wait();
            });
        });
        // Reattaching flushes PyO3's deferred decrefs from native worker threads.
        Python::attach(|_| assert_eq!(alive.load(Ordering::Acquire), fail));
    }
}
