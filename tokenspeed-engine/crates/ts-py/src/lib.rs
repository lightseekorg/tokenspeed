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

//! `tokenspeed_engine._native`: Python's connection to TokenSpeed engines,
//! over [`ts_client`], for tests and tools that drive an engine
//! (`tokenspeed.runtime.entrypoints.wire_driver`).
//!
//! This module submits token-id requests to the engines and hands back
//! their outputs; tokenizing, detokenizing and stop strings are the
//! caller's. The client's sockets and streams run on the Tokio runtime
//! `pyo3-async-runtimes` owns, so a Python thread waiting on them does not
//! hold the GIL.
//!
//! Every request's outputs land in one queue, which the caller drains a
//! batch at a time ([`Frontend::next_outputs`]): one Python wakeup per step
//! of the engines, not one per request.
//!
//! Requests and control operations cross as their wire frames
//! (`zmq_wire`'s encoding of the `io_struct` messages), so the Python
//! structs stay the caller's representation; control replies come back the
//! same way.

mod bootstrap;
mod l3;
mod transfer_engine;

#[cfg(test)]
mod tests;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use pyo3::{
    create_exception,
    exceptions::PyException,
    prelude::*,
    types::{PyBytes, PyDict, PyList},
    IntoPyObjectExt,
};
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use ts_client::{
    ClientConfig, ClientListener, EngineClient, LoadBalance, OutputChunk, Routing, StreamError,
};
use ts_wire::{EngineOutput, EngineRequest, Value};

create_exception!(
    tokenspeed_engine._native,
    EngineError,
    PyException,
    "The engines are unreachable or refused a submission."
);

create_exception!(
    tokenspeed_engine._native,
    RequestCancelled,
    EngineError,
    "The client cancelled this stream; engine resource retirement may still be in progress."
);

create_exception!(
    tokenspeed_engine._native,
    ControlQueueTimeout,
    EngineError,
    "The control operation expired before dispatch; the client remains usable."
);

create_exception!(
    tokenspeed_engine._native,
    ControlTimeout,
    EngineError,
    "A dispatched control operation expired; the client is closed and requires recovery."
);

fn control_error(error: ts_client::Error) -> PyErr {
    match error {
        ts_client::Error::ControlQueueTimeout { .. } => {
            ControlQueueTimeout::new_err(error.to_string())
        }
        ts_client::Error::Unavailable(StreamError::ControlTimeout { .. }) => {
            ControlTimeout::new_err(error.to_string())
        }
        _ => engine_error(error),
    }
}

fn engine_error(error: impl std::fmt::Display) -> PyErr {
    EngineError::new_err(error.to_string())
}

fn runtime() -> &'static tokio::runtime::Runtime {
    pyo3_async_runtimes::tokio::get_runtime()
}

/// The frontend's sockets, bound, before the engines connect.
#[pyclass(frozen, module = "tokenspeed_engine._native")]
struct FrontendListener {
    listener: Mutex<Option<ClientListener>>,
    handshake_address: String,
}

#[pymethods]
impl FrontendListener {
    /// Bind the handshake, input and output sockets.
    ///
    /// Args:
    ///     handshake_address: The handshake ROUTER the engines dial; a
    ///         `tcp://<host>:0` address binds a free port (read it back from
    ///         `handshake_address`).
    ///     input_address: The input ROUTER, bound like the handshake.
    ///     output_address: The output PULL, bound like the handshake.
    ///     first_engine_index: The first engine's `--zmq-engine-index`.
    ///     num_engines: Engines to wait for, one per attention-DP rank.
    ///     routing: `"round_robin"`, `"least_in_flight"` or
    ///         `"minimum_cache_usage"` for aggregated serving, or
    ///         `"bootstrap_room"` for disaggregated serving (a pinned
    ///         decode request goes to its `data_parallel_rank`).
    ///     handshake_timeout_s: How long `accept` waits for every engine.
    ///     send_timeout_s: How long one message may wait for an engine's
    ///         socket.
    #[staticmethod]
    #[pyo3(signature = (
        *,
        handshake_address,
        input_address,
        output_address,
        first_engine_index,
        num_engines,
        routing,
        handshake_timeout_s,
        send_timeout_s,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn bind(
        py: Python<'_>,
        handshake_address: String,
        input_address: String,
        output_address: String,
        first_engine_index: u16,
        num_engines: u16,
        routing: &str,
        handshake_timeout_s: f64,
        send_timeout_s: f64,
    ) -> PyResult<Self> {
        let routing = match routing {
            "round_robin" => Routing::Aggregated(LoadBalance::RoundRobin),
            "least_in_flight" => Routing::Aggregated(LoadBalance::LeastInFlight),
            "minimum_cache_usage" => Routing::Aggregated(LoadBalance::MinimumCacheUsage),
            "bootstrap_room" => Routing::BootstrapRoom,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown routing {other:?}"
                )));
            }
        };
        let config = ClientConfig {
            handshake_address,
            input_address,
            output_address,
            first_engine_index,
            num_engines,
            routing,
            handshake_timeout: Duration::from_secs_f64(handshake_timeout_s),
            send_timeout: Duration::from_secs_f64(send_timeout_s),
        };
        let listener = py
            .detach(|| runtime().block_on(ClientListener::bind(config)))
            .map_err(engine_error)?;
        Ok(Self {
            handshake_address: listener.handshake_address().to_owned(),
            listener: Mutex::new(Some(listener)),
        })
    }

    /// The handshake address the engines must dial, as bound.
    #[getter]
    fn handshake_address(&self) -> &str {
        &self.handshake_address
    }

    /// Start waiting for every engine to register; `wait` on the result
    /// returns the connected frontend. The wait runs in the background, so
    /// a launcher can start the engines and watch them meanwhile.
    fn accept(&self) -> PyResult<PendingFrontend> {
        let listener = self
            .listener
            .lock()
            .expect("listener lock")
            .take()
            .ok_or_else(|| engine_error("the listener was already accepted"))?;
        Ok(PendingFrontend {
            accept: Mutex::new(Some(runtime().spawn(listener.accept()))),
        })
    }
}

type Accept = tokio::task::JoinHandle<ts_client::Result<EngineClient>>;

/// A frontend waiting for its engines.
#[pyclass(frozen, module = "tokenspeed_engine._native")]
struct PendingFrontend {
    accept: Mutex<Option<Accept>>,
}

#[pymethods]
impl PendingFrontend {
    /// Block until every engine registered, without holding the GIL; raise
    /// `EngineError` if the handshake failed or timed out.
    fn wait(&self, py: Python<'_>) -> PyResult<Frontend> {
        let accept = self
            .accept
            .lock()
            .expect("accept lock")
            .take()
            .ok_or_else(|| engine_error("the frontend was already waited for"))?;
        let client = py
            .detach(|| runtime().block_on(accept))
            .map_err(engine_error)?
            .map_err(engine_error)?;
        let (outputs, receiver) = mpsc::channel(256);
        Ok(Frontend {
            client: Arc::new(client),
            outputs,
            receiver: Arc::new(AsyncMutex::new(receiver)),
        })
    }
}

/// One output of one request: its chunk, or why its stream ended early.
type Delivery = (String, Result<OutputChunk, StreamError>);

/// The gateway's per-rank request, token, and LCM allocator load snapshot.
#[pyclass(frozen, get_all, module = "tokenspeed_engine._native")]
struct LoadSnapshot {
    dp_rank: i64,
    num_running_reqs: i64,
    num_waiting_reqs: i64,
    num_used_pages: i64,
    num_active_pages: i64,
    max_total_pages: i64,
    num_resident_tokens: Option<i64>,
    num_waiting_uncached_tokens: Option<i64>,
    instance_id: Option<String>,
    report_version: Option<u64>,
    observed_at_unix_ms: Option<u64>,
    ready_landing_cleanup: Option<u64>,
    ready_import_preparing: Option<u64>,
    ready_executor_owned: Option<u64>,
    ready_write_tasks_limit: Option<u64>,
    ready_write_tasks_reserved: Option<u64>,
    ready_unretired_transfers: Option<u64>,
}

fn engine_dict<'py>(
    py: Python<'py>,
    index: u16,
    ready: &ts_wire::EngineCoreReadyResponse,
) -> PyResult<Bound<'py, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("index", index)?;
    info.set_item("max_model_len", ready.max_model_len)?;
    info.set_item("output_vocab_size", ready.output_vocab_size)?;
    info.set_item("data_parallel_rank", ready.data_parallel_rank)?;
    info.set_item("data_parallel_size", ready.data_parallel_size)?;
    info.set_item("kv_cache_size_tokens", ready.kv_cache_size_tokens)?;
    info.set_item("request_types", ready.request_types.clone())?;
    info.set_item("disaggregation_mode", ready.disaggregation_mode.clone())?;
    info.set_item("bootstrap_host", ready.bootstrap_host.clone())?;
    info.set_item("bootstrap_port", ready.bootstrap_port)?;
    Ok(info)
}

/// The connected engines.
#[pyclass(frozen, module = "tokenspeed_engine._native")]
struct Frontend {
    client: Arc<EngineClient>,
    /// Every request's outputs, in arrival order per request.
    outputs: mpsc::Sender<Delivery>,
    receiver: Arc<AsyncMutex<mpsc::Receiver<Delivery>>>,
}

#[pymethods]
impl Frontend {
    /// The engines, in index order: each one's index and the configuration
    /// it registered with (`max_model_len`, `data_parallel_rank`,
    /// `request_types`, `disaggregation_mode`, ...).
    fn engines<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let engines = PyList::empty(py);
        for engine in self.client.engines() {
            engines.append(engine_dict(py, engine.index, &engine.ready)?)?;
        }
        Ok(engines)
    }

    /// Each engine's latest reported load, in index order:
    /// `(num_running, num_waiting, kv_active_pages, kv_total_pages)`.
    fn loads(&self) -> Vec<(i64, i64, i64, i64)> {
        self.client
            .loads()
            .into_iter()
            .map(|load| {
                (
                    load.num_running,
                    load.num_waiting,
                    load.kv_active_pages,
                    load.kv_total_pages,
                )
            })
            .collect()
    }

    /// Current native reports for every rank, or no snapshots while any
    /// rank lacks capacity or has missed three one-second load heartbeats.
    fn fresh_snapshots(&self) -> Vec<LoadSnapshot> {
        self.client
            .fresh_loads(Duration::from_secs(3))
            .into_iter()
            .map(|(dp_rank, load)| LoadSnapshot {
                dp_rank,
                instance_id: load.ready_load.as_ref().map(|r| r.instance_id.clone()),
                report_version: load.ready_load.as_ref().map(|r| r.report_version),
                observed_at_unix_ms: load.ready_load.as_ref().map(|r| r.observed_at_unix_ms),
                ready_landing_cleanup: load.ready_load.as_ref().map(|r| r.counts.landing_cleanup),
                ready_import_preparing: load.ready_load.as_ref().map(|r| r.counts.import_preparing),
                ready_executor_owned: load.ready_load.as_ref().map(|r| r.counts.executor_owned),
                ready_write_tasks_limit: load
                    .ready_load
                    .as_ref()
                    .map(|r| r.counts.write_tasks_limit),
                ready_write_tasks_reserved: load
                    .ready_load
                    .as_ref()
                    .map(|r| r.counts.write_tasks_reserved),
                ready_unretired_transfers: load
                    .ready_load
                    .as_ref()
                    .map(|r| r.counts.unretired_transfers),
                num_running_reqs: load.num_running,
                num_waiting_reqs: load.num_waiting,
                num_used_pages: load.kv_used_pages,
                num_active_pages: load.kv_active_pages,
                max_total_pages: load.kv_total_pages,
                num_resident_tokens: load.num_resident_tokens,
                num_waiting_uncached_tokens: load.num_waiting_uncached_tokens,
            })
            .collect()
    }

    /// This frontend's attached request streams per engine, in index order.
    /// `abort` and `cancel` decrease this count when they detach a stream.
    fn in_flight(&self) -> Vec<usize> {
        self.client.in_flight()
    }

    /// Submit a generate request, given as its wire frames (the payload
    /// `zmq_wire` encodes, without the type frame). Its outputs arrive
    /// through `next_outputs`; awaiting this returns once the engine has
    /// the request.
    fn generate<'py>(&self, py: Python<'py>, frames: Vec<Vec<u8>>) -> PyResult<Bound<'py, PyAny>> {
        let request = match EngineRequest::from_frames(&request_frames(
            ts_wire::frames::REQ_TYPE_ADD,
            frames,
        ))
        .map_err(engine_error)?
        {
            EngineRequest::Add(request) => *request,
            _ => unreachable!("the type frame names a generate request"),
        };
        let client = self.client.clone();
        let outputs = self.outputs.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut stream = client.generate(request).await.map_err(engine_error)?;
            let rid = stream.rid().to_owned();
            tokio::spawn(async move {
                while let Some(item) = stream.next().await {
                    if outputs.send((rid.clone(), item)).await.is_err() {
                        // The frontend is gone; dropping the stream aborts it.
                        return;
                    }
                }
            });
            Ok(())
        })
    }

    /// Pause or resume peer pulls while local decode continues.
    fn set_ready_paused<'py>(&self, py: Python<'py>, paused: bool) -> PyResult<Bound<'py, PyAny>> {
        let client = self.client.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            client.set_ready_paused(paused).await.map_err(engine_error)
        })
    }

    /// Return the merged migration as a msgpack ReadyNotice keyed by the full encoded
    /// ReadyClaim. Pass the other Frontend for claims spanning separate connections.
    #[pyo3(signature = (claim, peer=None))]
    fn migration_record<'py>(
        &self,
        py: Python<'py>,
        claim: Vec<u8>,
        peer: Option<PyRef<'_, Frontend>>,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let claim = ts_wire::decode_bytes(&claim).map_err(engine_error)?;
        let record = self
            .client
            .migration_record(
                &claim,
                peer.as_ref().map(|frontend| frontend.client.as_ref()),
            )
            .map_err(engine_error)?;
        Ok(record.map(|record| PyBytes::new(py, &ts_wire::encode_frames(&record)[0])))
    }

    /// Receive a msgpack ReadyNotice for the result-channel adapter.
    fn next_ready_notice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let client = self.client.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let notice = client.next_ready_notice().await.map_err(engine_error)?;
            let frames = ts_wire::encode_frames(&notice);
            Python::attach(|py| Ok(PyBytes::new(py, &frames[0]).unbind()))
        })
    }

    /// The adapter has verified the source claim, the output boundary and cancellation.
    fn accept_executor<'py>(
        &self,
        py: Python<'py>,
        engine_index: u16,
        claim: Vec<u8>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let claim = ts_wire::decode_bytes(&claim).map_err(engine_error)?;
        let client = self.client.clone();
        let outputs = self.outputs.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            if let Some(mut stream) = client
                .accept_executor(engine_index, claim)
                .await
                .map_err(engine_error)?
            {
                let rid = stream.rid().to_owned();
                tokio::spawn(async move {
                    while let Some(item) = stream.next().await {
                        if outputs.send((rid.clone(), item)).await.is_err() {
                            return;
                        }
                    }
                });
            }
            Ok(())
        })
    }

    /// Wait for outputs and return every one that arrived, oldest first: a
    /// `(rid, chunk)` per output, where the chunk is a dict, or an
    /// `EngineError` for a stream ended without a finished output.
    /// The `cancel` method yields its subclass `RequestCancelled`.
    fn next_outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let receiver = self.receiver.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut receiver = receiver.lock().await;
            let Some(first) = receiver.recv().await else {
                return Err(engine_error("the frontend is closed"));
            };
            let mut batch = vec![first];
            while let Ok(next) = receiver.try_recv() {
                batch.push(next);
            }
            Ok(Deliveries(batch))
        })
    }

    /// Send an abort and close its local stream. `next_outputs` yields a
    /// terminal chunk with `finish_reason` set to `"abort"` after any queued
    /// outputs, or the terminal result if the stream already ended.
    /// Resolves to True if the abort was sent or False if the request was
    /// absent. Use a fresh request id for a subsequent submission.
    fn abort<'py>(&self, py: Python<'py>, rid: String) -> PyResult<Bound<'py, PyAny>> {
        let client = self.client.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            client.abort(&rid).await.map_err(engine_error)
        })
    }

    /// Send an abort and close this client's stream. `next_outputs` yields
    /// `(rid, RequestCancelled)` after any already queued outputs.
    /// Resolves to True only if this call closed the stream; False if it
    /// was absent or finished/closed concurrently. A failed or interrupted
    /// send leaves the stream attached for retry unless it ended independently.
    /// If cancellation completed before the awaitable was interrupted, its
    /// result remains queued. This is not an engine/cache/transfer retirement fence.
    /// Use a fresh request id for a subsequent submission.
    fn cancel<'py>(&self, py: Python<'py>, rid: String) -> PyResult<Bound<'py, PyAny>> {
        let client = self.client.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            client.cancel(&rid).await.map_err(engine_error)
        })
    }

    /// Run a control operation, given as its wire frames (`zmq_wire`'s
    /// control encoding, without the type frame), on every engine; resolves
    /// to each engine's reply frames, in arrival order.
    #[pyo3(signature = (frames, *, timeout_s=None))]
    fn control<'py>(
        &self,
        py: Python<'py>,
        frames: Vec<Vec<u8>>,
        timeout_s: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let timeout = timeout_s
            .map(|seconds| {
                Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|value| !value.is_zero())
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "control timeout must be finite and positive",
                        )
                    })
            })
            .transpose()?;
        let request = match EngineRequest::from_frames(&request_frames(
            ts_wire::frames::REQ_TYPE_CONTROL,
            frames,
        ))
        .map_err(engine_error)?
        {
            EngineRequest::Control(request) => *request,
            _ => unreachable!("the type frame names a control operation"),
        };
        let client = self.client.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let replies = match timeout {
                Some(timeout) => client.control_with_timeout(request, timeout).await,
                None => client.control(request).await,
            }
            .map_err(control_error)?;
            Ok(replies
                .into_iter()
                .map(|reply| {
                    EngineOutput::Control(Box::new(reply))
                        .to_frames()
                        .into_iter()
                        .map(|frame| frame.to_vec())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>())
        })
    }
}

fn request_frames(type_frame: u8, frames: Vec<Vec<u8>>) -> Vec<Bytes> {
    std::iter::once(Bytes::copy_from_slice(&[type_frame]))
        .chain(frames.into_iter().map(Bytes::from))
        .collect()
}

/// A batch of [`Delivery`]s, as Python receives it.
struct Deliveries(Vec<Delivery>);

impl<'py> IntoPyObject<'py> for Deliveries {
    type Target = PyList;
    type Output = Bound<'py, PyList>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        let list = PyList::empty(py);
        for (rid, item) in self.0 {
            let output = match item {
                Ok(chunk) => chunk_dict(py, chunk)?.into_any(),
                Err(error) => match error {
                    StreamError::Cancelled => RequestCancelled::new_err(error.to_string()),
                    _ => EngineError::new_err(error.to_string()),
                }
                .into_value(py)
                .into_bound_py_any(py)?,
            };
            list.append((rid, output))?;
        }
        Ok(list)
    }
}

/// An output chunk as a dict with the fields of [`OutputChunk`].
fn chunk_dict<'py>(py: Python<'py>, chunk: OutputChunk) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("output_ids", chunk.output_ids)?;
    dict.set_item("finish_reason", chunk.finish_reason)?;
    dict.set_item(
        "finish_details",
        chunk
            .finish_details
            .map(|details| {
                let map = PyDict::new(py);
                for (key, value) in details.0 {
                    map.set_item(key, value_to_py(py, value)?)?;
                }
                PyResult::Ok(map)
            })
            .transpose()?,
    )?;
    dict.set_item(
        "request_timing",
        chunk
            .request_timing
            .map(|timing| request_timing_dict(py, timing))
            .transpose()?,
    )?;
    dict.set_item("prompt_tokens", chunk.prompt_tokens)?;
    dict.set_item("completion_tokens", chunk.completion_tokens)?;
    dict.set_item("cached_tokens", chunk.cached_tokens)?;
    dict.set_item("reasoning_tokens", chunk.reasoning_tokens)?;
    dict.set_item("output_token_logprobs", chunk.output_token_logprobs)?;
    dict.set_item(
        "output_full_vocab_topk",
        PyBytes::new(py, &chunk.output_full_vocab_topk),
    )?;
    dict.set_item(
        "output_token_cumulative_probs",
        chunk.output_token_cumulative_probs,
    )?;
    dict.set_item("spec_verify_ct", chunk.spec_verify_ct)?;
    dict.set_item("accept_draft_tokens", chunk.accept_draft_tokens)?;
    dict.set_item("input_token_logprobs", chunk.input_token_logprobs)?;
    dict.set_item("input_top_logprobs", chunk.input_top_logprobs)?;
    dict.set_item("output_top_logprobs", chunk.output_top_logprobs)?;
    Ok(dict)
}

fn request_timing_dict(
    py: Python<'_>,
    timing: ts_wire::RequestTiming,
) -> PyResult<Bound<'_, PyDict>> {
    fn timestamp(py: Python<'_>, stamp: ts_wire::RequestTimestamp) -> PyResult<Bound<'_, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("ts_unix_ns", stamp.ts_unix_ns)?;
        dict.set_item("ts_mono_ns", stamp.ts_mono_ns)?;
        Ok(dict)
    }

    let clock = PyDict::new(py);
    clock.set_item("host_id", timing.clock.host_id)?;
    clock.set_item("process_instance_id", timing.clock.process_instance_id)?;
    clock.set_item("clock_sync", timing.clock.clock_sync)?;
    clock.set_item("clock_uncertainty_ns", timing.clock.clock_uncertainty_ns)?;
    let events = PyDict::new(py);
    events.set_item(
        "accepted",
        timing
            .events
            .accepted
            .map(|stamp| timestamp(py, stamp))
            .transpose()?,
    )?;
    events.set_item(
        "kv_ready",
        timing
            .events
            .kv_ready
            .map(|stamp| timestamp(py, stamp))
            .transpose()?,
    )?;
    events.set_item("finished", timestamp(py, timing.events.finished)?)?;
    let dict = PyDict::new(py);
    dict.set_item("role", timing.role)?;
    dict.set_item("dp_rank", timing.dp_rank)?;
    dict.set_item("tp_rank", timing.tp_rank)?;
    dict.set_item("clock", clock)?;
    dict.set_item("events", events)?;
    dict.set_item("kv_output_tokens", timing.kv_output_tokens)?;
    dict.set_item("e2e_latency_s", timing.e2e_latency_s)?;
    Ok(dict)
}

fn value_to_py(py: Python<'_>, value: Value) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Value::Nil => py.None(),
        Value::Bool(value) => value.into_py_any(py)?,
        Value::Int(value) => match value {
            ts_wire::msgpack::Integer::Signed(value) => value.into_py_any(py)?,
            ts_wire::msgpack::Integer::Unsigned(value) => value.into_py_any(py)?,
        },
        Value::Float(value) => value.into_py_any(py)?,
        Value::Str(value) => value.into_py_any(py)?,
        Value::Bin(value) => PyBytes::new(py, &value).into_py_any(py)?,
        Value::Array(values) => values
            .into_iter()
            .map(|value| value_to_py(py, value))
            .collect::<PyResult<Vec<_>>>()?
            .into_py_any(py)?,
        Value::Map(entries) => {
            let map = PyDict::new(py);
            for (key, value) in entries {
                map.set_item(value_to_py(py, key)?, value_to_py(py, value)?)?;
            }
            map.into_py_any(py)?
        }
        Value::Ext(_, value) => PyBytes::new(py, &value).into_py_any(py)?,
    })
}

/// The Python module.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<bootstrap::BootstrapServer>()?;
    module.add_class::<l3::L3Executor>()?;
    module.add_class::<transfer_engine::TransferEngine>()?;
    module.add_class::<FrontendListener>()?;
    module.add_class::<PendingFrontend>()?;
    module.add_class::<Frontend>()?;
    module.add_class::<LoadSnapshot>()?;
    module.add("EngineError", module.py().get_type::<EngineError>())?;
    module.add(
        "ControlQueueTimeout",
        module.py().get_type::<ControlQueueTimeout>(),
    )?;
    module.add("ControlTimeout", module.py().get_type::<ControlTimeout>())?;
    module.add(
        "RequestCancelled",
        module.py().get_type::<RequestCancelled>(),
    )?;
    Ok(())
}
