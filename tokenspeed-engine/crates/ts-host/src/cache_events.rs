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

//! Opt-in, bounded cache ownership and physical-copy observations.
//!
//! This is a diagnostic sideband, never scheduler feedback. Both producers
//! share the host's existing nonblocking log writer and immutable identity.

use std::{
    io::{self, Write},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, OnceLock, TryLockError,
    },
};

use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList, PySequence, PyString, PyTuple},
};
use serde_json::{json, Map, Value};
use tracing_appender::non_blocking::NonBlocking;
use ts_scheduler::{
    cache_events::MAX_CACHE_EVENT_REQUEST_BYTES, CacheEventObserver, CacheObservation,
    CacheObservationKind, CacheObservationLosses, Scheduler,
};

const MAX_INSTANCE_BYTES: usize = 128;
const MAX_RECORD_BYTES: usize = 8192;
const MAX_COMPLETIONS: usize = 4096;
const MAX_PENDING_RECORDS: usize = 4096;

#[derive(Clone)]
pub(crate) struct Settings {
    instance: String,
}

impl Settings {
    pub(crate) fn from_env(async_logging: bool) -> Result<Option<Self>, String> {
        let read = |name| match std::env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(_) => Err(format!("{name} must be valid UTF-8")),
        };
        let enabled = read("TOKENSPEED_CACHE_EVENT_LOG")?;
        if enabled.as_deref() != Some("1") {
            return Self::parse(enabled.as_deref(), None, async_logging);
        }
        Self::parse(
            enabled.as_deref(),
            read("TOKENSPEED_CACHE_EVENT_INSTANCE")?.as_deref(),
            async_logging,
        )
    }

    fn parse(
        enabled: Option<&str>,
        instance: Option<&str>,
        async_logging: bool,
    ) -> Result<Option<Self>, String> {
        match enabled {
            None | Some("0") => return Ok(None),
            Some("1") => (),
            _ => return Err("TOKENSPEED_CACHE_EVENT_LOG must be 0 or 1".to_owned()),
        }
        if !async_logging {
            return Err("TOKENSPEED_CACHE_EVENT_LOG=1 requires --enable-async-logging".to_owned());
        }
        let instance = instance.filter(|value| {
            !value.is_empty() && value.len() <= MAX_INSTANCE_BYTES
                && value.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        }).ok_or_else(|| "TOKENSPEED_CACHE_EVENT_INSTANCE must contain 1..128 ASCII letters, digits, '.', '_' or '-'".to_owned())?;
        Ok(Some(Self {
            instance: instance.to_owned(),
        }))
    }
}

/// Query the linked native scheduler, without bootstrapping a model.
pub(crate) fn protocol() -> String {
    format!(
        "tokenspeed-cache-events-v{}",
        ts_scheduler::cache_event_protocol_version()
    )
}

/// The scheduler's sink owns a clone until its last slot has been released.
/// The final clone writes a terminal summary before the host drains logging.
#[derive(Clone)]
pub(crate) struct CacheEvents(Arc<Context>);

struct Context {
    instance: String,
    role: &'static str,
    dp_rank: i64,
    physical_rank: usize,
    writer: NonBlocking,
    pending: mpsc::SyncSender<Value>,
    publication: Mutex<Publication>,
    pending_losses: AtomicU64,
    lost_observations: AtomicU64,
    reported_log_losses: AtomicUsize,
    native_losses: OnceLock<CacheObservationLosses>,
}

/// One publisher assigns sequences and enqueues complete lines in that order.
/// Producers only try-send/try-lock: a concurrent native destructor must not
/// wait on another callback, Python, or output I/O.
struct Publication {
    pending: mpsc::Receiver<Value>,
    next_sequence: u64,
}

impl CacheEvents {
    pub(crate) fn install(
        settings: Settings,
        engine_role: &str,
        dp_rank: i64,
        physical_rank: usize,
        writer: NonBlocking,
        scheduler: &mut Scheduler,
    ) -> Result<Self, String> {
        let role = match engine_role {
            "null" => "fused",
            "prefill" => "prefill",
            "decode" => "decode",
            _ => {
                return Err("cache observations require a fused, prefill or decode host".to_owned())
            }
        };
        if dp_rank < 0 {
            return Err("cache observations require a nonnegative DP rank".to_owned());
        }
        let (pending, records) = mpsc::sync_channel(MAX_PENDING_RECORDS);
        let context = Self(Arc::new(Context {
            instance: settings.instance,
            role,
            dp_rank,
            physical_rank,
            writer,
            pending,
            publication: Mutex::new(Publication {
                pending: records,
                next_sequence: 0,
            }),
            pending_losses: AtomicU64::new(0),
            lost_observations: AtomicU64::new(0),
            reported_log_losses: AtomicUsize::new(0),
            native_losses: OnceLock::new(),
        }));
        let sink = context.clone();
        let (observer, losses) = CacheEventObserver::new(move |event, request_id| {
            sink.0.native(event, request_id);
        });
        let _ = context.0.native_losses.set(losses);
        scheduler
            .install_cache_event_observer(observer)
            .map_err(|error| error.to_string())?;
        context
            .0
            .emit(json!({"event": "trace_started", "scope": "physical_rank"}));
        Ok(context)
    }

    /// Called under the ordinary completion query's GIL, after its ACK poll.
    /// Invalid diagnostics invalidate evidence without swallowing those ACKs.
    pub(crate) fn poll(&self, plane: &Bound<'_, PyAny>) {
        self.0.report_losses();
        if self.poll_python(plane).is_err() {
            self.0.loss("invalid_completion_poll", 1);
        }
    }

    fn poll_python(&self, plane: &Bound<'_, PyAny>) -> PyResult<()> {
        let result = plane.call_method0("poll_cache_observations")?;
        let (records, dropped): (Bound<'_, PyList>, u64) = result.extract()?;
        if dropped > 0 {
            self.0.loss("python_observation_overflow", dropped);
        }
        if records.len() > MAX_COMPLETIONS {
            self.0
                .loss("completion_batch_too_large", records.len() as u64);
            return Ok(());
        }
        for record in records.iter() {
            match completion(&record) {
                Ok(record) => self.0.emit(record),
                Err(_) => self.0.loss("invalid_completion_record", 1),
            }
        }
        Ok(())
    }
}

impl Context {
    fn native(&self, event: &CacheObservation, request_id: &str) {
        if event.admission_id == 0 || event.slot < 0 || event.slot_generation == 0 {
            self.loss("invalid_native_identity", 1);
            return;
        }
        let (name, kind) = match event.kind {
            CacheObservationKind::SlotAssigned => ("slot_assigned", "slot"),
            CacheObservationKind::SlotReleased => ("slot_released", "slot"),
            CacheObservationKind::RestoreScheduled => ("restore_scheduled", "snapshot_restore"),
            CacheObservationKind::PrefixLoadScheduled => ("prefix_load_scheduled", "prefix_load"),
            _ => {
                self.loss("unknown_native_kind", 1);
                return;
            }
        };
        let mut record = json!({
            "event": name, "kind": kind, "scope": "scheduler_replica",
            "request_id": request_id, "admission_id": event.admission_id,
            "slot": event.slot, "slot_generation": event.slot_generation,
        });
        if kind == "slot" {
            record["slot_previous_admission_id"] = event.slot_previous_admission_id.into();
        } else {
            record["op_id"] = event.op_id.into();
            record["op_generation"] = event.op_generation.into();
        }
        if event.kind == CacheObservationKind::RestoreScheduled {
            record["previous_slot"] = event.previous_slot.into();
            record["previous_slot_generation"] = event.previous_slot_generation.into();
            record["slot_previous_admission_id"] = event.slot_previous_admission_id.into();
            record["restore_sequence"] = event.restore_sequence.into();
            record["committed_tokens"] = event.committed_tokens.into();
            record["computed_tokens"] = event.computed_tokens.into();
            record["prompt_tokens"] = event.prompt_tokens.into();
        }
        self.emit(record);
    }

    fn loss(&self, reason: &'static str, count: u64) {
        self.lost_observations.fetch_add(count, Ordering::Relaxed);
        self.emit(json!({
            "event": "observation_loss", "scope": "physical_rank",
            "reason": reason, "dropped_count": count, "evidence_valid": false,
        }));
    }

    fn report_losses(&self) {
        self.publish_pending();
        let pending_losses = self.pending_losses.swap(0, Ordering::Relaxed);
        if pending_losses > 0 {
            // Counted at rejection even if this loss record is itself dropped.
            self.emit(json!({
                "event": "observation_loss", "scope": "physical_rank",
                "reason": "publication_queue_overflow", "dropped_count": pending_losses,
                "evidence_valid": false,
            }));
        }
        if let Some(losses) = self.native_losses.get() {
            let lost = losses.take();
            if lost > 0 {
                self.loss("native_observation_rejected", lost);
            }
        }
        let lost = self.writer.error_counter().dropped_lines();
        let previous = self.reported_log_losses.swap(lost, Ordering::Relaxed);
        if lost > previous {
            self.loss("log_queue_overflow", (lost - previous) as u64);
        }
    }

    fn emit(&self, record: Value) {
        if self.pending.try_send(record).is_err() {
            self.lost_observations.fetch_add(1, Ordering::Relaxed);
            self.pending_losses.fetch_add(1, Ordering::Relaxed);
        }
        self.publish_pending();
    }

    fn publish_pending(&self) {
        let mut publication = match self.publication.try_lock() {
            Ok(publication) => publication,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        // Bound each callback's work even if other producers keep arriving.
        // A poll or the last owner's Drop drains any records left behind.
        for _ in 0..MAX_PENDING_RECORDS {
            let Ok(record) = publication.pending.try_recv() else {
                break;
            };
            let sequence = publication.next_sequence;
            publication.next_sequence += 1;
            self.write_record(record, sequence);
        }
    }

    fn write_record(&self, mut record: Value, sequence: u64) {
        record["protocol"] = protocol().into();
        record["instance_id"] = self.instance.as_str().into();
        record["role"] = self.role.into();
        record["dp_rank"] = self.dp_rank.into();
        record["physical_rank"] = self.physical_rank.into();
        record["record_sequence"] = sequence.into();
        record["log_dropped_lines"] = self.writer.error_counter().dropped_lines().into();
        let mut buffer = RecordBuffer(Vec::with_capacity(MAX_RECORD_BYTES));
        // Only fixed scalar fields and bounded identity strings enter this
        // writer. Even a future schema mistake cannot emit a partial object.
        let encoded = buffer
            .write_all(b"[cache-event] ")
            .and_then(|()| serde_json::to_writer(&mut buffer, &record).map_err(io::Error::other))
            .and_then(|()| buffer.write_all(b"\n"));
        if encoded.is_err() {
            // This fixed-size loss record always fits the same bound. Keep
            // the skipped sequence too, in case the loss record is dropped.
            self.loss("record_too_large", 1);
            return;
        }
        if self.writer.clone().write_all(&buffer.0).is_err() {
            self.lost_observations.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        self.report_losses();
        self.emit(json!({
            "event": "trace_finished", "scope": "physical_rank",
            "lost_observations": self.lost_observations.load(Ordering::Relaxed),
            "evidence_valid": self.lost_observations.load(Ordering::Relaxed) == 0
                && self.writer.error_counter().dropped_lines() == 0,
        }));
    }
}

struct RecordBuffer(Vec<u8>);

impl Write for RecordBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_RECORD_BYTES - self.0.len() {
            return Err(io::Error::other("cache event exceeds record bound"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn required<'py>(record: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    record
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err("missing cache observation field"))
}

fn timing_label(value: &Bound<'_, PyAny>, remaining: &mut usize) -> PyResult<String> {
    let text = value.cast::<PyString>()?;
    if text.len()? > *remaining {
        return Err(PyValueError::new_err("oversized cache batch label"));
    }
    let text = text.to_str()?;
    *remaining = remaining
        .checked_sub(text.len())
        .ok_or_else(|| PyValueError::new_err("oversized cache batch label"))?;
    Ok(text.to_owned())
}

/// A copy-stream timer belongs to a batch; only its first observation carries the sample.
fn copy_batch_timing(value: &Bound<'_, PyAny>, batch_id: Option<u64>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    let timing = value.cast::<PyDict>()?;
    let id: u64 = required(timing, "batch_id")?.extract()?;
    if timing.len() != 7 || Some(id) != batch_id {
        return Err(PyValueError::new_err(
            "invalid cache batch timing fields or identity",
        ));
    }
    let ids = required(timing, "group_ids")?;
    let counts = required(timing, "rows_by_group")?;
    for seq in [&ids, &counts] {
        if !(seq.is_instance_of::<PyTuple>() || seq.is_instance_of::<PyList>()) {
            return Err(PyValueError::new_err("invalid cache batch group sequence"));
        }
    }
    let ids = ids.cast::<PySequence>()?;
    let counts = counts.cast::<PySequence>()?;
    let size = ids.len()?;
    // Even an empty JSON string plus its row count needs more than three bytes.
    if size != counts.len()? || size > MAX_RECORD_BYTES / 3 {
        return Err(PyValueError::new_err("invalid cache batch group counts"));
    }
    let mut remaining = MAX_RECORD_BYTES;
    let backend = timing_label(&required(timing, "backend")?, &mut remaining)?;
    let status = timing_label(&required(timing, "status")?, &mut remaining)?;
    let elapsed: Option<f64> = required(timing, "elapsed_ms")?.extract()?;
    match (status.as_str(), elapsed) {
        ("measured", Some(ms)) if ms.is_finite() && ms >= 0.0 => (),
        ("unsupported", None) => (),
        _ => return Err(PyValueError::new_err("invalid cache batch timing sample")),
    }
    let mut groups = Vec::with_capacity(size);
    let mut rows = Vec::with_capacity(size);
    for i in 0..size {
        groups.push(timing_label(&ids.get_item(i)?, &mut remaining)?);
        rows.push(counts.get_item(i)?.extract::<u64>()?);
    }
    Ok(
        json!({"batch_id": id, "backend": backend, "group_ids": groups, "rows_by_group": rows,
        "bytes": required(timing, "bytes")?.extract::<u64>()?, "elapsed_ms": elapsed, "status": status}),
    )
}

/// Export the observation schema, including its optional typed copy-batch sample.
fn completion(record: &Bound<'_, PyAny>) -> PyResult<Value> {
    let record = record.cast::<PyDict>()?;
    let kind = required(record, "kind")?;
    let kind = kind.cast::<PyString>()?;
    if kind.len()? > 32 {
        return Err(PyValueError::new_err("invalid cache observation kind"));
    }
    let kind = kind.to_str()?;
    if kind == "host_transfer" {
        return transfer_completion(record);
    }
    let (event, expected_fields) = match kind {
        "snapshot_restore" => ("restore_completed", 21),
        "prefix_load" => ("prefix_load_completed", 14),
        _ => return Err(PyValueError::new_err("invalid cache observation kind")),
    };
    // Identity/context fields supplied by Python must not shadow host labels.
    if record.len() != expected_fields {
        return Err(PyValueError::new_err("unexpected cache observation fields"));
    }
    let rid = required(record, "request_id")?;
    let rid = rid.cast::<PyString>()?;
    if rid.len()? > MAX_CACHE_EVENT_REQUEST_BYTES {
        return Err(PyValueError::new_err("invalid cache observation identity"));
    }
    let rid = rid.to_str()?;
    if rid.is_empty() || rid.len() > MAX_CACHE_EVENT_REQUEST_BYTES {
        return Err(PyValueError::new_err("invalid cache observation identity"));
    }
    let slot: i32 = required(record, "request_pool_index")?.extract()?;
    let admission: u64 = required(record, "admission_id")?.extract()?;
    let generation: u64 = required(record, "slot_generation")?.extract()?;
    if slot < 0 || admission == 0 || generation == 0 {
        return Err(PyValueError::new_err("invalid cache observation ownership"));
    }
    let op_id: u32 = required(record, "op_id")?.extract()?;
    let mut result = Map::new();
    result.insert("event".into(), event.into());
    result.insert("scope".into(), "local_physical".into());
    result.insert("kind".into(), kind.into());
    result.insert("request_id".into(), rid.into());
    result.insert("slot".into(), slot.into());
    result.insert("admission_id".into(), admission.into());
    result.insert("slot_generation".into(), generation.into());
    result.insert("op_id".into(), op_id.into());
    for key in [
        "op_generation",
        "l2_rows",
        "l2_bytes",
        "pool_rows",
        "pool_bytes",
        "slot_state_image_bytes",
    ] {
        let value: u64 = required(record, key)?.extract()?;
        result.insert(key.into(), value.into());
    }
    if kind == "snapshot_restore" {
        for key in [
            "previous_slot_generation",
            "slot_previous_admission_id",
            "restore_sequence",
        ] {
            let value: u64 = required(record, key)?.extract()?;
            result.insert(key.into(), value.into());
        }
        for key in [
            "previous_slot",
            "committed_tokens",
            "computed_tokens",
            "prompt_tokens",
        ] {
            let value: i32 = required(record, key)?.extract()?;
            if value < 0 {
                return Err(PyValueError::new_err("invalid cache observation frontier"));
            }
            result.insert(key.into(), value.into());
        }
    }
    let batch_id: Option<u64> = required(record, "copy_batch_id")?.extract()?;
    result.insert("copy_batch_id".into(), batch_id.into());
    result.insert(
        "h2d_batch_timing".into(),
        copy_batch_timing(&required(record, "h2d_batch_timing")?, batch_id)?,
    );
    Ok(result.into())
}

/// Batch-local copy latency; does not pretend to identify one request's completion.
fn transfer_completion(record: &Bound<'_, PyDict>) -> PyResult<Value> {
    let phase: String = required(record, "phase")?.extract()?;
    let direction = match phase.as_str() {
        "write_back" | "snapshot_store" => "d2h",
        "prefix_load" | "snapshot_restore" => "h2d",
        _ => return Err(PyValueError::new_err("invalid host transfer phase")),
    };
    if record.len() != 8 {
        return Err(PyValueError::new_err("unexpected host transfer fields"));
    }
    let mut result = json!({
        "event": "host_transfer_completed", "scope": "local_physical_batch",
        "kind": "host_transfer", "phase": phase, "direction": direction,
        "latency_scope": "submission_to_observed_completion",
    });
    for key in [
        "operation_count",
        "elapsed_ns",
        "l2_rows",
        "l2_bytes",
        "pool_rows",
        "pool_bytes",
    ] {
        let value: u64 = required(record, key)?.extract()?;
        result[key] = value.into();
    }
    Ok(result)
}

#[cfg(test)]
#[path = "tests/cache_events.rs"]
mod tests;
