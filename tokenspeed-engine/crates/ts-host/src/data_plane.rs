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

//! The data plane: the Python `HostDataPlane` (`engine/rust_host.py`),
//! driven from three threads.
//!
//! The forward thread runs every operation that issues or orders device
//! work or changes the data plane's state, one at a time in the order the
//! control thread queued them: a request is admitted before a plan names
//! it, and a round's plan is launched before the previous forward is
//! committed. It takes the GIL per operation and waits for the next one
//! without it.
//!
//! The completion thread receives each launched forward from the forward
//! thread in FIFO order, waits on its copy event (releasing the GIL while
//! waiting), and copies its landed results into an owned `ForwardResult`
//! under the control-plane dispatch guard. It publishes the completed
//! result and wakes the control thread without blocking the forward
//! thread's next launch or the control thread's event loop.
//!
//! The control thread runs the remaining lightweight queries itself (cache
//! acknowledgments and replay retirement polls) under a dispatch guard that
//! rejects device work, and consumes completed forwards without waiting on
//! device sync. The L3 tier's storage executor is the host's own (`ts-l3`),
//! outside the data plane.
//!
//! A rank whose Host tier is a shared L2 pool has only load-backs to
//! acknowledge, and the host's loader ran them: its cache acknowledgments
//! are the loader's finished loads, read without the GIL (`shared_l2.rs`).

use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex, MutexGuard,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyList, PyTuple},
};
use ts_control::eplb::{ExpertLoad, SlotMoves};
use ts_control::{
    event_loop::{DataPlane, DataPlaneError, Dispatch, DpRound, ResumeWatch, SpeculativeLanding},
    ingress::Admission,
    output::{ForwardResult, HistorySeeds, LogprobPlan, NgramWindows},
};
use ts_pd::LandedItems;
use ts_scheduler::{profile, CacheEvent, CacheEventKind, ExecutionPlan};
use ts_wire::{control::ProfileReq, ControlRequest, Wire};

use crate::{
    cache_events::CacheEvents,
    pd::Streams,
    shared_l2,
    signal_poller::{self, SignalPoller},
    LAUNCHER_FAILURE,
};

mod result_buffers;
mod resume_watch;

/// A forward the forward thread launched, by launch order.
pub type ForwardId = u64;

/// Batch geometry of a launched forward, used for profiler mode accounting
/// if its Python handle was dropped before profiling became active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ForwardShape {
    num_extends: usize,
    batch_size: usize,
}

/// Launch identity and batch geometry carried through the forward pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ForwardMeta {
    id: ForwardId,
    shape: ForwardShape,
}

/// A forward handed from `ts-forward` to `ts-complete`.
struct LaunchedForward {
    forward: ForwardMeta,
    launched: Py<PyAny>,
}

/// One round's plan and what its forward needs besides.
struct Execution {
    queued_at: Option<Instant>,
    plan: ExecutionPlan,
    forward: Option<ForwardMeta>,
    dp: Option<DpRound>,
    ngram: Option<NgramWindows>,
    grammar_advance: Option<Vec<bool>>,
    logprobs: Option<LogprobPlan>,
    history: Option<HistorySeeds>,
    retirement_id: Option<u64>,
}

/// EPD: one landed item as the data plane's `epd_publish` takes it: the
/// item's index, its slot or None, the first row received, how many, and the
/// image's rows.
type PyLandedItem = (usize, Option<usize>, i64, i64, i64);

/// EPD: an admitted request's items whose rows to rebuild, as the data
/// plane's `epd_rebuild` takes it: the request and its items' indices.
type PyRebuild = (String, Vec<usize>);

/// An operation for the forward thread.
enum Op {
    Admit(Vec<AdmitRow>),
    Execute(Box<Execution>),
    AttachGrammars(Vec<(String, u64, Vec<i32>)>),
    /// A committed forward, for the profiler's step count.
    Committed(Py<PyAny>),
    /// A committed forward whose Python handle was dropped on `ts-complete`
    /// before profiling became active; carries its batch geometry so
    /// `ts-forward` still accounts for its `ForwardMode`.
    CommittedMode(ForwardShape),
    /// Answers once everything queued before it ran.
    Barrier {
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    Release(Vec<String>, Option<u64>),
    Land {
        spec_candidates: Option<SpeculativeLanding>,
        cache_slot: Option<i32>,
    },
    IdleForward {
        dp: DpRound,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    /// A weight load's local prerequisites to check, as its msgpack
    /// control struct; changes nothing.
    CheckWeightUpdate {
        payload: Bytes,
        reply: mpsc::SyncSender<Result<(bool, String), String>>,
    },
    /// A weight operation or profile request, as its msgpack control struct.
    UpdateWeights {
        payload: Bytes,
        reply: mpsc::SyncSender<Result<(bool, String), String>>,
    },
    CommitWeightUpdate {
        success: bool,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    Profile {
        payload: Bytes,
        reply: mpsc::SyncSender<Result<(bool, String), String>>,
    },
    /// A forward reload, as its msgpack control struct.
    ReloadForward {
        payload: Bytes,
        reply: mpsc::SyncSender<Result<(bool, String), String>>,
    },
    /// Read-only preflight for an ordered release or resume on this rank.
    CheckMemoryTransition {
        tags: Vec<String>,
        release: bool,
        reply: mpsc::SyncSender<Result<(bool, String), String>>,
    },
    ReleaseMemory {
        tags: Vec<String>,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ResumeMemory {
        tags: Vec<String>,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    DescribeResumedPeerCache {
        version: String,
        reply: mpsc::SyncSender<Result<ts_control::peer::RegistrationGeometry, String>>,
    },
    FinishMemoryResume {
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    SnapshotExpertLoad {
        reply: mpsc::SyncSender<Result<ExpertLoad, String>>,
    },
    SetExpertRecording(bool),
    /// EPD: landed rows to copy out of their slots onto their items.
    EpdPublish(Vec<LandedItems>),
    /// EPD: an admitted request's shard rows to rebuild from the replica.
    EpdRebuild(Vec<PyRebuild>),
    ApplyExpertPlacement {
        layer_ids: Vec<usize>,
        rows: Vec<Vec<i32>>,
        moves: Vec<SlotMoves>,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
}

impl Op {
    /// The operation's profile span name.
    fn span_name(&self) -> &'static str {
        match self {
            Op::Admit(_) => "Op::Admit",
            Op::Execute(_) => "Op::Execute",
            Op::AttachGrammars(_) => "Op::AttachGrammars",
            Op::Committed(_) | Op::CommittedMode(_) => "Op::Committed",
            Op::Barrier { .. } => "Op::Barrier",
            Op::Release(..) => "Op::Release",
            Op::Land { .. } => "Op::Land",
            Op::IdleForward { .. } => "Op::IdleForward",
            Op::CheckWeightUpdate { .. } => "Op::CheckWeightUpdate",
            Op::UpdateWeights { .. } => "Op::UpdateWeights",
            Op::CommitWeightUpdate { .. } => "Op::CommitWeightUpdate",
            Op::Profile { .. } => "Op::Profile",
            Op::ReloadForward { .. } => "Op::ReloadForward",
            Op::CheckMemoryTransition { .. } => "Op::CheckMemoryTransition",
            Op::ReleaseMemory { .. } => "Op::ReleaseMemory",
            Op::ResumeMemory { .. } => "Op::ResumeMemory",
            Op::DescribeResumedPeerCache { .. } => "Op::DescribeResumedPeerCache",
            Op::FinishMemoryResume { .. } => "Op::FinishMemoryResume",
            Op::SnapshotExpertLoad { .. } => "Op::SnapshotExpertLoad",
            Op::SetExpertRecording(_) => "Op::SetExpertRecording",
            Op::EpdPublish(_) => "Op::EpdPublish",
            Op::EpdRebuild(_) => "Op::EpdRebuild",
            Op::ApplyExpertPlacement { .. } => "Op::ApplyExpertPlacement",
        }
    }
}

struct AdmitRow {
    rid: String,
    admission_id: u64,
    sampling_params: Bytes,
    stop_token_ids: Vec<i32>,
    token_limit: i64,
    multimodal: Option<Vec<Bytes>>,
    image_shm: Option<Arc<ts_control::image_shm::ImageClaim>>,
}

/// A forward whose host copies landed on the completion thread and awaits
/// commit on the control thread.
struct CompletedForward {
    result: ForwardResult,
    shape: ForwardShape,
    /// Kept alive only while the profiler needs `Op::Committed` on `ts-forward`;
    /// dropped directly on `ts-complete` while profiling is inactive.
    launched: Option<Py<PyAny>>,
}

/// What the threads share. The lock is a leaf: nobody takes the GIL while
/// holding it.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// Signalled when a forward completed, the completion thread exited, or
    /// the data plane failed.
    changed: Condvar,
    /// Whether the profiler needs per-commit `Op::Committed` notifications on
    /// `ts-forward` (active trace, pending `start_step`, or pending stage).
    /// Read lock-free on `ts-complete` and `ts-control`; updated on `ts-forward`.
    profiling_active: AtomicBool,
    /// Committed forwards whose `Op::Committed` wakeup was skipped while
    /// profiling was inactive, flushed into `Profiler.forward_ct` before the
    /// next `Op::Profile`.
    skipped_commits: AtomicU64,
}

#[derive(Default)]
struct State {
    /// The first failure on any thread; every later call reports it.
    failure: Option<String>,
    /// Completed forwards, until their commit on the control thread takes them.
    completed: HashMap<ForwardId, CompletedForward>,
    /// Set once the completion thread leaves its loop.
    completion_exited: bool,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn failure(&self) -> Option<String> {
        self.state().failure.clone()
    }

    /// Record a failure, unless an earlier one is recorded, and wake any
    /// thread waiting on completion or teardown.
    fn fail(&self, failure: String) {
        // The control thread can still be waiting on a collective.
        let launcher = LAUNCHER_FAILURE.get();
        let signal_error = launcher.and_then(|launcher| launcher.notify().err());
        let distinct = {
            let mut state = self.state();
            match &state.failure {
                Some(first) => first != &failure,
                None => {
                    state.failure = Some(failure.clone());
                    true
                }
            }
        };
        self.changed.notify_all();
        if let Some(error) = signal_error {
            crate::LauncherFailure::log_signal_error(error);
        }
        // Preserve the first failure for callers, but retain other diagnostics.
        // Log outside the state lock and only after notifying the launcher.
        if distinct {
            if let Some(launcher) = launcher {
                // Match the error's display when it reaches the host handler.
                launcher.report(DataPlaneError(failure));
            } else {
                tracing::error!("the data plane failed:\n{failure}");
            }
        }
    }

    fn record_completed(&self, forward: ForwardId, completed: CompletedForward) {
        self.state().completed.insert(forward, completed);
        self.changed.notify_all();
    }

    /// Wait up to `timeout` for `forward`'s results to land without consuming
    /// them.
    fn wait_for_completion(&self, forward: ForwardId, timeout: Duration) -> Result<bool, String> {
        let state = self.state();
        if let Some(failure) = &state.failure {
            return Err(failure.clone());
        }
        let ready = state.completed.contains_key(&forward);
        if ready || timeout.is_zero() {
            return Ok(ready);
        }
        let (state, _) = self
            .changed
            .wait_timeout_while(state, timeout, |state| {
                state.failure.is_none() && !state.completed.contains_key(&forward)
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &state.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(state.completed.contains_key(&forward)),
        }
    }

    /// Take a ready result without holding the state lock across a health probe.
    fn try_take_completed(&self, forward: ForwardId) -> Result<Option<CompletedForward>, String> {
        let mut state = self.state();
        if let Some(failure) = &state.failure {
            return Err(failure.clone());
        }
        Ok(state.completed.remove(&forward))
    }

    fn mark_completion_exited(&self) {
        self.state().completion_exited = true;
        self.changed.notify_all();
    }

    fn wait_for_completion_exit_or_failure(&self) {
        let state = self.state();
        let _guard = self
            .changed
            .wait_while(state, |state| {
                !state.completion_exited && state.failure.is_none()
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }

    fn profiling_active(&self) -> bool {
        self.profiling_active.load(Ordering::Acquire)
    }

    fn set_profiling_active(&self, active: bool) {
        self.profiling_active.store(active, Ordering::Release);
    }

    fn note_skipped_commit(&self) {
        self.skipped_commits.fetch_add(1, Ordering::Relaxed);
    }

    fn take_skipped_commits(&self) -> u64 {
        self.skipped_commits.swap(0, Ordering::AcqRel)
    }
}

/// Wake waiters if a panic kills a worker thread unexpectedly.
/// Closing the queues during teardown is an orderly exit.
struct ExitNotice {
    shared: Arc<Shared>,
    message: &'static str,
}

impl ExitNotice {
    fn new(shared: Arc<Shared>, message: &'static str) -> Self {
        Self { shared, message }
    }
}

impl Drop for ExitNotice {
    fn drop(&mut self) {
        if thread::panicking() {
            self.shared.fail(self.message.to_owned());
        }
    }
}

/// Always mark the completion thread exited on return or unwind so the
/// forward thread never blocks waiting for it during teardown.
struct CompletionExitedGuard(Arc<Shared>);

impl Drop for CompletionExitedGuard {
    fn drop(&mut self) {
        self.0.mark_completion_exited();
    }
}

/// The data plane: the forward thread, the completion thread, and the control
/// thread's lightweight queries.
pub struct PythonDataPlane {
    /// The Python `HostDataPlane`.
    plane: Py<PyAny>,
    resume_sampler: Option<(Duration, PathBuf)>,
    /// The rank's shared L2 handle: the loads of a rank that joined a pool
    /// are acknowledged from there.
    shared_l2_handle: Py<shared_l2::Handle>,
    /// The control thread's dispatch guard, entered while the plane serves.
    guard: Option<Py<PyAny>>,
    ops: Option<mpsc::Sender<Op>>,
    shared: Arc<Shared>,
    signal_poller: Arc<SignalPoller>,
    next_forward: ForwardId,
    cache_events: Option<CacheEvents>,
    replay_retirement: bool,
    thread: Option<thread::JoinHandle<()>>,
    completion_thread: Option<thread::JoinHandle<()>>,
}

impl PythonDataPlane {
    /// Start the forward and completion threads over a Python `HostDataPlane`,
    /// and enter the dispatch guard on the calling thread, the control thread,
    /// which must also drop the data plane. With PD, the forward thread stages
    /// each plan's remote stream with the transfer peer (`streams`).
    /// `shared_l2_handle` is the rank's, whether or not it joined a pool.
    /// `forward_lane`: whether each forward signals its completion for the
    /// forward stall check (`ts_control::event_loop::async_complete_eligible`).
    pub(crate) fn start(
        plane: Py<PyAny>,
        streams: Option<Arc<Streams>>,
        cache_events: Option<CacheEvents>,
        replay_retirement: bool,
        shared_l2_handle: Py<shared_l2::Handle>,
        forward_lane: bool,
    ) -> Result<Self, String> {
        let resume_timeout =
            resume_watch::resolve_timeout(std::env::var(resume_watch::TIMEOUT_ENV))?;
        // Python polls publish copy observations and Host overflow reports before ACKs.
        let cache_lanes = cache_events.is_none()
            && Python::attach(|py| {
                plane
                    .call_method0(py, "supports_cache_signals")
                    .and_then(|value| value.extract::<bool>(py))
                    .map_err(|error| describe(py, &error))
            })?;
        let signal_poller = Arc::new(SignalPoller::new(cache_lanes, forward_lane));
        let (guard, plane_control, plane_complete, resume_sampler, initial_profiling_active) =
            Python::attach(|py| {
                let handle = Py::new(py, signal_poller::Handle::new(signal_poller.clone()))
                    .map_err(|error| describe(py, &error))?;
                plane
                    .call_method1(py, "set_signal_poller", (handle,))
                    .map_err(|error| describe(py, &error))?;
                let initial_profiling_active = query_profiling_active(py, plane.bind(py))?;
                let guard = plane
                    .call_method0(py, "control_thread_guard")
                    .and_then(|guard| guard.call_method0(py, "__enter__").map(|_| guard))
                    .map_err(|error| describe(py, &error))?;
                // Resolve while Python is available. A stalled forward may hold the GIL.
                let resume_sampler = resume_timeout.map(|timeout| {
                    let executable = py
                        .import("sys")
                        .and_then(|sys| sys.getattr("executable"))
                        .and_then(|value| value.extract::<PathBuf>())
                        .ok();
                    (timeout, resume_watch::sampler(executable.as_deref()))
                });
                Ok::<_, String>((
                    guard,
                    plane.clone_ref(py),
                    plane.clone_ref(py),
                    resume_sampler,
                    initial_profiling_active,
                ))
            })?;
        let (ops, queue) = mpsc::channel();
        let (launched_forward_tx, launched_forward_rx) = mpsc::channel();
        let shared = Arc::new(Shared::default());
        shared.set_profiling_active(initial_profiling_active);
        let mut data_plane = Self {
            plane: plane_control,
            resume_sampler,
            shared_l2_handle,
            guard: Some(guard),
            ops: Some(ops),
            shared: shared.clone(),
            signal_poller: signal_poller.clone(),
            next_forward: 0,
            cache_events,
            replay_retirement,
            thread: None,
            completion_thread: None,
        };
        let completion_shared = shared.clone();
        let completion_thread = thread::Builder::new()
            .name("ts-complete".to_owned())
            .spawn(move || {
                let _exited = CompletionExitedGuard(completion_shared.clone());
                let _exit =
                    ExitNotice::new(completion_shared.clone(), "the completion thread panicked");
                Python::attach(|py| {
                    let plane = plane_complete.bind(py);
                    let guard = match plane.call_method0("enter_completion_thread") {
                        Ok(guard) => guard,
                        Err(error) => {
                            completion_shared.fail(describe(py, &error));
                            return;
                        }
                    };
                    completion_loop(py, plane, launched_forward_rx, &completion_shared);
                    if let Err(error) =
                        guard.call_method1("__exit__", (py.None(), py.None(), py.None()))
                    {
                        tracing::warn!(
                            "the completion thread's guard did not exit: {}",
                            describe(py, &error)
                        );
                    }
                })
            })
            .map_err(|error| format!("starting the completion thread: {error}"))?;
        data_plane.completion_thread = Some(completion_thread);
        let thread = thread::Builder::new()
            .name("ts-forward".to_owned())
            .spawn(move || {
                let _exit = ExitNotice::new(shared.clone(), "the forward thread panicked");
                Python::attach(|py| {
                    let plane = plane.bind(py);
                    if let Err(error) = plane.call_method0("enter_forward_thread") {
                        drop(launched_forward_tx);
                        shared.fail(describe(py, &error));
                        return;
                    }
                    forward_loop(
                        py,
                        plane,
                        queue,
                        launched_forward_tx,
                        &shared,
                        streams.as_deref(),
                        &signal_poller,
                    );
                })
            })
            .map_err(|error| format!("starting the forward thread: {error}"))?;
        data_plane.thread = Some(thread);
        Ok(data_plane)
    }

    fn failed(&self) -> Result<(), DataPlaneError> {
        match self.shared.failure() {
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

    /// Queue an operation the forward thread answers, and wait for the
    /// answer.
    fn ask<T>(
        &self,
        op: impl FnOnce(mpsc::SyncSender<Result<T, String>>) -> Op,
    ) -> Result<T, DataPlaneError> {
        let (reply, answer) = mpsc::sync_channel(1);
        self.queue(op(reply))?;
        match answer.recv() {
            Ok(answer) => answer.map_err(|failure| self.fail(failure)),
            Err(_) => {
                self.failed()?;
                Err(DataPlaneError("the forward thread exited".to_owned()))
            }
        }
    }

    /// Run a completion query on this, the control thread; its failure is
    /// the data plane's.
    fn query<T>(
        &self,
        call: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> Result<T, DataPlaneError> {
        self.failed()?;
        // The wait for the GIL, which the forward thread's Python holds.
        let acquiring = profile::span("DataPlane::acquire_gil");
        Python::attach(|py| {
            drop(acquiring);
            call(self.plane.bind(py)).map_err(|error| describe(py, &error))
        })
        .map_err(|failure| self.fail(failure))
    }

    fn fail(&self, failure: String) -> DataPlaneError {
        self.shared.fail(failure.clone());
        DataPlaneError(failure)
    }

    fn probe_device_health_if_stalled(&self, due: bool) -> Result<(), DataPlaneError> {
        if !due {
            return Ok(());
        }
        self.query(|plane| {
            plane.call_method0("check_device_health")?;
            Ok(())
        })
    }
}

/// A control struct as one msgpack frame.
fn control_payload<T: Wire>(value: &T) -> Result<Bytes, DataPlaneError> {
    let frames = ts_wire::encode_frames(value);
    let [payload] = <[Bytes; 1]>::try_from(frames).map_err(|frames| {
        DataPlaneError(format!(
            "a control operation encodes to {} frames",
            frames.len()
        ))
    })?;
    Ok(payload)
}

impl DataPlane for PythonDataPlane {
    type Pending = ForwardId;

    fn admit(&mut self, requests: &[Admission]) -> Result<(), DataPlaneError> {
        let _span = profile::span("DataPlane::admit");
        let mut rows = Vec::with_capacity(requests.len());
        for request in requests {
            let frames = ts_wire::encode_frames(&request.sampling_params);
            let [sampling_params] = <[Bytes; 1]>::try_from(frames).map_err(|frames| {
                DataPlaneError(format!(
                    "the sampling parameters of {} encode to {} frames",
                    request.rid,
                    frames.len()
                ))
            })?;
            let stop = request.state.stop_criteria();
            rows.push(AdmitRow {
                rid: request.rid.clone(),
                admission_id: request.state.admission,
                sampling_params,
                stop_token_ids: stop.stop_token_ids,
                token_limit: stop.token_limit,
                multimodal: request.multimodal.clone(),
                image_shm: request.image_shm.clone(),
            });
        }
        self.queue(Op::Admit(rows))
    }

    fn execute(
        &mut self,
        plan: ExecutionPlan,
        dispatch: &Dispatch<'_>,
    ) -> Result<Option<ForwardId>, DataPlaneError> {
        let _span = profile::span("DataPlane::execute");
        // The forward thread launches a forward exactly when the plan has a
        // batch and the rank does not idle, by the same rule the loop chose
        // `forward` with.
        let forward = dispatch.forward.map(|batch| {
            self.next_forward += 1;
            ForwardMeta {
                id: self.next_forward,
                shape: ForwardShape {
                    num_extends: batch.num_extends,
                    batch_size: batch.request_ids.len(),
                },
            }
        });
        let forward_id = forward.map(|meta| meta.id);
        let idle_forward = dispatch.dp.is_some_and(|dp| dp.idle_forward);
        self.queue(Op::Execute(Box::new(Execution {
            queued_at: tracing::enabled!(tracing::Level::DEBUG).then(Instant::now),
            plan,
            forward,
            dp: dispatch.dp.cloned(),
            ngram: dispatch.ngram.cloned(),
            grammar_advance: dispatch.grammar_advance.map(<[bool]>::to_vec),
            logprobs: dispatch.logprobs.cloned(),
            history: dispatch.history.cloned(),
            retirement_id: dispatch.retirement_id,
        })))?;
        if idle_forward {
            // An idle forward leaves nothing to commit, so no later call
            // would wait for it; the round does. A rank with nothing of its
            // own then cannot run ahead of its device.
            self.ask(|reply| Op::Barrier { reply })?;
        }
        Ok(forward_id)
    }

    fn wait_for_completion(
        &self,
        forward: &ForwardId,
        timeout: Duration,
    ) -> Result<bool, DataPlaneError> {
        let ready = self
            .shared
            .wait_for_completion(*forward, timeout)
            .map_err(DataPlaneError)?;
        if !ready {
            self.probe_device_health_if_stalled(
                self.signal_poller.take_forward_health_probe_due(*forward),
            )?;
        }
        Ok(ready)
    }

    fn supports_async_complete(&self) -> bool {
        self.signal_poller.is_active()
    }

    fn is_complete_ready(&self, pending: &ForwardId) -> Result<bool, DataPlaneError> {
        self.wait_for_completion(pending, Duration::ZERO)
    }

    fn complete(&mut self, forward: ForwardId) -> Result<ForwardResult, DataPlaneError> {
        let _span = profile::span("DataPlane::complete");
        let CompletedForward {
            result,
            shape,
            launched,
        } = loop {
            if let Some(completed) = self
                .shared
                .try_take_completed(forward)
                .map_err(DataPlaneError)?
            {
                break completed;
            }
            // A slower replica member can enter commit before its result lands.
            // Wake on completion or failure, and periodically check for device faults.
            self.wait_for_completion(&forward, self.signal_poller.health_probe_interval())?;
        };
        self.signal_poller.remove_forward(forward);
        match launched {
            Some(launched) if self.shared.profiling_active() => {
                // The profiler counts committed forwards, on the thread it traces.
                self.queue(Op::Committed(launched))?;
            }
            Some(launched) => {
                // Profiling stopped between completion and commit: drop the
                // handle without waking `ts-forward`.
                self.shared.note_skipped_commit();
                Python::attach(|_| drop(launched));
            }
            None if self.shared.profiling_active() => {
                // Profiling started after `ts-complete` already dropped
                // `launched`; preserve exact profiler step and stage accounting.
                self.queue(Op::CommittedMode(shape))?;
            }
            None => {
                self.shared.note_skipped_commit();
            }
        }
        Ok(result)
    }

    fn poll_cache_events(&mut self) -> Result<Vec<CacheEvent>, DataPlaneError> {
        let _span = profile::span("DataPlane::poll_cache_events");
        // A rank that joined a shared L2 pool has no cache op to acknowledge
        // but its load-backs, which the host's loader ran: what the loader
        // finished is the answer, and Python is not asked.
        if let Some(loads) = self.shared_l2_handle.get().loads() {
            self.failed()?;
            let finished = loads.poll().map_err(|error| self.fail(error.0))?;
            return Ok(finished
                .into_iter()
                .map(|op_id| CacheEvent {
                    kind: CacheEventKind::LoadBackDone,
                    op_id,
                })
                .collect());
        }
        // The cache lanes: the ACKs' host signal words, read without the GIL.
        if self.signal_poller.cache_lanes_active() {
            self.failed()?;
            let events = self.signal_poller.poll_cache_events();
            self.probe_device_health_if_stalled(self.signal_poller.take_cache_health_probe_due())?;
            return Ok(events);
        }
        let polled: Vec<(String, u32)> = self.query(|plane| {
            let events = plane.call_method0("poll_cache_events")?.extract()?;
            if let Some(observations) = &self.cache_events {
                observations.poll(plane);
            }
            Ok(events)
        })?;
        polled
            .into_iter()
            .map(|(kind, op_id)| {
                let kind = match kind.as_str() {
                    "WriteBackDoneEvent" => CacheEventKind::WriteBackDone,
                    "LoadBackDoneEvent" => CacheEventKind::LoadBackDone,
                    "SnapshotDoneEvent" => CacheEventKind::SnapshotDone,
                    "RestoreDoneEvent" => CacheEventKind::RestoreDone,
                    "StateCommitDoneEvent" => CacheEventKind::StateCommitDone,
                    _ => return Err(self.fail(format!("unknown cache event {kind}"))),
                };
                Ok(CacheEvent { kind, op_id })
            })
            .collect()
    }

    fn replay_retirement_enabled(&self) -> bool {
        self.replay_retirement
    }

    fn poll_replay_retirement(&mut self) -> Result<u64, DataPlaneError> {
        if self.signal_poller.is_active() {
            self.failed()?;
            let completed = self.signal_poller.poll_replay_retirement();
            self.probe_device_health_if_stalled(self.signal_poller.take_replay_health_probe_due())?;
            return Ok(completed);
        }
        self.query(|plane| plane.call_method0("poll_replay_retirement")?.extract())
    }

    fn release(
        &mut self,
        rids: &[String],
        retirement_id: Option<u64>,
    ) -> Result<(), DataPlaneError> {
        self.queue(Op::Release(rids.to_vec(), retirement_id))
    }

    fn land(
        &mut self,
        spec_candidates: Option<SpeculativeLanding>,
        cache_slot: Option<i32>,
    ) -> Result<(), DataPlaneError> {
        self.queue(Op::Land {
            spec_candidates,
            cache_slot,
        })
    }

    fn idle_forward(&mut self, dp: &DpRound) -> Result<(), DataPlaneError> {
        let _span = profile::span("DataPlane::idle_forward");
        let dp = dp.clone();
        self.ask(|reply| Op::IdleForward { dp, reply })
    }

    fn check_weight_update(
        &mut self,
        op: &ControlRequest,
    ) -> Result<(bool, String), DataPlaneError> {
        let payload = control_payload(op)?;
        self.ask(|reply| Op::CheckWeightUpdate { payload, reply })
    }

    fn update_weights(&mut self, op: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        let payload = control_payload(op)?;
        self.ask(|reply| Op::UpdateWeights { payload, reply })
    }

    fn commit_weight_update(&mut self, success: bool) -> Result<(), DataPlaneError> {
        self.ask(|reply| Op::CommitWeightUpdate { success, reply })
    }

    fn profile(&mut self, request: &ProfileReq) -> Result<(bool, String), DataPlaneError> {
        let payload = control_payload(&ControlRequest::Profile(request.clone()))?;
        self.ask(|reply| Op::Profile { payload, reply })
    }

    fn reload_forward(&mut self, op: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        let payload = control_payload(op)?;
        self.ask(|reply| Op::ReloadForward { payload, reply })
    }

    fn check_memory_transition(
        &mut self,
        tags: &[String],
        release: bool,
    ) -> Result<(bool, String), DataPlaneError> {
        let tags = tags.to_vec();
        self.ask(|reply| Op::CheckMemoryTransition {
            tags,
            release,
            reply,
        })
    }

    fn release_memory(&mut self, tags: &[String]) -> Result<(), DataPlaneError> {
        let tags = tags.to_vec();
        self.ask(|reply| Op::ReleaseMemory { tags, reply })
    }

    fn watch_memory_resume(&self, rank: usize) -> Option<ResumeWatch> {
        let (timeout, sampler) = self.resume_sampler.as_ref()?;
        resume_watch::start(rank, sampler.clone(), *timeout)
    }

    fn resume_memory(&mut self, tags: &[String]) -> Result<(), DataPlaneError> {
        let tags = tags.to_vec();
        self.ask(|reply| Op::ResumeMemory { tags, reply })
    }

    fn describe_resumed_peer_cache(
        &mut self,
        weight_version: &str,
    ) -> Result<ts_control::peer::RegistrationGeometry, DataPlaneError> {
        self.ask(|reply| Op::DescribeResumedPeerCache {
            version: weight_version.to_owned(),
            reply,
        })
    }

    fn finish_memory_resume(&mut self) -> Result<(), DataPlaneError> {
        self.ask(|reply| Op::FinishMemoryResume { reply })
    }

    fn attach_grammars(
        &mut self,
        grammars: &[(String, u64, Vec<i32>)],
    ) -> Result<(), DataPlaneError> {
        self.queue(Op::AttachGrammars(grammars.to_vec()))
    }

    fn epd_reserve(&mut self, admission: u64, rows: &[i64]) -> Result<bool, DataPlaneError> {
        self.query(|plane| {
            plane
                .call_method1("epd_reserve", (admission, rows.to_vec()))?
                .extract()
        })
    }

    fn epd_rollback(&mut self, admission: u64) -> Result<(), DataPlaneError> {
        self.query(|plane| plane.call_method1("epd_rollback", (admission,)).map(|_| ()))
    }

    fn epd_publish(&mut self, landed: &[LandedItems]) -> Result<(), DataPlaneError> {
        self.queue(Op::EpdPublish(landed.to_vec()))
    }

    fn epd_rebuild(&mut self, requests: &[(String, Vec<usize>)]) -> Result<(), DataPlaneError> {
        self.queue(Op::EpdRebuild(requests.to_vec()))
    }

    /// A completion query: the copies' events, read on this thread.
    fn epd_released(&mut self) -> Result<Vec<usize>, DataPlaneError> {
        if self.signal_poller.is_active() {
            self.failed()?;
            let slots = self.signal_poller.poll_epd_released();
            self.probe_device_health_if_stalled(self.signal_poller.take_epd_health_probe_due())?;
            return Ok(slots);
        }
        self.query(|plane| {
            plane
                .call_method0("epd_released")
                .and_then(|slots| slots.extract())
        })
    }

    fn snapshot_expert_load(&mut self) -> Result<ExpertLoad, DataPlaneError> {
        self.ask(|reply| Op::SnapshotExpertLoad { reply })
    }

    fn set_expert_recording(&mut self, enabled: bool) -> Result<(), DataPlaneError> {
        self.queue(Op::SetExpertRecording(enabled))
    }

    fn apply_expert_placement(
        &mut self,
        layer_ids: &[usize],
        rows: &[Vec<i32>],
        moves: &[SlotMoves],
    ) -> Result<(), DataPlaneError> {
        let (layer_ids, rows, moves) = (layer_ids.to_vec(), rows.to_vec(), moves.to_vec());
        self.ask(|reply| Op::ApplyExpertPlacement {
            layer_ids,
            rows,
            moves,
            reply,
        })
    }
}

impl Drop for PythonDataPlane {
    fn drop(&mut self) {
        // Closing the queue ends the forward thread once it ran what is
        // queued; the forward thread closes the completion queue and waits
        // for the completion thread before shutting the model down.
        self.ops.take();
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                tracing::error!("the forward thread panicked");
            }
        }
        if let Some(thread) = self.completion_thread.take() {
            if thread.join().is_err() {
                tracing::error!("the completion thread panicked");
            }
        }
        let guard = self.guard.take();
        let completed = std::mem::take(&mut self.shared.state().completed);
        Python::attach(|py| {
            if let Some(guard) = guard {
                if let Err(error) =
                    guard.call_method1(py, "__exit__", (py.None(), py.None(), py.None()))
                {
                    tracing::warn!(
                        "the control thread's guard did not exit: {}",
                        describe(py, &error)
                    );
                }
            }
            // Forwards completed but never committed.
            drop(completed);
        });
    }
}

/// A Python exception with its traceback, for the log.
pub fn describe(py: Python<'_>, error: &PyErr) -> String {
    let formatted = py
        .import("traceback")
        .and_then(|traceback| {
            traceback.call_method1(
                "format_exception",
                (error.get_type(py), error.value(py), error.traceback(py)),
            )
        })
        .and_then(|lines| lines.extract::<Vec<String>>());
    match formatted {
        Ok(lines) => lines.concat(),
        Err(_) => error.to_string(),
    }
}

fn query_profiling_active(py: Python<'_>, plane: &Bound<'_, PyAny>) -> Result<bool, String> {
    plane
        .call_method0("profiler_active")
        .and_then(|value| value.extract::<bool>())
        .map_err(|error| describe(py, &error))
}

fn sync_profiling_active(
    py: Python<'_>,
    plane: &Bound<'_, PyAny>,
    shared: &Shared,
) -> Result<(), String> {
    shared.set_profiling_active(query_profiling_active(py, plane)?);
    Ok(())
}

fn completion_loop(
    py: Python<'_>,
    plane: &Bound<'_, PyAny>,
    mut queue: mpsc::Receiver<LaunchedForward>,
    shared: &Shared,
) {
    loop {
        // Wait without the GIL: the forward and control threads need it.
        let (returned, item, received_ns) = py.detach(move || {
            let item = queue.recv();
            (queue, item, profile::recording().then(profile::now_ns))
        });
        queue = returned;
        if let Some(received_ns) = received_ns {
            profile::record(
                profile::HOST,
                "completion_loop::acquire_gil".into(),
                received_ns,
                profile::now_ns(),
            );
        }
        let Ok(LaunchedForward { forward, launched }) = item else {
            return;
        };
        if shared.failure().is_some() {
            continue;
        }
        let _span = profile::span("completion_loop::complete");
        match complete(plane, &launched) {
            Ok(result) => {
                let launched = if shared.profiling_active() {
                    Some(launched)
                } else {
                    // Profiling is inactive: drop the Python handle while this
                    // thread already holds the GIL so neither `ts-control` nor
                    // `ts-forward` takes a wakeup or GIL turn for it.
                    drop(launched);
                    None
                };
                shared.record_completed(
                    forward.id,
                    CompletedForward {
                        result,
                        shape: forward.shape,
                        launched,
                    },
                );
            }
            Err(error) => {
                let failure = describe(py, &error);
                drop(launched);
                shared.fail(failure);
            }
        }
    }
}

fn forward_loop(
    py: Python<'_>,
    plane: &Bound<'_, PyAny>,
    mut queue: mpsc::Receiver<Op>,
    launched_forward_tx: mpsc::Sender<LaunchedForward>,
    shared: &Shared,
    streams: Option<&Streams>,
    signal_poller: &SignalPoller,
) {
    loop {
        // Wait without the GIL: the control, completion, and transfer peer's
        // threads need it.
        let (returned, op, received_ns) = py.detach(move || {
            let op = queue.recv();
            (queue, op, profile::recording().then(profile::now_ns))
        });
        queue = returned;
        if let Some(received_ns) = received_ns {
            // The wait for the GIL, which the control and completion threads
            // hold during their Python calls.
            profile::record(
                profile::HOST,
                "forward_loop::acquire_gil".into(),
                received_ns,
                profile::now_ns(),
            );
        }
        let Ok(op) = op else {
            // Close the completion queue first so the completion thread drains
            // any already-launched forward before the model shuts down. Release
            // the GIL while waiting so the completion thread can finish and
            // exit its guard without deadlocking.
            drop(launched_forward_tx);
            py.detach(|| shared.wait_for_completion_exit_or_failure());
            if shared.failure().is_none() {
                if let Err(error) = plane.call_method0("exit_forward_thread") {
                    let error = describe(py, &error);
                    tracing::error!("the forward thread could not finish:\n{error}");
                }
            }
            return;
        };
        if let Some(failure) = shared.failure() {
            // Nothing runs after a failure; a waiting caller learns of it.
            match op {
                Op::Barrier { reply }
                | Op::IdleForward { reply, .. }
                | Op::CommitWeightUpdate { reply, .. }
                | Op::ReleaseMemory { reply, .. }
                | Op::ResumeMemory { reply, .. }
                | Op::FinishMemoryResume { reply }
                | Op::ApplyExpertPlacement { reply, .. } => {
                    let _ = reply.send(Err(failure));
                }
                Op::CheckWeightUpdate { reply, .. }
                | Op::CheckMemoryTransition { reply, .. }
                | Op::UpdateWeights { reply, .. }
                | Op::Profile { reply, .. }
                | Op::ReloadForward { reply, .. } => {
                    let _ = reply.send(Err(failure));
                }
                Op::DescribeResumedPeerCache { reply, .. } => {
                    let _ = reply.send(Err(failure));
                }
                Op::SnapshotExpertLoad { reply } => {
                    let _ = reply.send(Err(failure));
                }
                Op::SetExpertRecording(_)
                | Op::Admit(_)
                | Op::Execute(_)
                | Op::Committed(_)
                | Op::CommittedMode(_)
                | Op::Release(..)
                | Op::Land { .. }
                | Op::EpdPublish(_)
                | Op::EpdRebuild(_)
                | Op::AttachGrammars(_) => {}
            }
            continue;
        }
        let _span = profile::span(op.span_name());
        if let Err(error) = run(
            py,
            plane,
            op,
            &launched_forward_tx,
            shared,
            streams,
            signal_poller,
        ) {
            shared.fail(error);
        }
    }
}

fn token_id_bytes<'py>(py: Python<'py>, ids: &[i32]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, std::mem::size_of_val(ids), |buf| {
        for (dst, id) in buf.chunks_exact_mut(4).zip(ids) {
            dst.copy_from_slice(&id.to_le_bytes());
        }
        Ok(())
    })
}

/// Run one operation; a failure ends the data plane.
fn run(
    py: Python<'_>,
    plane: &Bound<'_, PyAny>,
    op: Op,
    launched_forward_tx: &mpsc::Sender<LaunchedForward>,
    shared: &Shared,
    streams: Option<&Streams>,
    signal_poller: &SignalPoller,
) -> Result<(), String> {
    let python = |error: PyErr| describe(py, &error);
    match op {
        Op::Admit(rows) => {
            let mut claims = Vec::new();
            let rows = rows
                .into_iter()
                .map(|row| {
                    if let Some(claim) = row.image_shm {
                        claims.push(claim);
                    }
                    PyTuple::new(
                        py,
                        [
                            row.rid.into_pyobject(py)?.into_any(),
                            row.admission_id.into_pyobject(py)?.into_any(),
                            PyBytes::new(py, &row.sampling_params).into_any(),
                            PyList::new(py, row.stop_token_ids)?.into_any(),
                            row.token_limit.into_pyobject(py)?.into_any(),
                            match &row.multimodal {
                                Some(frames) => PyList::new(
                                    py,
                                    frames.iter().map(|frame| PyBytes::new(py, frame)),
                                )?
                                .into_any(),
                                None => py.None().into_bound(py),
                            },
                        ],
                    )
                })
                .collect::<PyResult<Vec<_>>>()
                .map_err(python)?;
            plane.call_method1("admit", (rows,)).map_err(python)?;
            for claim in claims {
                claim.attached();
            }
        }
        Op::Execute(execution) => {
            let Execution {
                queued_at,
                plan,
                forward,
                dp,
                ngram,
                grammar_advance,
                logprobs,
                history,
                retirement_id,
            } = *execution;
            if let Some(queued_at) = queued_at {
                let batches = plan.forward_batches();
                let forward_rids: Vec<_> = batches
                    .iter()
                    .flat_map(|batch| batch.request_ids.iter())
                    .collect();
                tracing::debug!(
                    queue_ms = queued_at.elapsed().as_secs_f64() * 1000.0,
                    forward_rids = ?forward_rids,
                    remote_prefill_rids = ?plan.remote_prefill().map(|batch| batch.request_ids),
                    "event=ts_data_plane_execute_started"
                );
            }
            // Stage the plan's device-ordered PD work without holding the GIL.
            let plan = if let Some(streams) = streams {
                let has_forward = forward.is_some();
                let (plan, result) = py.detach(move || {
                    let result = streams.before_execute(&plan, has_forward);
                    (plan, result)
                });
                result?;
                plan
            } else {
                plan
            };
            let plan = plan.into_python(py).map_err(python)?;
            // `(prompt rows (row starts, counts, positions, top k, token id
            // counts, token ids as little-endian i32 bytes) or None, sampled
            // top k)`, None for a plan without a batch.
            let logprobs = if let Some(plan) = logprobs {
                let input = if let Some(input) = plan.input {
                    Some((
                        input.row_starts,
                        input.counts,
                        input.position_starts,
                        input.top_k,
                        input.token_id_counts,
                        token_id_bytes(py, &input.token_ids).map_err(python)?,
                    ))
                } else {
                    None
                };
                Some((input, plan.sampled_top_k))
            } else {
                None
            };
            let ngram = ngram.map(|windows| (windows.tokens, windows.positions));
            let dp = dp.map(|dp| {
                (
                    dp.num_tokens,
                    dp.batch_sizes,
                    dp.num_extends,
                    dp.prompt_logprob_ranks,
                    dp.idle_forward,
                )
            });
            let history = history.map(|seeds| (seeds.slots, seeds.prefix_lengths, seeds.tokens));
            let launched = if let Some(retirement_id) = retirement_id {
                plane.call_method1(
                    "execute",
                    (
                        plan,
                        dp,
                        ngram,
                        grammar_advance,
                        logprobs,
                        history,
                        retirement_id,
                    ),
                )
            } else {
                plane.call_method1(
                    "execute",
                    (plan, dp, ngram, grammar_advance, logprobs, history),
                )
            }
            .map_err(python)?;
            if let Some(streams) = streams {
                py.detach(|| streams.after_execute())?;
            }
            match (forward, launched.is_none()) {
                (Some(forward), false) => {
                    signal_poller.bind_forward(forward.id);
                    launched_forward_tx
                        .send(LaunchedForward {
                            forward,
                            launched: launched.unbind(),
                        })
                        .map_err(|_| "the completion thread exited".to_owned())?;
                }
                (None, true) => {}
                (Some(_), true) => {
                    return Err("the plan's batch ran no forward".to_owned());
                }
                (None, false) => {
                    return Err("a plan without a batch ran a forward".to_owned());
                }
            }
        }
        Op::Committed(launched) => {
            plane
                .call_method1("note_committed", (launched,))
                .map_err(python)?;
            sync_profiling_active(py, plane, shared)?;
        }
        Op::CommittedMode(shape) => {
            plane
                .call_method1("note_committed_mode", (shape.num_extends, shape.batch_size))
                .map_err(python)?;
            sync_profiling_active(py, plane, shared)?;
        }
        Op::Barrier { reply } => {
            answer(reply, Ok(()))?;
        }
        Op::Release(rids, retirement_id) => {
            if let Some(retirement_id) = retirement_id {
                plane.call_method1("release", (rids, retirement_id))
            } else {
                plane.call_method1("release", (rids,))
            }
            .map_err(python)?;
        }
        Op::Land {
            spec_candidates,
            cache_slot,
        } => {
            let spec_candidates = spec_candidates
                .map(|(slot, ids, probs)| (slot, ids, probs.map(|p| PyBytes::new(plane.py(), &p))));
            plane
                .call_method1("land", (spec_candidates, cache_slot))
                .map_err(python)?;
        }
        Op::IdleForward { dp, reply } => {
            let ran = plane
                .call_method1(
                    "idle_forward",
                    ((
                        dp.num_tokens,
                        dp.batch_sizes,
                        dp.num_extends,
                        dp.prompt_logprob_ranks,
                    ),),
                )
                .map(drop)
                .map_err(python);
            answer(reply, ran)?;
        }
        Op::CheckWeightUpdate { payload, reply } => {
            let done = plane
                .call_method1("check_weight_update", (PyBytes::new(py, &payload),))
                .and_then(|result| result.extract())
                .map_err(python);
            answer(reply, done)?;
        }
        Op::UpdateWeights { payload, reply } => {
            let done = plane
                .call_method1("update_weights", (PyBytes::new(py, &payload),))
                .and_then(|result| result.extract())
                .map_err(python);
            answer(reply, done)?;
        }
        Op::CommitWeightUpdate { success, reply } => {
            let done = plane
                .call_method1("commit_weight_update", (success,))
                .map(drop)
                .map_err(python);
            answer(reply, done)?;
        }
        Op::Profile { payload, reply } => {
            let skipped = shared.take_skipped_commits();
            if skipped > 0 {
                if let Err(error) = plane
                    .call_method1("advance_profiler_steps", (skipped,))
                    .map_err(python)
                {
                    return answer(reply, Err(error));
                }
            }
            let done = plane
                .call_method1("profile", (PyBytes::new(py, &payload),))
                .and_then(|result| result.extract())
                .map_err(python)
                .and_then(|done| {
                    sync_profiling_active(py, plane, shared)?;
                    Ok(done)
                });
            answer(reply, done)?;
        }
        Op::ReloadForward { payload, reply } => {
            let done = plane
                .call_method1("reload_forward", (PyBytes::new(py, &payload),))
                .and_then(|result| result.extract())
                .map_err(python);
            answer(reply, done)?;
        }
        Op::CheckMemoryTransition {
            tags,
            release,
            reply,
        } => {
            let done = plane
                .call_method1("check_memory_transition", (tags, release))
                .and_then(|result| result.extract())
                .map_err(python);
            answer(reply, done)?;
        }
        Op::ReleaseMemory { tags, reply } => {
            let done = plane
                .call_method1("release_memory", (tags,))
                .map(drop)
                .map_err(python);
            answer(reply, done)?;
        }
        Op::ResumeMemory { tags, reply } => {
            let done = plane
                .call_method1("resume_memory", (tags,))
                .map(drop)
                .map_err(python);
            answer(reply, done)?;
        }
        Op::DescribeResumedPeerCache { version, reply } => {
            let geometry = plane
                .call_method1("describe_resumed_peer_cache", (version,))
                .and_then(|geometry| crate::peer::registration_geometry(&geometry))
                .map_err(python);
            let _ = reply.send(geometry);
        }
        Op::FinishMemoryResume { reply } => {
            let done = plane
                .call_method0("finish_memory_resume")
                .map(drop)
                .map_err(python);
            answer(reply, done)?;
        }
        Op::AttachGrammars(grammars) => {
            plane
                .call_method1("attach_grammars", (grammars,))
                .map_err(python)?;
        }
        Op::EpdPublish(landed) => {
            let py = plane.py();
            let payloads = landed
                .iter()
                .any(|request| request.items.iter().any(|item| item.rvq_bytes.is_some()))
                .then(|| {
                    landed
                        .iter()
                        .map(|request| {
                            request
                                .items
                                .iter()
                                .map(|item| {
                                    item.rvq_bytes.as_ref().map(|bytes| PyBytes::new(py, bytes))
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                });
            let landed: Vec<(String, Vec<PyLandedItem>)> = landed
                .into_iter()
                .map(|request| {
                    let items = request
                        .items
                        .into_iter()
                        .map(|item| {
                            (
                                item.index,
                                item.slot,
                                item.row_start,
                                item.row_count,
                                item.rows,
                            )
                        })
                        .collect();
                    (request.rid, items)
                })
                .collect();
            match payloads {
                Some(payloads) => plane.call_method1("epd_publish", (landed, payloads)),
                None => plane.call_method1("epd_publish", (landed,)),
            }
            .map_err(python)?;
        }
        Op::SetExpertRecording(enabled) => {
            plane
                .call_method1("set_expert_recording", (enabled,))
                .map_err(python)?;
        }
        Op::EpdRebuild(requests) => {
            plane
                .call_method1("epd_rebuild", (requests,))
                .map_err(python)?;
        }
        Op::SnapshotExpertLoad { reply } => {
            let done = plane
                .call_method0("snapshot_expert_load")
                .and_then(|load| load.extract())
                .map_err(python);
            answer(reply, done)?;
        }
        Op::ApplyExpertPlacement {
            layer_ids,
            rows,
            moves,
            reply,
        } => {
            // Each layer's moves as (recv, send, local_copy, free_rider).
            type Pairs = Vec<(usize, usize)>;
            let moves: Vec<(Pairs, Pairs, Pairs, Pairs)> = moves
                .into_iter()
                .map(|m| (m.recv, m.send, m.local_copy, m.free_rider))
                .collect();
            let done = plane
                .call_method1("apply_expert_placement", (layer_ids, rows, moves))
                .map(drop)
                .map_err(python);
            answer(reply, done)?;
        }
    }
    Ok(())
}

/// Send an answer; a failure is also the forward thread's own.
fn answer<T>(
    reply: mpsc::SyncSender<Result<T, String>>,
    answer: Result<T, String>,
) -> Result<(), String> {
    let failure = answer.as_ref().err().cloned();
    // The control thread may be gone; the failure is recorded anyway.
    let _ = reply.send(answer);
    match failure {
        Some(failure) => Err(failure),
        None => Ok(()),
    }
}

type TopLogprobBuffers = (Py<PyAny>, Py<PyAny>);

type Completed = (
    Py<PyAny>,
    Py<PyAny>,
    Option<Py<PyAny>>,
    Option<Py<PyAny>>,
    Option<Vec<Vec<i32>>>,
    Option<(u64, f64)>,
    Option<Vec<i32>>,
    Option<(
        Option<Py<PyAny>>,
        Option<TopLogprobBuffers>,
        Option<TopLogprobBuffers>,
        Option<TopLogprobBuffers>,
        Option<Py<PyAny>>,
    )>,
    Option<Py<PyAny>>,
    Option<Py<PyAny>>,
    Option<BTreeMap<usize, Py<PyBytes>>>,
);

/// A launched forward's results, once they landed.
fn complete(plane: &Bound<'_, PyAny>, launched: &Py<PyAny>) -> PyResult<ForwardResult> {
    let (
        output_tokens,
        output_lengths,
        output_logprobs,
        nan_flags,
        next_input_ids,
        serving_compiles,
        grammar_terminated_at,
        logprobs,
        output_token_cumulative_probs,
        request_ends,
        draft_bootstrap_rows,
    ): Completed = plane.call_method1("complete", (launched,))?.extract()?;
    let (
        input_token_logprobs,
        input_top_logprobs,
        output_top_logprobs,
        full_vocab_topk,
        input_token_ids_logprobs,
    ) = logprobs.unwrap_or_default();
    let py = plane.py();
    let ints = |value: Py<PyAny>| result_buffers::i32_vector(value.bind(py));
    let floats = |value: Py<PyAny>| result_buffers::float_vector(value.bind(py));
    let top = |(values, ids): TopLogprobBuffers| {
        result_buffers::top_logprobs(values.bind(py), ids.bind(py))
    };
    Ok(ForwardResult {
        output_tokens: ints(output_tokens)?,
        output_lengths: ints(output_lengths)?,
        output_logprobs: output_logprobs.map(floats).transpose()?,
        output_token_cumulative_probs: output_token_cumulative_probs.map(floats).transpose()?,
        nan_flags: nan_flags.map(ints).transpose()?,
        request_ends: request_ends.map(ints).transpose()?,
        next_input_ids,
        draft_bootstrap_rows: draft_bootstrap_rows
            .unwrap_or_default()
            .into_iter()
            .map(|(row, probs)| (row, Bytes::copy_from_slice(probs.bind(py).as_bytes())))
            .collect(),
        serving_compiles,
        grammar_terminated_at,
        input_token_logprobs: input_token_logprobs.map(floats).transpose()?,
        input_top_logprobs: input_top_logprobs.map(top).transpose()?,
        input_token_ids_logprobs: input_token_ids_logprobs.map(floats).transpose()?,
        output_top_logprobs: output_top_logprobs.map(top).transpose()?,
        full_vocab_topk: full_vocab_topk
            .map(|(values, rows)| result_buffers::full_vocab_topk(values.bind(py), rows.bind(py)))
            .transpose()?,
    })
}

#[cfg(test)]
#[path = "tests/data_plane.rs"]
pub(crate) mod tests;
