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

//! The two-thread contract, against a Python stand-in for `HostDataPlane`
//! that records which thread made each call.

use std::{
    ffi::CString,
    sync::{Mutex, Once},
    time::Duration,
};

use crate::disk_settings;
use pyo3::{
    exceptions::{PyModuleNotFoundError, PyRuntimeError, PyValueError},
    types::{PyDict, PyModule},
};
use ts_scheduler::{ForwardBatchView, Scheduler};

use super::*;

#[path = "data_plane/cpu_benchmark.rs"]
mod cpu_benchmark;
#[path = "data_plane/pd_notice.rs"]
mod pd_notice;
#[path = "data_plane/result_buffers.rs"]
mod result_buffers;
// The control crate's owner for tests, which says what a test scripts.
#[allow(dead_code)]
#[path = "../../../ts-control/src/shared_l2/testing/owner.rs"]
mod shared_l2_owner;

/// Start the interpreter once per test process, with the scheduler
/// module loaded and the repository's `tokenspeed_scheduler` package
/// importable.
pub(crate) fn interpreter() {
    static START: Once = Once::new();
    START.call_once(|| {
        // The test binary is not in a Python prefix; point at the one the
        // crate was built against.
        std::env::set_var("PYTHONHOME", env!("TS_HOST_TEST_PYTHONHOME"));
        Python::initialize();
        Python::attach(|py| {
            let module = ts_scheduler::python_module(py).unwrap();
            py.import("sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .set_item("tokenspeed_scheduler.tokenspeed_scheduler_ext", module)
                .unwrap();
            let package_dir = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../tokenspeed-scheduler/python"
            );
            py.import("sys")
                .unwrap()
                .getattr("path")
                .unwrap()
                .call_method1("insert", (0, package_dir))
                .unwrap();
        });
    });
}

// Hold the mutex outside Python attachment so waiting never holds the GIL.
static TORCH_IMPORT_LOCK: Mutex<()> = Mutex::new(());

struct TorchModuleOverride<'py> {
    modules: Bound<'py, PyDict>,
    previous: Option<Bound<'py, PyAny>>,
}

impl<'py> TorchModuleOverride<'py> {
    fn install(py: Python<'py>, module: &Bound<'py, PyAny>) -> PyResult<Self> {
        let modules = py
            .import("sys")?
            .getattr("modules")?
            .cast_into::<PyDict>()?;
        let previous = modules.get_item("torch")?;
        modules.set_item("torch", module)?;
        Ok(Self { modules, previous })
    }
}

impl Drop for TorchModuleOverride<'_> {
    fn drop(&mut self) {
        let result = match &self.previous {
            Some(module) => self.modules.set_item("torch", module),
            None => self.modules.del_item("torch"),
        };
        if let Err(error) = result {
            error.write_unraisable(self.modules.py(), Some(self.modules.as_any()));
        }
    }
}

fn torch_storage_stub(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let module = PyModule::new(py, "torch")?;
    py.run(
        cr#"
import ctypes

strided = object()

class UntypedStorage:
    def __init__(self, nbytes):
        self.buffer = (ctypes.c_uint8 * nbytes)()

    def data_ptr(self):
        return ctypes.addressof(self.buffer)

    def nbytes(self):
        return ctypes.sizeof(self.buffer)

class Device:
    def __init__(self, type):
        self.type = type

class Tensor:
    def __init__(self, storage, *, device='cpu', layout=strided,
                 contiguous=True, negative=False, conjugate=False, offset=0, numel=None):
        self.storage = storage
        self.device = Device(device)
        self.layout = layout
        self.contiguous = contiguous
        self.negative = negative
        self.conjugate = conjugate
        self.offset = offset
        self.elements = storage.nbytes() // self.element_size() if numel is None else numel

    def is_contiguous(self):
        return self.contiguous

    def is_neg(self):
        return self.negative

    def is_conj(self):
        return self.conjugate

    def data_ptr(self):
        return self.storage.data_ptr() + self.offset

    def numel(self):
        return self.elements

    def element_size(self):
        return 4

    def set_(self, other):
        self.storage = other.storage
        return self

    def untyped_storage(self):
        return self.storage
"#,
        Some(&module.dict()),
        None,
    )?;
    Ok(module)
}

fn validate_disk_settings_with_torch(py: Python<'_>) -> PyResult<()> {
    let torch_override = match py.import("torch") {
        Ok(_) => None,
        Err(error) if error.is_instance_of::<PyModuleNotFoundError>(py) => Some(
            TorchModuleOverride::install(py, torch_storage_stub(py)?.as_any())?,
        ),
        Err(error) => return Err(error),
    };
    validate_disk_settings(py, torch_override.is_some())?;
    let tensor_module = if torch_override.is_some() {
        "ctypes storage"
    } else {
        "PyTorch"
    };
    eprintln!("Validated Host tensor storage with {tensor_module}");
    Ok(())
}

fn validate_disk_settings(py: Python<'_>, using_stub: bool) -> PyResult<()> {
    let fixtures = PyDict::new(py);
    fixtures.set_item("using_stub", using_stub)?;
    fixtures.set_item(
        "runtime_path",
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../python"),
    )?;
    py.run(
        cr#"
from dataclasses import replace
import sys
import torch

sys.path.insert(0, runtime_path)
try:
    from tokenspeed.runtime.cache.disk import DiskSettings
finally:
    sys.path.remove(runtime_path)

def host_tensor():
    if using_stub:
        return torch.Tensor(torch.UntypedStorage(32))
    return torch.zeros((2, 4), dtype=torch.float32)

def disk_config():
    owner = host_tensor()
    nbytes = owner.numel() * owner.element_size()
    return DiskSettings(
        file='disk.bin', file_bytes=4096, backend='psync', queue_depth=1,
        write_queue_depth=1, max_io_bytes=4096, write_bytes_per_second=4096,
        host_buffer=owner.data_ptr(), host_buffer_bytes=nbytes, host_owner=owner,
        groups=((1, nbytes, 1),), lcm_block_bytes=nbytes, num_host_lcm_blocks=1,
        num_disk_lcm_blocks=1, owner_rank=0, tp_rank=0, max_operations=1,
        push_ring_bytes=0,
    )

def invalid_configs(settings):
    owner = settings.host_owner
    if using_stub:
        storage = owner.untyped_storage()
        non_cpu = torch.Tensor(storage, device='meta')
        non_strided = torch.Tensor(storage, layout=object())
        non_contiguous = torch.Tensor(storage, contiguous=False)
        negative = torch.Tensor(storage, negative=True)
        conjugate = torch.Tensor(storage, conjugate=True)
    else:
        non_cpu = owner.to('meta')
        non_strided = owner.to_sparse()
        non_contiguous = owner.transpose(0, 1)
        negative = owner._neg_view()
        conjugate = owner.view(torch.complex64).conj()
    return (
        ('non-tensor', replace(settings, host_owner=object())),
        ('non-CPU', replace(settings, host_owner=non_cpu, host_buffer=non_cpu.data_ptr())),
        ('non-strided', replace(settings, host_owner=non_strided)),
        ('non-contiguous', replace(settings, host_owner=non_contiguous)),
        ('negative', replace(settings, host_owner=negative)),
        ('conjugate', replace(settings, host_owner=conjugate)),
        ('address', replace(settings, host_buffer=settings.host_buffer + 1)),
        ('byte size', replace(settings, host_buffer_bytes=settings.host_buffer_bytes - 1)),
    )

def storage_configs(settings):
    owner = settings.host_owner
    if using_stub:
        view = torch.Tensor(owner.untyped_storage(), offset=16, numel=4)
        undersized = torch.UntypedStorage(8)
    else:
        view = owner[1:]
        undersized = torch.UntypedStorage(8)
    nbytes = view.numel() * view.element_size()
    valid = replace(settings, host_owner=view, host_buffer=view.data_ptr(), host_buffer_bytes=nbytes)

    class StorageTensor(torch.Tensor):
        def untyped_storage(self):
            return self.reported_storage

    class ShortenedStorage:
        def nbytes(self):
            return nbytes

        def data_ptr(self):
            return owner.data_ptr()

    def with_storage(storage):
        tensor = (StorageTensor(owner.untyped_storage(), offset=16, numel=4)
                  if using_stub else view.as_subclass(StorageTensor))
        tensor.reported_storage = storage
        return replace(valid, host_owner=tensor)

    return valid, with_storage(undersized), with_storage(ShortenedStorage())

inspection_error = RuntimeError('contiguity inspection failed')

class InspectionErrorTensor(torch.Tensor):
    def is_contiguous(self):
        raise inspection_error

def inspection_config(settings):
    if using_stub:
        owner = InspectionErrorTensor(settings.host_owner.untyped_storage())
    else:
        owner = settings.host_owner.as_subclass(InspectionErrorTensor)
    return replace(settings, host_owner=owner)
"#,
        Some(&fixtures),
        None,
    )?;
    let settings = fixtures.get_item("disk_config")?.unwrap().call0()?;
    let address = settings.getattr("host_buffer")?.extract::<usize>()?;
    let byte_count = settings.getattr("host_buffer_bytes")?.extract::<usize>()?;
    let valid = disk_settings(&settings)?.unwrap();
    assert_eq!((valid.host.base, valid.host.len), (address, byte_count));

    let invalid_configs = fixtures
        .get_item("invalid_configs")?
        .unwrap()
        .call1((&settings,))?;
    for case in invalid_configs.try_iter()? {
        let (name, invalid): (String, Bound<'_, PyAny>) = case?.extract()?;
        let Err(error) = disk_settings(&invalid) else {
            panic!("invalid Host storage was accepted for {name}");
        };
        assert!(error.is_instance_of::<PyValueError>(py), "{name}: {error}");
        assert!(
            error.to_string().contains("host_owner must be a contiguous CPU tensor matching host_buffer and host_buffer_bytes"),
            "{name}: {error}"
        );
    }
    drop(invalid_configs);

    let (valid_slice, undersized, out_of_bounds): (
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
        Bound<'_, PyAny>,
    ) = fixtures
        .get_item("storage_configs")?
        .unwrap()
        .call1((&settings,))?
        .extract()?;
    assert!(disk_settings(&valid_slice)?.is_some());
    for (settings, message) in [
        (
            undersized,
            "host_owner storage is smaller than host_buffer_bytes",
        ),
        (
            out_of_bounds,
            "host_buffer byte range must lie within host_owner storage",
        ),
    ] {
        let Err(error) = disk_settings(&settings) else {
            panic!("invalid Host storage passed validation: {message}");
        };
        assert!(error.is_instance_of::<PyValueError>(py), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }
    drop(valid_slice);

    let inspection_error = fixtures.get_item("inspection_error")?.unwrap();
    let inspection_config = fixtures
        .get_item("inspection_config")?
        .unwrap()
        .call1((&settings,))?;
    let Err(error) = disk_settings(&inspection_config) else {
        panic!("a tensor with a contiguity inspection error was accepted");
    };
    assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
    assert!(error.value(py).is(&inspection_error));
    // The exception traceback retains the tensor inspected by is_contiguous().
    inspection_error.setattr("__traceback__", py.None())?;
    drop(error);
    drop(inspection_config);

    let owner = settings.getattr("host_owner")?;
    let storage = owner.call_method0("untyped_storage")?;
    let weak = py.import("weakref")?.call_method1("ref", (&storage,))?;
    let replacement = fixtures.get_item("host_tensor")?.unwrap().call0()?;
    owner.call_method1("set_", (&replacement,))?;
    assert_ne!(owner.call_method0("data_ptr")?.extract::<usize>()?, address);
    drop(settings);
    drop(owner);
    drop(storage);
    let gc = py.import("gc")?;
    gc.call_method0("collect")?;
    let retained = weak.call0()?;
    assert!(!retained.is_none());
    assert_eq!(
        retained.call_method0("data_ptr")?.extract::<usize>()?,
        address
    );
    drop(retained);
    drop(valid);
    gc.call_method0("collect")?;
    assert!(weak.call0()?.is_none());
    Ok(())
}

#[test]
fn disk_settings_validates_host_tensor_storage() {
    interpreter();
    let _imports = TORCH_IMPORT_LOCK.lock().unwrap();
    Python::attach(|py| {
        validate_disk_settings_with_torch(py)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
    });
}

#[test]
fn disk_settings_validates_host_tensor_storage_without_torch() {
    interpreter();
    let _imports = TORCH_IMPORT_LOCK.lock().unwrap();
    Python::attach(|py| {
        let _blocked = TorchModuleOverride::install(py, py.None().bind(py)).unwrap();
        let error = py
            .import("torch")
            .expect_err("torch import should be blocked");
        assert!(error.is_instance_of::<PyModuleNotFoundError>(py), "{error}");
        validate_disk_settings_with_torch(py)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
    });
}

#[test]
fn python_clear_cache_drain_budgets_reach_the_started_executor() {
    interpreter();
    let mut host = vec![0_u8; 64];
    Python::attach(|py| {
        // Use this test binary's real host/scheduler module. Loading another
        // _host shared library would register a second set of nanobind types.
        let host_module = pyo3::wrap_pymodule!(crate::_host)(py);
        let globals = PyDict::new(py);
        globals
            .set_item(
                "scheduler_module",
                host_module.bind(py).getattr("scheduler").unwrap(),
            )
            .unwrap();
        globals
            .set_item(
                "config_path",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../../python/tokenspeed/runtime/cache/l3/config.py"
                ),
            )
            .unwrap();
        globals
            .set_item("host_buffer", host.as_mut_ptr() as usize)
            .unwrap();
        let code = CString::new(
            r#"
import importlib.util
import sys

# Rust CI runs before the engine wheel is installed. Load the real, stdlib-only
# config directly, without importing the runtime package or another extension.
spec = importlib.util.spec_from_file_location('_ts_host_test_l3_config', config_path)
config = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = config
try:
    spec.loader.exec_module(config)
finally:
    del sys.modules[spec.name]

def settings(extra):
    # The config's factory imports the scheduler's public wheel namespace.
    # Bind that name to this process's real scheduler only for the factory call.
    name = 'tokenspeed_engine.scheduler'
    previous = sys.modules.get(name)
    sys.modules[name] = scheduler_module
    try:
        return config.L3Settings(
            runtime=config.StorageRuntimeConfig.from_extra_config(
                extra, host_blocks=8, prefix_granularity=1),
            deployment_id='clear-budget-bridge', has_draft=False, weight_version='v1',
            host_buffer=host_buffer, host_buffer_bytes=64,
            groups=((1, 8, 1),), lcm_block_bytes=8, num_lcm_blocks=8,
            owner_rank=0, tp_rank=0, backend='memory', mooncake=None)
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous
"#,
        )
        .unwrap();
        py.run(&code, Some(&globals), None)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
        let settings = globals.get_item("settings").unwrap().unwrap();
        let mut namespace = None;
        for (extra, milliseconds) in [
            (None, 500),
            (
                Some(r#"{"async":{"clear_cache_drain_timeout_ms":123}}"#),
                123,
            ),
            (Some(r#"{"async":{"clear_cache_drain_timeout_ms":0}}"#), 0),
        ] {
            let python_settings = settings.call1((extra,)).unwrap();
            let settings = ts_l3::Settings::from_python(&python_settings).unwrap();
            let expected = Duration::from_millis(milliseconds);
            assert_eq!(settings.config.clear_cache_drain_timeout, expected);
            let mut executor = settings.start().unwrap();
            assert_eq!(executor.config().clear_cache_drain_timeout, expected);
            let prefix = executor.key_prefix();
            if let Some(namespace) = &namespace {
                assert_eq!(
                    &prefix, namespace,
                    "a drain budget does not change stored bytes"
                );
            } else {
                namespace = Some(prefix);
            }
            executor.close(Duration::from_secs(1)).unwrap();
        }
    });
}

#[test]
fn python_starts_and_stops_the_host_span_recording() {
    interpreter();
    Python::attach(|py| {
        let host_spans = Bound::new(py, crate::host_spans::HostSpans).unwrap();
        host_spans.call_method0("start").unwrap();
        drop(profile::span("recorded"));
        let (spans, threads): (Vec<crate::host_spans::PySpan>, Vec<(u64, String)>) =
            host_spans.call_method0("stop").unwrap().extract().unwrap();
        drop(profile::span("after_stop"));
        // Other tests share the process: find this test's spans by name.
        let (_, category, tid, begin_ns, end_ns) = spans
            .iter()
            .find(|(name, ..)| name == "recorded")
            .expect("the span recorded between start and stop")
            .clone();
        assert_eq!(category, profile::HOST);
        assert!(0 < begin_ns && begin_ns <= end_ns);
        assert!(threads.iter().any(|(thread, _)| *thread == tid));
        assert!(!profile::recording());
    });
}

/// The stand-in, and an idle scheduler to draw plans from. A launch
/// returns the next token, from 100; the launch numbered `held` waits
/// for `unblock`, and every launch raises once `failing` is set.
const PLANE: &str = r#"
import threading

import tokenspeed_scheduler as ts


class Guard:
    def __init__(self, plane):
        self.plane = plane

    def __enter__(self):
        self.plane.note("guard enter")

    def __exit__(self, *exc):
        self.plane.note("guard exit")


class CompletionGuard:
    def __init__(self, plane):
        self.plane = plane

    def __exit__(self, *exc):
        self.plane.note("completion guard exit")


class LaunchedHandle:
    def __init__(self, token):
        self.token = token


class Plane:
    def __init__(self):
        self.calls = []
        self.admissions = []
        self.next_token = 100
        self.held = None
        self.unblock = threading.Event()
        self.completion_held = None
        self.completion_unblock = threading.Event()
        self.async_fault = False
        self.failing = False
        self.completion_failing = False
        self.cumulative_probs = None
        self.cache_signals = True
        self.signal_handle = None
        self.signals_forwards = False
        self.logprob_plan = None
        self.token_id_logprobs = None
        self.profiling = False
        self.profiler_active_failing = False
        self.profile_steps_remaining = 0
        self.skipped_steps = 0
        self.committed_steps = 0
        self.committed_modes = []
        self.wrap_launched = False
        self.launched_refs = []

    def note(self, name):
        self.calls.append((name, threading.get_ident()))

    def control_thread_guard(self):
        return Guard(self)

    def supports_cache_signals(self):
        return self.cache_signals

    def profiler_active(self):
        if self.profiler_active_failing:
            raise RuntimeError("profiler_active failed")
        return self.profiling

    def advance_profiler_steps(self, count):
        self.note("advance_profiler_steps")
        self.skipped_steps += count

    def profile(self, payload):
        self.note("profile")
        self.profiling = not self.profiling
        return (True, "ok")

    def set_signal_poller(self, handle):
        self.signal_handle = handle

    def check_device_health(self):
        if self.async_fault:
            raise RuntimeError("async device illegal memory access")

    def enter_forward_thread(self):
        self.note("enter_forward_thread")

    def enter_completion_thread(self):
        self.note("enter_completion_thread")
        return CompletionGuard(self)

    def exit_forward_thread(self):
        self.note("exit_forward_thread")

    def admit(self, rows):
        self.admissions.extend(rows)

    def execute(self, plan, dp, ngram, grammar_advance, logprobs, history):
        self.note("execute")
        self.logprob_plan = logprobs
        token = self.next_token
        self.next_token += 1
        if token == self.held and not self.unblock.wait(timeout=10):
            raise TimeoutError("test did not release the held launch")
        if self.failing:
            raise RuntimeError("the launch failed")
        if self.signals_forwards:
            # As HostSignalEmitter.emit_forward_done would, with a copy that
            # never lands.
            try:
                self.signal_handle.record_forward_signal(1)
            except ValueError:
                self.note("forward signal refused")
        if self.wrap_launched:
            import weakref
            handle = LaunchedHandle(token)
            self.launched_refs.append(weakref.ref(handle))
            return handle
        return token

    def complete(self, launched):
        self.note("complete")
        token = launched.token if isinstance(launched, LaunchedHandle) else launched
        if token == self.completion_held and not self.completion_unblock.wait(timeout=10):
            raise TimeoutError("test did not release the held completion")
        if self.completion_failing:
            raise RuntimeError("the completion failed")
        from array import array
        cumulative = None if self.cumulative_probs is None else array('d', self.cumulative_probs)
        logprobs = None
        if self.token_id_logprobs is not None:
            logprobs = (None, None, None, None, array('f', self.token_id_logprobs))
        return (
            array('i', [token]),
            array('i', [1]),
            None,
            None,
            None,
            None,
            None,
            logprobs,
            cumulative,
            array('i', [0]),
            None,
        )

    def note_committed(self, launched):
        self.note("note_committed")
        self.committed_steps += 1
        if self.profile_steps_remaining > 0:
            self.profile_steps_remaining -= 1
            if self.profile_steps_remaining == 0:
                self.profiling = False

    def note_committed_mode(self, num_extends, batch_size):
        self.note("note_committed_mode")
        self.committed_modes.append((num_extends, batch_size))
        self.committed_steps += 1
        if self.profile_steps_remaining > 0:
            self.profile_steps_remaining -= 1
            if self.profile_steps_remaining == 0:
                self.profiling = False

    def release(self, rids):
        self.note("release")

    def check_memory_transition(self, tags, release):
        self.note("check_memory_transition")
        if release and tags == ["weights"]:
            return (False, "release KV before weights")
        return (True, "")

    def release_memory(self, tags):
        self.note("release_memory")
        raise RuntimeError("the memory release failed")

    def poll_cache_events(self):
        self.note("poll_cache_events")
        return [("WriteBackDoneEvent", 3)]


cfg = ts.SchedulerConfig()
cfg.prefix_granularity = 16
cfg.max_scheduled_tokens = 64
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 64
cfg.num_snapshot_pages = 1
cfg.cache_groups = [
    ts.CacheGroupConfig(
        group_id="full_attention",
        block_granularity=16,
        total_pages=64,
        attn_kind=ts.AttnKind.Full,
    )
]
result = (Plane(), ts.Scheduler(cfg))
"#;

fn plane() -> (Py<PyAny>, Scheduler) {
    interpreter();
    Python::attach(|py| {
        let globals = PyDict::new(py);
        py.run(&CString::new(PLANE).unwrap(), Some(&globals), None)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
        let (plane, scheduler): (Py<PyAny>, Bound<'_, PyAny>) = globals
            .get_item("result")
            .unwrap()
            .unwrap()
            .extract()
            .unwrap();
        (plane, Scheduler::from_python(&scheduler).unwrap())
    })
}

/// The data plane of a rank that joined no shared L2 pool, with the forward
/// results lane on.
fn start(plane: &Py<PyAny>) -> PythonDataPlane {
    start_with_forward_lane(plane, true)
}

fn start_with_forward_lane(plane: &Py<PyAny>, forward_lane: bool) -> PythonDataPlane {
    let (plane, shared_l2_handle) = Python::attach(|py| {
        let shared_l2_handle = Py::new(py, crate::shared_l2::Handle::new()).unwrap();
        (plane.clone_ref(py), shared_l2_handle)
    });
    PythonDataPlane::start(plane, None, None, false, shared_l2_handle, forward_lane).unwrap()
}

/// A one-row batch: the stand-in launches whatever it is handed.
fn batch() -> ForwardBatchView {
    ForwardBatchView {
        request_ids: vec!["r".to_owned()],
        request_pool_indices: vec![0],
        input_lengths: vec![1],
        prefill_lengths: vec![1],
        extend_prefix_lens: Vec::new(),
        extend_replay_lens: Vec::new(),
        num_extends: 0,
    }
}

/// Declare the hold after the data plane so unwinding releases the worker
/// before the data plane joins it.
struct UnblockOnDrop(Py<PyAny>);

impl UnblockOnDrop {
    fn hold_launch(plane: &Py<PyAny>, token: i64) -> Self {
        Python::attach(|py| {
            plane.setattr(py, "held", token).unwrap();
            Self(plane.getattr(py, "unblock").unwrap())
        })
    }

    fn hold_completion(plane: &Py<PyAny>, token: i64) -> Self {
        Python::attach(|py| {
            plane.setattr(py, "completion_held", token).unwrap();
            Self(plane.getattr(py, "completion_unblock").unwrap())
        })
    }
}

impl Drop for UnblockOnDrop {
    fn drop(&mut self) {
        Python::attach(|py| {
            if let Err(error) = self.0.call_method0(py, "set") {
                error.write_unraisable(py, Some(self.0.bind(py)));
            }
        });
    }
}

/// The calls the stand-in recorded, with the thread each ran on.
fn calls(plane: &Py<PyAny>) -> Vec<(String, u64)> {
    Python::attach(|py| plane.getattr(py, "calls").unwrap().extract(py).unwrap())
}

fn this_thread() -> u64 {
    Python::attach(|py| {
        py.import("threading")
            .unwrap()
            .call_method0("get_ident")
            .unwrap()
            .extract()
            .unwrap()
    })
}

#[test]
fn a_memory_preflight_refusal_allows_another_check() {
    let (plane, _) = plane();
    let mut data_plane = start(&plane);
    let tags = ["weights".to_owned()];
    assert_eq!(
        data_plane.check_memory_transition(&tags, true).unwrap(),
        (false, "release KV before weights".to_owned())
    );
    assert_eq!(
        data_plane.check_memory_transition(&tags, false).unwrap(),
        (true, String::new())
    );
}

#[test]
fn admission_identity_and_stop_criteria_reach_python_together() {
    let (plane, _) = plane();
    let mut data_plane = start(&plane);
    let mut state = ts_control::request::RequestState::new(
        vec![1, 2, 3],
        8,
        std::collections::BTreeSet::from([9]),
        true,
        None,
        false,
    );
    state.admission = 42;
    let request = Admission {
        rid: "reused".to_owned(),
        spec: ts_scheduler::RequestSpec {
            admission_id: 42,
            request_id: "reused".to_owned(),
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: Vec::new(),
            peer_holder: String::new(),
            tokens: vec![1, 2, 3],
            max_new_tokens: 8,
            max_cached_prefix_tokens: i32::MAX,
        },
        state,
        sampling_params: ts_wire::SamplingParams::default(),
        bootstrap: None,
        multimodal: None,
        image_shm: None,
        embeddings: Vec::new(),
        constraint: None,
    };
    data_plane.admit(&[request]).unwrap();
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    Python::attach(|py| {
        let rows = plane.bind(py).getattr("admissions").unwrap();
        let row = rows.get_item(0).unwrap();
        assert_eq!(
            row.get_item(0).unwrap().extract::<String>().unwrap(),
            "reused"
        );
        assert_eq!(row.get_item(1).unwrap().extract::<u64>().unwrap(), 42);
        assert_eq!(row.get_item(3).unwrap().extract::<Vec<i32>>().unwrap(), [9]);
        assert_eq!(row.get_item(4).unwrap().extract::<i64>().unwrap(), 11);
    });
}

#[test]
fn python_cache_acknowledgments_keep_forward_signals_active() {
    use std::sync::atomic::AtomicU32;

    for cache_signals in [true, false] {
        let (plane, _scheduler) = plane();
        Python::attach(|py| plane.setattr(py, "cache_signals", cache_signals).unwrap());
        let words: [AtomicU32; 6] = std::array::from_fn(|_| AtomicU32::new(0));
        let mut data_plane = start(&plane);
        data_plane
            .signal_poller
            .register_host_buffer(words.as_ptr() as usize, words.len())
            .unwrap();
        Python::attach(|py| {
            plane
                .getattr(py, "signal_handle")
                .unwrap()
                .call_method1(py, "record_forward_signal", (1,))
                .unwrap();
        });
        let events = data_plane.poll_cache_events().unwrap();
        assert_eq!(events.len(), usize::from(!cache_signals));
    }
}

#[test]
fn completion_keeps_the_selected_tokens_cumulative_probabilities() {
    let (plane, mut scheduler) = plane();
    Python::attach(|py| plane.setattr(py, "cumulative_probs", vec![0.875]).unwrap());
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    let result = data_plane.complete(forward).unwrap();
    assert_eq!(result.output_tokens, [100]);
    assert_eq!(result.output_token_cumulative_probs, Some(vec![0.875]));
    // The device's per-row request ends ride the same result.
    assert_eq!(result.request_ends, Some(vec![0]));
}

#[test]
fn token_id_bytes_preserve_empty_and_repeated_ids() {
    interpreter();
    Python::attach(|py| {
        assert!(token_id_bytes(py, &[]).unwrap().as_bytes().is_empty());
        let ids = token_id_bytes(py, &[7, 0x01020304, 7]).unwrap();
        assert_eq!(ids.as_bytes(), &[7, 0, 0, 0, 4, 3, 2, 1, 7, 0, 0, 0]);
    });
}

#[test]
fn token_id_logprobs_cross_the_host_in_both_directions() {
    let (plane, mut scheduler) = plane();
    Python::attach(|py| {
        plane
            .setattr(py, "token_id_logprobs", vec![-0.25, -2.0, -0.25])
            .unwrap()
    });
    let batch = batch();
    // Two gathered rows: the first names one token id, the second two.
    let logprobs = LogprobPlan {
        input: Some(ts_control::output::InputLogprobPlan {
            row_starts: vec![0],
            counts: vec![2],
            position_starts: vec![0],
            top_k: 0,
            token_id_counts: vec![1, 2],
            token_ids: vec![7, 300_000, 7],
        }),
        sampled_top_k: 0,
    };
    let dispatch = Dispatch {
        forward: Some(&batch),
        logprobs: Some(&logprobs),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    let result = data_plane.complete(forward).unwrap();
    // The forward's flat values come back in the fifth logprob slot.
    assert_eq!(
        result.input_token_ids_logprobs,
        Some(vec![-0.25, -2.0, -0.25])
    );
    // The forward got the per-row counts and the ids as int32 bytes.
    type Rows = (Vec<i64>, Vec<i64>, Vec<i64>, usize, Vec<i64>, Vec<u8>);
    let (rows, _): (Rows, usize) = Python::attach(|py| {
        plane
            .getattr(py, "logprob_plan")
            .unwrap()
            .extract(py)
            .unwrap()
    });
    assert_eq!(rows.4, [1, 2]);
    let ids: Vec<u8> = [7i32, 300_000, 7]
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect();
    assert_eq!(rows.5, ids);
}

#[test]
fn the_forward_thread_runs_the_queue_and_the_control_thread_its_queries() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(forward).unwrap().output_tokens, [100]);
    let polled = data_plane.poll_cache_events().unwrap();
    assert_eq!(polled.len(), 1);
    data_plane.release(&["r".to_owned()], None).unwrap();
    // Answered once everything queued before it ran.
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    drop(data_plane);

    let control = this_thread();
    let calls = calls(&plane);
    let on = |thread: u64| -> Vec<&str> {
        calls
            .iter()
            .filter(|(_, ran_on)| *ran_on == thread)
            .map(|(name, _)| name.as_str())
            .collect()
    };
    assert_eq!(
        on(control),
        ["guard enter", "poll_cache_events", "guard exit"]
    );
    let forward_thread = calls
        .iter()
        .find(|(name, _)| name == "enter_forward_thread")
        .unwrap()
        .1;
    let completion_thread = calls
        .iter()
        .find(|(name, _)| name == "enter_completion_thread")
        .unwrap()
        .1;
    assert_ne!(forward_thread, control);
    assert_ne!(completion_thread, control);
    assert_ne!(completion_thread, forward_thread);
    assert_eq!(
        on(forward_thread),
        [
            "enter_forward_thread",
            "execute",
            "release",
            "exit_forward_thread"
        ]
    );
    assert_eq!(
        on(completion_thread),
        [
            "enter_completion_thread",
            "complete",
            "completion guard exit",
        ]
    );
}

#[test]
fn wait_for_completion_tracks_both_launch_and_device_sync_without_blocking() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let launch = UnblockOnDrop::hold_launch(&plane, 100);
    let completion = UnblockOnDrop::hold_completion(&plane, 100);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();

    // Phase 1: launch in flight -> wait_for_completion returns false without blocking forever.
    assert!(!data_plane
        .wait_for_completion(&forward, Duration::from_millis(5))
        .unwrap());

    // Release Phase 1; Phase 2 (device sync inside complete()) is still held.
    drop(launch);
    // Wait until forward thread finished execute() (Barrier passes behind Execute).
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    assert!(!data_plane
        .wait_for_completion(&forward, Duration::from_millis(5))
        .unwrap());

    // Release Phase 2; wait_for_completion wakes immediately and complete() returns the tokens.
    drop(completion);
    assert!(data_plane
        .wait_for_completion(&forward, Duration::from_secs(2))
        .unwrap());
    assert_eq!(data_plane.complete(forward).unwrap().output_tokens, [100]);
}

#[test]
fn a_later_launch_does_not_wait_behind_a_slow_completion() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let completion = UnblockOnDrop::hold_completion(&plane, 100);
    let first = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    let second = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();

    // A barrier queued behind `second` must complete while `first` is still
    // blocked inside completion sync, proving forward overlap is preserved.
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    assert!(!data_plane
        .wait_for_completion(&first, Duration::from_millis(5))
        .unwrap());
    drop(completion);
    assert_eq!(data_plane.complete(first).unwrap().output_tokens, [100]);
    assert_eq!(data_plane.complete(second).unwrap().output_tokens, [101]);
}

#[test]
fn completion_error_unblocks_wait_for_completion_and_drops_cleanly() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    Python::attach(|py| plane.setattr(py, "completion_failing", true).unwrap());
    let mut data_plane = start(&plane);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    let error = data_plane
        .wait_for_completion(&forward, Duration::from_secs(2))
        .unwrap_err();
    assert!(error.0.contains("the completion failed"), "{error}");
    drop(data_plane);
}

#[test]
fn a_healthy_lifecycle_exits_without_notifying_the_launcher() {
    crate::tests::assert_no_launcher_notification(
        "data_plane::tests::a_healthy_lifecycle_exits_without_notifying_the_launcher",
        || {
            let launcher = LAUNCHER_FAILURE.get_or_init(crate::LauncherFailure::for_parent);
            let (plane, mut scheduler) = plane();
            let mut data_plane = start(&plane);
            let batch = batch();
            let dispatch = Dispatch {
                forward: Some(&batch),
                ..Dispatch::default()
            };
            let forward = data_plane
                .execute(scheduler.next_execution_plan(true, false), &dispatch)
                .unwrap()
                .unwrap();
            assert_eq!(data_plane.complete(forward).unwrap().output_tokens, [100]);
            data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
            let mut closed = 0;
            let result = crate::finish_serving(Ok(()), launcher, || {
                drop(data_plane);
                let recorded = calls(&plane);
                assert_eq!(
                    recorded
                        .iter()
                        .filter(|(name, _)| name == "exit_forward_thread")
                        .count(),
                    1
                );
                assert_eq!(
                    recorded
                        .iter()
                        .filter(|(name, _)| name == "guard exit")
                        .count(),
                    1
                );
                closed += 1;
                Ok(())
            });
            assert!(result.is_ok());
            assert_eq!(closed, 1);
        },
    );
}

#[test]
fn a_commit_does_not_wait_behind_a_later_launch() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let launch = UnblockOnDrop::hold_launch(&plane, 101);
    let first = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    // The forward thread will sit in this launch until released.
    let second = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(first).unwrap().output_tokens, [100]);
    drop(launch);
    assert_eq!(data_plane.complete(second).unwrap().output_tokens, [101]);
}

#[test]
fn a_failed_launch_fails_the_commit_waiting_for_it() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    Python::attach(|py| plane.setattr(py, "failing", true).unwrap());
    let mut data_plane = start(&plane);
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    let error = data_plane.complete(forward).unwrap_err();
    assert!(error.0.contains("the launch failed"), "{}", error.0);
    // Every later call reports the failure, on either thread's side.
    assert!(data_plane.poll_cache_events().is_err());
    assert!(data_plane.release(&["r".to_owned()], None).is_err());
}

#[test]
fn a_failed_completion_notifies_the_launcher_before_logging() {
    crate::tests::assert_launcher_notified_before_blocking(
        "data_plane::tests::a_failed_completion_notifies_the_launcher_before_logging",
        || {
            let (plane, mut scheduler) = plane();
            Python::attach(|py| plane.setattr(py, "completion_failing", true).unwrap());
            let batch = batch();
            let dispatch = Dispatch {
                forward: Some(&batch),
                ..Dispatch::default()
            };
            LAUNCHER_FAILURE.get_or_init(crate::LauncherFailure::for_parent);
            let mut data_plane = start(&plane);
            let forward = data_plane
                .execute(scheduler.next_execution_plan(true, false), &dispatch)
                .unwrap()
                .unwrap();
            let error = data_plane.complete(forward).unwrap_err();
            assert!(error.0.contains("the completion failed"), "{}", error.0);
        },
    );
}

#[test]
fn distinct_failures_are_logged_without_replacing_the_original() {
    let shared = Shared::default();
    let (_, output) = crate::tests::capture_logs(|| {
        shared.fail("first launch failure".to_owned());
        shared.fail("first launch failure".to_owned());
        shared.fail("second completion failure".to_owned());
    });

    assert_eq!(shared.failure().as_deref(), Some("first launch failure"));
    assert_eq!(
        output.matches("first launch failure").count(),
        1,
        "{output}"
    );
    assert_eq!(
        output.matches("second completion failure").count(),
        1,
        "{output}"
    );
}

#[test]
fn a_failed_answer_is_logged_once_across_both_threads() {
    crate::tests::run_in_child(
        "data_plane::tests::a_failed_answer_is_logged_once_across_both_threads",
        || {
            let launcher = LAUNCHER_FAILURE.get_or_init(|| crate::LauncherFailure {
                notification: std::sync::OnceLock::new(),
                logged: Default::default(),
                parent: None,
            });
            let (result, output) = crate::tests::capture_all_thread_logs(|| {
                let (plane, _scheduler) = plane();
                let mut data_plane = start(&plane);
                let error = data_plane
                    .release_memory(&["weights".to_owned()])
                    .unwrap_err();
                assert!(error.0.contains("the memory release failed"), "{}", error.0);
                assert!(
                    data_plane
                        .shared
                        .failure()
                        .is_some_and(|failure| failure.contains("the memory release failed")),
                    "a failed answer must publish the data-plane failure before returning"
                );
                crate::finish_serving(Err(crate::LoopError::DataPlane(error)), launcher, || {
                    drop(data_plane);
                    Ok(())
                })
            });
            assert!(matches!(result, Err(crate::HostError::Loop(_))));
            assert_eq!(
                output
                    .matches("RuntimeError: the memory release failed")
                    .count(),
                1,
                "{output}"
            );
        },
    );
}

#[test]
fn a_blocked_error_log_does_not_hide_the_failure_or_block_later_errors() {
    crate::tests::run_in_child(
        "data_plane::tests::a_blocked_error_log_does_not_hide_the_failure_or_block_later_errors",
        || {
            assert_failure_is_published_before_logging(
                crate::LauncherFailure {
                    notification: std::sync::OnceLock::new(),
                    logged: Default::default(),
                    parent: None,
                },
                "first launch failure",
                0,
            );
        },
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_blocked_signal_error_log_does_not_delay_waking_waiters() {
    crate::tests::run_in_child(
        "data_plane::tests::a_blocked_signal_error_log_does_not_delay_waking_waiters",
        || {
            deny_kill_syscall();
            assert_failure_is_published_before_logging(
                crate::LauncherFailure::for_parent(),
                "could not notify the launcher",
                1,
            );
        },
    );
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn deny_kill_syscall() {
    // In the isolated test child, make the real kill syscall fail without
    // risking a signal to the test runner. New threads inherit this filter.
    // SAFETY: These helpers construct BPF instructions with a valid load
    // of the syscall number and an in-bounds jump.
    let mut filter = unsafe {
        [
            libc::BPF_STMT((libc::BPF_LD | libc::BPF_W | libc::BPF_ABS) as u16, 0),
            libc::BPF_JUMP(
                (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16,
                libc::SYS_kill as u32,
                0,
                1,
            ),
            libc::BPF_STMT(
                (libc::BPF_RET | libc::BPF_K) as u16,
                libc::SECCOMP_RET_ERRNO | libc::EPERM as u32,
            ),
            libc::BPF_STMT(
                (libc::BPF_RET | libc::BPF_K) as u16,
                libc::SECCOMP_RET_ALLOW,
            ),
        ]
    };
    let program = libc::sock_fprog {
        len: filter.len() as u16,
        filter: filter.as_mut_ptr(),
    };
    let zero: libc::c_ulong = 0;
    // SAFETY: The filter buffer and its descriptor live through prctl, which
    // copies the program. The unused variadic arguments are zero.
    unsafe {
        assert_eq!(
            libc::prctl(
                libc::PR_SET_NO_NEW_PRIVS,
                1 as libc::c_ulong,
                zero,
                zero,
                zero
            ),
            0,
            "could not enable no_new_privs: {}",
            std::io::Error::last_os_error()
        );
        assert_eq!(
            libc::prctl(
                libc::PR_SET_SECCOMP,
                libc::SECCOMP_MODE_FILTER as libc::c_ulong,
                std::ptr::from_ref(&program) as libc::c_ulong,
                zero,
                zero,
            ),
            0,
            "could not install seccomp filter: {}",
            std::io::Error::last_os_error()
        );
    }
}

fn assert_failure_is_published_before_logging(
    launcher: crate::LauncherFailure,
    first_log: &str,
    signal_errors: usize,
) {
    use std::{
        io::{self, Write},
        sync::atomic::{AtomicBool, Ordering},
    };

    assert!(LAUNCHER_FAILURE.set(launcher).is_ok());

    #[derive(Clone)]
    struct HeldFirstWrite {
        entered: mpsc::Sender<String>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
        blocked: Arc<AtomicBool>,
        output: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for HeldFirstWrite {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if !self.blocked.swap(true, Ordering::Relaxed) {
                self.entered
                    .send(String::from_utf8_lossy(bytes).into_owned())
                    .map_err(io::Error::other)?;
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(io::Error::other)?;
            }
            self.output.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let (entered, writing) = mpsc::channel();
    let (release, held) = mpsc::channel();
    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = HeldFirstWrite {
        entered,
        release: Arc::new(Mutex::new(held)),
        blocked: Arc::new(AtomicBool::new(false)),
        output: output.clone(),
    };
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || writer.clone())
        .finish();
    let dispatch = tracing::Dispatch::new(subscriber);
    let shared = Arc::new(Shared::default());
    let (waiting, ready) = mpsc::channel();
    let (report_later, later_allowed) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    let observing = {
        let shared = shared.clone();
        let dispatch = dispatch.clone();
        thread::spawn(move || {
            let state = shared.state();
            // Hold the state lock until entering the wait, so the reporter
            // cannot publish the failure before this thread starts waiting.
            waiting.send(()).unwrap();
            let state = shared
                .changed
                .wait_while(state, |state| state.failure.is_none())
                .unwrap();
            let first = state.failure.clone().unwrap();
            drop(state);
            later_allowed.recv_timeout(Duration::from_secs(5)).unwrap();
            tracing::dispatcher::with_default(&dispatch, || {
                shared.fail("first launch failure".to_owned());
                shared.fail("second completion failure".to_owned());
            });
            done.send(first).unwrap();
        })
    };
    ready.recv_timeout(Duration::from_secs(5)).unwrap();

    let reporting = {
        let shared = shared.clone();
        thread::spawn(move || {
            tracing::dispatcher::with_default(&dispatch, || {
                shared.fail("first launch failure".to_owned());
            });
        })
    };
    let held_log = writing.recv_timeout(Duration::from_secs(5)).unwrap();
    report_later.send(()).unwrap();
    // Waking the waiter and reporting a different error must both work
    // while the first log is still blocked.
    let observed_before_release = finished.recv_timeout(Duration::from_secs(1));
    release.send(()).unwrap();
    reporting.join().unwrap();
    assert!(held_log.contains(first_log), "{held_log}");
    assert_eq!(
        observed_before_release.expect("failure publication or wake waited for the log writer"),
        "first launch failure"
    );
    observing.join().unwrap();
    assert_eq!(shared.failure().as_deref(), Some("first launch failure"));
    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert_eq!(
        output.matches("first launch failure").count(),
        1,
        "{output}"
    );
    assert_eq!(
        output.matches("second completion failure").count(),
        1,
        "{output}"
    );
    assert_eq!(
        output.matches("could not notify the launcher").count(),
        signal_errors,
        "{output}"
    );
}

/// What a rank that joined a pool hands the host (`SharedL2ClientSettings`
/// in `cache/shared_l2/rank.py`), and the forward thread's and the
/// completion query's calls of the shared L2 handle.
const POOL_RANK: &str = r#"
class Fields:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


def settings(owner_address, signal_words_address):
    return Fields(
        owner_address=owner_address,
        client_id=7,
        request_timeout_ms=5000,
        read_workers=2,
        write_workers=1,
        lcm_block_bytes=64,
        providers=[
            Fields(session="node0", base_address=10000, num_lcm_blocks=3, first_lcm_block=0),
            Fields(session="node1", base_address=20000, num_lcm_blocks=5, first_lcm_block=3),
        ],
        groups=[
            # Two KV pages in an LCM block, k then v; a State page fills one.
            Fields(
                packing=2,
                page_bytes=32,
                fields=[
                    Fields(
                        device_address=0,
                        device_stride=32,
                        bytes=12,
                        offset_in_page=0,
                        layer=0,
                    ),
                    Fields(
                        device_address=16,
                        device_stride=32,
                        bytes=16,
                        offset_in_page=12,
                        layer=1,
                    ),
                ],
            ),
            Fields(
                packing=1,
                page_bytes=64,
                fields=[
                    Fields(
                        device_address=2000,
                        device_stride=64,
                        bytes=64,
                        offset_in_page=0,
                        layer=1,
                    )
                ],
            ),
        ],
        num_layers=2,
        signal_words_address=signal_words_address,
        num_signal_words=6,
    )


def load(handle):
    # KV page 7 (node1's first) into Device block 5, State page 2 into 3.
    handle.submit_load(
        op_ids=[41, 42], rows=[(0, 100, 5), (1, 101, 3)], start_word=3, seq=9
    )


def unmapped(handle):
    handle.submit_load(op_ids=[43], rows=[(0, 999, 5)], start_word=0, seq=1)


def outside(handle):
    # Device block 2000 lies outside the test memory.
    handle.submit_load(op_ids=[44], rows=[(0, 100, 2000)], start_word=0, seq=1)
"#;

#[test]
fn a_pool_ranks_loads_run_and_are_acknowledged_in_the_host() {
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    };

    use ts_control::peer::read::Arena;
    use ts_scheduler::{CacheEvent, CacheEventKind, SharedL2ProxyBlockView};

    // The rank's Python data plane: it acknowledges a write-back whenever
    // it is asked for cache acknowledgments.
    let (plane, _) = plane();
    // An owner that says `ok` to every request.
    let owner = shared_l2_owner::TestOwner::serve(|_| Some(shared_l2_owner::ok(Vec::new())));
    let address = owner.address.clone();
    // The rank's signal words: two sets of a start word and two layers.
    let words: Vec<AtomicU32> = (0..6).map(|_| AtomicU32::new(0)).collect();
    let (handle, globals) = Python::attach(|py| {
        let globals = PyDict::new(py);
        py.run(&CString::new(POOL_RANK).unwrap(), Some(&globals), None)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
        let handle = Bound::new(py, crate::shared_l2::Handle::new()).unwrap();
        (handle.unbind(), globals.unbind())
    });
    let mut data_plane = {
        let (plane, handle) = Python::attach(|py| (plane.clone_ref(py), handle.clone_ref(py)));
        PythonDataPlane::start(plane, None, None, false, handle, true).unwrap()
    };
    let call = |function: &str| {
        Python::attach(|py| {
            globals
                .bind(py)
                .get_item(function)
                .unwrap()
                .unwrap()
                .call1((handle.clone_ref(py),))
                .map(drop)
                .map_err(|error| describe(py, &error))
        })
    };

    // A rank that started no client has no loads, no client for the loop
    // and nothing to close.
    assert!(call("load").unwrap_err().contains("has not started"));
    assert!(handle.get().take_client().is_none());
    assert!(Python::attach(|py| handle
        .call_method0(py, "close")
        .unwrap()
        .extract::<bool>(py)
        .unwrap()));

    // The settings the rank's Python hands over become the pool's geometry
    // and the signal words' location.
    let (settings, signal_words) = Python::attach(|py| {
        let settings = globals
            .bind(py)
            .get_item("settings")
            .unwrap()
            .unwrap()
            .call1((&address, words.as_ptr() as usize))
            .unwrap();
        crate::shared_l2::settings_from_python(&settings)
            .unwrap_or_else(|error| panic!("{}", describe(py, &error)))
    });
    assert_eq!(
        (settings.owner_address.as_str(), settings.client_id),
        (address.as_str(), 7)
    );
    assert_eq!(settings.request_timeout, Duration::from_secs(5));
    assert_eq!(
        (settings.read_workers.get(), settings.write_workers.get()),
        (2, 1)
    );
    assert_eq!(settings.geometry.num_layers, 2);
    let sessions: Vec<_> = settings
        .geometry
        .providers
        .iter()
        .map(|provider| provider.session.as_str())
        .collect();
    assert_eq!(sessions, ["node0", "node1"]);
    // The pool ends at KV page 16 and State page 8, on node1.
    assert_eq!(settings.geometry.page_address(0, 0, 16).unwrap().0, 1);
    assert_eq!(settings.geometry.page_address(1, 0, 8).unwrap().0, 1);
    assert!(settings.geometry.page_address(1, 0, 9).is_err());

    // Test memory stands in for the Device cache and the providers.
    let arena = Arena::new(30_000);
    let (kv_page, state_page) = (20_000, 10_000 + 64);
    arena.write(kv_page, &[1; 12]);
    arena.write(kv_page + 12, &[2; 16]);
    arena.write(state_page, &[3; 64]);
    handle
        .get()
        .start_client_with(
            settings,
            Arc::new(arena.clone()),
            Arc::new(arena.clone()),
            Arc::new(signal_words),
        )
        .unwrap();
    let mut client = handle.get().take_client().expect("the rank's client");
    assert!(handle.get().take_client().is_none());

    // The forward thread hands a load over; a proxy block that stands for
    // no page is refused there.
    client.map_proxy_blocks(&[
        SharedL2ProxyBlockView {
            group_id: 0,
            host_block: 100,
            bucket: 0,
            pool_page: 7,
        },
        SharedL2ProxyBlockView {
            group_id: 1,
            host_block: 101,
            bucket: 0,
            pool_page: 2,
        },
    ]);
    assert!(call("unmapped")
        .unwrap_err()
        .contains("stands for no pool page"));
    call("load").unwrap();
    // Nothing is read before the start word of the second word set lands.
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(data_plane.poll_cache_events().unwrap(), []);
    words[3].store(9, Ordering::Relaxed);
    // The data plane's cache poll acknowledges the load's operations from
    // the loader's finished loads, and never asks Python.
    let started = std::time::Instant::now();
    let mut acknowledged = Vec::new();
    while acknowledged.is_empty() {
        assert!(started.elapsed() < Duration::from_secs(10));
        acknowledged = data_plane.poll_cache_events().unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    let load_back_done = |op_id| CacheEvent {
        kind: CacheEventKind::LoadBackDone,
        op_id,
    };
    assert_eq!(acknowledged, [load_back_done(41), load_back_done(42)]);
    assert!(calls(&plane)
        .iter()
        .all(|(name, _)| name != "poll_cache_events"));
    // Each layer's ready word holds the load's value, set through the
    // words' address, and the blocks hold the pages.
    assert_eq!(
        words
            .iter()
            .map(|word| word.load(Ordering::Relaxed))
            .collect::<Vec<_>>(),
        [0, 0, 0, 9, 9, 9]
    );
    assert_eq!(arena.read_bytes(5 * 32, 12), [1; 12]);
    assert_eq!(arena.read_bytes(16 + 5 * 32, 16), [2; 16]);
    assert_eq!(arena.read_bytes(2000 + 3 * 64, 64), [3; 64]);

    // A load that fails is the rank's failure: the cache poll raises it in
    // the pool's own words, and the client has it for the loop's check.
    call("outside").unwrap();
    words[0].store(1, Ordering::Relaxed);
    let started = std::time::Instant::now();
    let failure = loop {
        match data_plane.poll_cache_events() {
            Err(failure) => break failure.0,
            Ok(acknowledged) => assert_eq!(acknowledged, []),
        }
        assert!(started.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(
        failure,
        "shared L2 read from node1 failed: a span outside the arena"
    );
    assert_eq!(client.check_failure().unwrap_err().0, failure);

    // The rank's shutdown closes the shared L2 handle: every thread ended.
    assert!(Python::attach(|py| handle
        .call_method0(py, "close")
        .unwrap()
        .extract::<bool>(py)
        .unwrap()));
    assert!(call("load").unwrap_err().contains("have stopped"));
}

/// Runs one forward whose launch records its completion signal through the
/// handle, as the Python emitter does, with a copy that never lands; then
/// raises a device fault and waits past the stall interval. Returns the
/// wait's result and whether the handle refused the signal.
fn wait_on_a_stalled_signal(forward_lane: bool) -> (Result<bool, DataPlaneError>, bool) {
    use std::sync::atomic::AtomicU32;

    let (plane, mut scheduler) = plane();
    let words: [AtomicU32; 6] = std::array::from_fn(|_| AtomicU32::new(0));
    let mut data_plane = start_with_forward_lane(&plane, forward_lane);
    data_plane
        .signal_poller
        .register_host_buffer(words.as_ptr() as usize, 6)
        .unwrap();
    data_plane.signal_poller.set_health_probe_interval_ms(15);
    Python::attach(|py| plane.setattr(py, "signals_forwards", true).unwrap());

    let completion = UnblockOnDrop::hold_completion(&plane, 100);
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    Python::attach(|py| plane.setattr(py, "async_fault", true).unwrap());
    std::thread::sleep(Duration::from_millis(25));
    let waited = data_plane.wait_for_completion(&forward, Duration::from_millis(2));
    let refused = calls(&plane)
        .iter()
        .any(|(name, _)| name == "forward signal refused");
    if waited.is_ok() {
        Python::attach(|py| plane.setattr(py, "async_fault", false).unwrap());
        drop(completion);
        data_plane.complete(forward).unwrap();
    }
    (waited, refused)
}

/// With the forward lane on, a forward's stalled completion signal makes the
/// stall check probe the device and report its fault. With the lane off the
/// handle refuses the signal, the device is never probed, and the forward
/// still commits once the completion thread lands its results.
#[test]
fn only_the_forward_lane_signals_forwards_for_the_stall_check() {
    let (on, refused_on) = wait_on_a_stalled_signal(true);
    assert!(!refused_on);
    let err = on.unwrap_err();
    assert!(
        err.0.contains("async device illegal memory access"),
        "{}",
        err.0
    );

    let (off, refused_off) = wait_on_a_stalled_signal(false);
    assert!(
        refused_off,
        "the handle refuses a forward signal without the lane"
    );
    assert!(!off.unwrap(), "no probe reports the fault without the lane");
}

fn assert_stalled_forward_error<T: std::fmt::Debug>(
    wait: impl FnOnce(&mut PythonDataPlane, ForwardId) -> Result<T, DataPlaneError>,
) {
    use std::sync::atomic::AtomicU32;

    let (plane, mut scheduler) = plane();
    let words = Box::new([
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
    ]);
    let words_addr = words.as_ptr() as usize;
    let mut data_plane = start(&plane);
    data_plane
        .signal_poller
        .register_host_buffer(words_addr, 6)
        .unwrap();
    data_plane.signal_poller.set_health_probe_interval_ms(15);

    let _completion = UnblockOnDrop::hold_completion(&plane, 100);
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    // Wait for ts-forward to launch the forward (the barrier passes behind
    // its execute), then bind a pending signal sequence whose 4-byte D2H
    // copy never lands.
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    data_plane
        .signal_poller
        .record_forward_signal_for_test(forward, 1);
    assert!(!data_plane.is_complete_ready(&forward).unwrap());

    // No result or signal will arrive. Only a health probe can report the fault.
    Python::attach(|py| plane.setattr(py, "async_fault", true).unwrap());
    std::thread::sleep(Duration::from_millis(25));
    let err = wait(&mut data_plane, forward).unwrap_err();
    assert!(
        err.0.contains("async device illegal memory access"),
        "{}",
        err.0
    );
    // Subsequent polls also fail immediately.
    assert!(data_plane.poll_cache_events().is_err());
}

#[test]
fn stalled_signal_surfaces_async_device_health_error() {
    assert_stalled_forward_error(|plane, forward| plane.is_complete_ready(&forward));
}

#[test]
fn polling_a_stalled_forward_surfaces_device_errors() {
    assert_stalled_forward_error(|plane, forward| {
        plane.wait_for_completion(&forward, Duration::from_millis(2))
    });
}

#[test]
fn blocking_on_a_stalled_forward_surfaces_device_errors() {
    assert_stalled_forward_error(PythonDataPlane::complete);
}

#[test]
fn inactive_profiler_skips_committed_wakeups_drops_handles_on_complete_and_syncs_steps() {
    let (plane, mut scheduler) = plane();
    Python::attach(|py| {
        plane.setattr(py, "wrap_launched", true).unwrap();
        plane.setattr(py, "profile_steps_remaining", 2).unwrap();
    });
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);

    // Run 2 forwards with profiling inactive: neither wakes ts-forward for
    // Op::Committed, and both launched handles are dropped on ts-complete.
    for expected in [100, 101] {
        let forward = data_plane
            .execute(scheduler.next_execution_plan(true, false), &dispatch)
            .unwrap()
            .unwrap();
        assert_eq!(
            data_plane.complete(forward).unwrap().output_tokens,
            [expected]
        );
    }
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    Python::attach(|py| {
        let refs = plane.bind(py).getattr("launched_refs").unwrap();
        assert_eq!(refs.len().unwrap(), 2);
        for index in 0..2 {
            assert!(
                refs.get_item(index).unwrap().call0().unwrap().is_none(),
                "launched handle {index} should be dropped on ts-complete when profiling is off"
            );
        }
        assert_eq!(
            plane
                .getattr(py, "committed_steps")
                .unwrap()
                .extract::<usize>(py)
                .unwrap(),
            0
        );
    });

    // Enable profiling: skipped commits flush into the profiler before profile() runs.
    let start_req = ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: 1,
        output_dir: None,
        start_step: None,
        num_steps: Some(2),
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    };
    assert_eq!(
        data_plane.profile(&start_req).unwrap(),
        (true, "ok".to_owned())
    );
    Python::attach(|py| {
        assert_eq!(
            plane
                .getattr(py, "skipped_steps")
                .unwrap()
                .extract::<u64>(py)
                .unwrap(),
            2
        );
    });

    // Run 2 forwards while profiling is active: both invoke note_committed on ts-forward,
    // and the second auto-stops profiling.
    for expected in [102, 103] {
        let forward = data_plane
            .execute(scheduler.next_execution_plan(true, false), &dispatch)
            .unwrap()
            .unwrap();
        assert_eq!(
            data_plane.complete(forward).unwrap().output_tokens,
            [expected]
        );
    }
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();

    // Run 1 more forward after auto-stop: note_committed must not run again.
    let after = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(after).unwrap().output_tokens, [104]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    drop(data_plane);

    let forward_calls: Vec<&str> = {
        let recorded = calls(&plane);
        let forward_thread = recorded
            .iter()
            .find(|(name, _)| name == "enter_forward_thread")
            .unwrap()
            .1;
        recorded
            .into_iter()
            .filter(|(_, tid)| *tid == forward_thread)
            .map(|(name, _)| Box::leak(name.into_boxed_str()) as &str)
            .collect()
    };
    assert_eq!(
        forward_calls,
        [
            "enter_forward_thread",
            "execute",
            "execute",
            "advance_profiler_steps",
            "profile",
            "execute",
            "note_committed",
            "execute",
            "note_committed",
            "execute",
            "exit_forward_thread",
        ]
    );
}

#[test]
fn explicit_stop_profile_disables_further_committed_wakeups() {
    let (plane, mut scheduler) = plane();
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);
    let req = ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: 1,
        output_dir: None,
        start_step: None,
        num_steps: None,
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    };
    assert_eq!(data_plane.profile(&req).unwrap(), (true, "ok".to_owned()));
    let first = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(first).unwrap().output_tokens, [100]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();

    // Stop profiling; the next forward must skip note_committed.
    let stop_req = ProfileReq { kind: 2, ..req };
    assert_eq!(
        data_plane.profile(&stop_req).unwrap(),
        (true, "ok".to_owned())
    );
    let second = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(second).unwrap().output_tokens, [101]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();
    Python::attach(|py| {
        assert_eq!(
            plane
                .getattr(py, "committed_steps")
                .unwrap()
                .extract::<usize>(py)
                .unwrap(),
            1
        );
    });
}

#[test]
fn in_flight_completed_before_profile_start_still_notifies_profiler_on_commit() {
    let (plane, mut scheduler) = plane();
    Python::attach(|py| {
        plane.setattr(py, "wrap_launched", true).unwrap();
        plane.setattr(py, "profile_steps_remaining", 1).unwrap();
    });
    let batch = batch();
    let dispatch = Dispatch {
        forward: Some(&batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);

    // Launch forward #1 while profiling is off and wait until ts-complete has
    // already finished and dropped its Python handle (`launched == None`).
    let first = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert!(data_plane
        .wait_for_completion(&first, Duration::from_secs(2))
        .unwrap());
    Python::attach(|py| {
        let refs = plane.bind(py).getattr("launched_refs").unwrap();
        assert_eq!(refs.len().unwrap(), 1);
        assert!(
            refs.get_item(0).unwrap().call0().unwrap().is_none(),
            "launched handle should already be dropped on ts-complete"
        );
    });

    // Enable profiling for 1 step BEFORE committing forward #1 (as Effect::Profile
    // can run while an earlier forward is already completed and uncommitted).
    let start_req = ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: 1,
        output_dir: None,
        start_step: None,
        num_steps: Some(1),
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    };
    assert_eq!(
        data_plane.profile(&start_req).unwrap(),
        (true, "ok".to_owned())
    );

    // Committing forward #1 must still notify ts-forward via note_committed_mode,
    // which counts the step and auto-stops profiling.
    assert_eq!(data_plane.complete(first).unwrap().output_tokens, [100]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();

    // Forward #2 runs after auto-stop and must not notify ts-forward.
    let second = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert_eq!(data_plane.complete(second).unwrap().output_tokens, [101]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();

    Python::attach(|py| {
        assert_eq!(
            plane
                .getattr(py, "committed_steps")
                .unwrap()
                .extract::<usize>(py)
                .unwrap(),
            1
        );
        assert_eq!(
            plane
                .getattr(py, "committed_modes")
                .unwrap()
                .extract::<Vec<(usize, usize)>>(py)
                .unwrap(),
            vec![(0, 1)]
        );
        assert_eq!(
            plane
                .getattr(py, "skipped_steps")
                .unwrap()
                .extract::<u64>(py)
                .unwrap(),
            0
        );
    });
}

#[test]
fn in_flight_mixed_batch_preserves_shape_for_mode_commit() {
    let (plane, mut scheduler) = plane();
    Python::attach(|py| {
        plane.setattr(py, "wrap_launched", true).unwrap();
        plane.setattr(py, "profile_steps_remaining", 1).unwrap();
    });
    let mixed_batch = ForwardBatchView {
        request_ids: vec!["r1".to_owned(), "r2".to_owned(), "r3".to_owned()],
        request_pool_indices: vec![0, 1, 2],
        input_lengths: vec![4, 4, 1],
        prefill_lengths: vec![4, 4, 1],
        num_extends: 2,
        ..batch()
    };
    let dispatch = Dispatch {
        forward: Some(&mixed_batch),
        ..Dispatch::default()
    };
    let mut data_plane = start(&plane);

    let forward = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    assert!(data_plane
        .wait_for_completion(&forward, Duration::from_secs(2))
        .unwrap());

    let start_req = ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: 1,
        output_dir: None,
        start_step: None,
        num_steps: Some(1),
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    };
    assert_eq!(
        data_plane.profile(&start_req).unwrap(),
        (true, "ok".to_owned())
    );
    assert_eq!(data_plane.complete(forward).unwrap().output_tokens, [100]);
    data_plane.ask(|reply| Op::Barrier { reply }).unwrap();

    Python::attach(|py| {
        assert_eq!(
            plane
                .getattr(py, "committed_modes")
                .unwrap()
                .extract::<Vec<(usize, usize)>>(py)
                .unwrap(),
            vec![(2, 3)]
        );
    });
}

#[test]
fn profile_sync_error_propagates_to_caller_without_hanging() {
    let (plane, _scheduler) = plane();
    let mut data_plane = start(&plane);
    Python::attach(|py| {
        plane.setattr(py, "profiler_active_failing", true).unwrap();
    });
    let req = ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: 1,
        output_dir: None,
        start_step: None,
        num_steps: None,
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    };
    let error = data_plane.profile(&req).unwrap_err();
    assert!(
        error.0.contains("profiler_active failed"),
        "unexpected error: {}",
        error.0
    );
}
