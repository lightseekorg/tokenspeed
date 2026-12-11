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
        push_ring_bytes=0, host_alloc_mode='auto',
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
    assert_eq!(valid.executor.backend, ts_disk::Backend::Psync);

    let replace = py.import("dataclasses")?.getattr("replace")?;
    let psync_kwargs = PyDict::new(py);
    psync_kwargs.set_item("backend", "psync")?;
    psync_kwargs.set_item("host_alloc_mode", "mmap_register")?;
    let psync_mmap = replace.call((&settings,), Some(&psync_kwargs))?;
    let Err(error) = disk_settings(&psync_mmap) else {
        panic!("psync Disk backend was accepted under mmap_register");
    };
    assert!(error.is_instance_of::<PyValueError>(py), "{error}");
    assert!(
        error
            .to_string()
            .contains("mmap_register requires io_uring with the Disk tier"),
        "{error}"
    );
    drop(psync_mmap);

    let uring_kwargs = PyDict::new(py);
    uring_kwargs.set_item("backend", "io_uring")?;
    uring_kwargs.set_item("host_alloc_mode", "mmap_register")?;
    let uring_mmap = replace.call((&settings,), Some(&uring_kwargs))?;
    let parsed_uring = disk_settings(&uring_mmap)?.unwrap();
    assert_eq!(parsed_uring.executor.backend, ts_disk::Backend::IoUring);
    drop(parsed_uring);
    drop(uring_mmap);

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
fn host_config_tracks_mmap_register_and_rejects_dual_cann_owners() {
    interpreter();
    let _imports = TORCH_IMPORT_LOCK.lock().unwrap();
    Python::attach(|py| {
        let _torch_override = match py.import("torch") {
            Ok(_) => None,
            Err(error) if error.is_instance_of::<PyModuleNotFoundError>(py) => Some(
                TorchModuleOverride::install(py, torch_storage_stub(py).unwrap().as_any()).unwrap(),
            ),
            Err(error) => panic!("{}", describe(py, &error)),
        };
        let fixtures = PyDict::new(py);
        fixtures
            .set_item("using_stub", _torch_override.is_some())
            .unwrap();
        fixtures
            .set_item(
                "runtime_path",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../../python"),
            )
            .unwrap();
        py.run(
            cr#"
import sys
from types import SimpleNamespace
import torch

sys.path.insert(0, runtime_path)
try:
    from tokenspeed.runtime.cache.disk import DiskSettings
finally:
    sys.path.remove(runtime_path)

_BASE = {
    **dict.fromkeys((
        'multimodal', 'lm_head_tp_under_dp', 'request_token_history',
        'startup_requests', 'memory_saver', 'backup_device_kv',
        'allow_reload_forward', 'epd_receive_enabled', 'eager_grammar',
        'engine_metrics', 'transfer_metrics', 'l3_metrics', 'disk_metrics',
        'batch_log', 'log_spec_accept_lengths', 'finish_log',
        'log_request_stats', 'kv_events',
    ), False),
    **dict.fromkeys((
        'pp_ranks', 'dp_ranks', 'spec_num_tokens',
        'request_token_history_lookback', 'l3', 'disk', 'reasoning', 'grammar',
        'eplb', 'epd_admission_max_waiting', 'prefill_delay',
        'metrics_prometheus_dir', 'metrics_relay_endpoint',
        'otlp_traces_endpoint', 'kv_events_publisher',
    ), None),
    **dict.fromkeys((
        'engine_index', 'rank', 'ngram_context_len', 'dp_rank', 'attn_tp_rank',
        'spec_num_steps',
    ), 0),
    **dict.fromkeys((
        'eos_token_ids', 'memory_regions', 'cache_state_group_ids',
        'prefill_execution_time_new_tokens_buckets',
    ), ()),
    'handshake_address': 'tcp://127.0.0.1:0', 'ready_response': b'\x80',
    'logprob_servability': SimpleNamespace(
        enable_output_logprobs=False, supports_prompt_logprobs=False,
        logprob_order='torch', blockwise_logprob_order=False,
        full_vocab_top_k=0, pipeline_parallel=False, disaggregated=False,
    ),
    'replica_ranks': (0,), 'collective_bind_host': '127.0.0.1',
    'in_flight_depth': 1, 'vocab_size': 128, 'top_k_exclusive_max': 128,
    'max_model_len': 256, 'max_req_input_len': 128, 'stream_interval': 1,
    'physical_context_len': 256, 'kv_total_pages': 64, 'kv_token_capacity': 1024,
    'metrics_model_name': 'test', 'metrics_app_key': '', 'engine_role': 'null',
    'decode_log_interval': 1, 'host_alloc_mode': 'auto',
}

def make_disk(backend: str, mode: str):
    owner = (torch.Tensor(torch.UntypedStorage(32)) if using_stub
             else torch.zeros((2, 4), dtype=torch.float32))
    nbytes = owner.numel() * owner.element_size()
    return DiskSettings(
        file='disk.bin', file_bytes=4096, backend=backend, queue_depth=1,
        write_queue_depth=1, max_io_bytes=4096, write_bytes_per_second=4096,
        host_buffer=owner.data_ptr(), host_buffer_bytes=nbytes, host_owner=owner,
        groups=((1, nbytes, 1),), lcm_block_bytes=nbytes, num_host_lcm_blocks=1,
        num_disk_lcm_blocks=1, owner_rank=0, tp_rank=0, max_operations=1,
        push_ring_bytes=0, host_alloc_mode=mode,
    )

default_cfg = SimpleNamespace(**_BASE)
host_only_mmap_cfg = SimpleNamespace(**(_BASE | {'host_alloc_mode': 'mmap_register'}))
disk_mmap_cfg = SimpleNamespace(**(_BASE | {'disk': make_disk('io_uring', 'mmap_register')}))
disk_psync_mmap_cfg = SimpleNamespace(**(_BASE | {
    'host_alloc_mode': 'mmap_register', 'disk': make_disk('psync', 'mmap_register'),
}))
missing_mode_cfg = SimpleNamespace(**{k: v for k, v in _BASE.items() if k != 'host_alloc_mode'})
missing_disk_mode_cfg = SimpleNamespace(**(_BASE | {
    'disk': SimpleNamespace(backend='io_uring'),
}))
"#,
            Some(&fixtures),
            None,
        )
        .unwrap_or_else(|error| panic!("{}", describe(py, &error)));

        let parse = |name: &str| {
            let cfg = fixtures.get_item(name).unwrap().unwrap();
            crate::HostConfig::from_python(&cfg, false, ts_control::output::Role::Plain, false)
        };

        let default_cfg = parse("default_cfg").unwrap();
        assert!(!default_cfg.host_mmap_register && default_cfg.disk.is_none());

        let host_only = parse("host_only_mmap_cfg").unwrap();
        assert!(host_only.host_mmap_register && host_only.disk.is_none());

        let disk_mmap = parse("disk_mmap_cfg").unwrap();
        assert!(disk_mmap.host_mmap_register);
        assert_eq!(
            disk_mmap.disk.as_ref().unwrap().executor.backend,
            ts_disk::Backend::IoUring
        );

        let error = parse("disk_psync_mmap_cfg").err().unwrap();
        assert!(error.is_instance_of::<PyValueError>(py), "{error}");
        assert!(
            error
                .to_string()
                .contains("mmap_register requires io_uring with the Disk tier"),
            "{error}"
        );

        for missing in ["missing_mode_cfg", "missing_disk_mode_cfg"] {
            let error = parse(missing).err().unwrap();
            assert!(
                error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py),
                "{missing}: {error}"
            );
        }

        assert!(
            crate::is_ascend_direct_protocol("ascend_direct")
                && crate::is_ascend_direct_protocol("ascend")
                && !crate::is_ascend_direct_protocol("rdma")
                && !crate::is_ascend_direct_protocol("tcp")
        );
        for (mmap, l3, peer) in [
            (false, true, true),
            (true, true, false),
            (true, false, true),
        ] {
            crate::validate_cann_host_registration(mmap, l3, peer).unwrap();
        }
        let conflict = crate::validate_cann_host_registration(true, true, true).unwrap_err();
        assert!(conflict.is_instance_of::<PyValueError>(py), "{conflict}");
        let message = conflict.to_string();
        assert!(
            message.contains("mmap_register")
                && message.contains("L3 Mooncake ascend_direct")
                && message.contains("peer sharing ascend_direct"),
            "{message}"
        );
    });
}

#[test]
fn failed_device_fence_quarantines_native_registrations_and_backing_allocation() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    struct DropProbe(Arc<AtomicUsize>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    // 1. Shutdown with a failing device fence must NOT drop the event loop
    //    (native L3/Peer/Disk registrations), must retain the backing Python
    //    Host allocation, and must NOT invoke Python close().
    let drops = Arc::new(AtomicUsize::new(0));
    let retained = AtomicBool::new(false);
    let closed = AtomicBool::new(false);
    let joined = AtomicBool::new(false);
    let err = crate::shutdown_event_loop(
        DropProbe(drops.clone()),
        |_| {
            joined.store(true, Ordering::SeqCst);
            true
        },
        true,
        || Err(crate::HostError::Interpreter("device sync failed".into())),
        || retained.store(true, Ordering::SeqCst),
        || {
            closed.store(true, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("device sync failed"));
    assert!(joined.load(Ordering::SeqCst));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(retained.load(Ordering::SeqCst));
    assert!(!closed.load(Ordering::SeqCst));

    // 1b. Shutdown whose PD handoff flush times out treats retirement as unproven:
    //     it must NOT drop the event loop, must retain backing, and must NOT run close().
    let drops = Arc::new(AtomicUsize::new(0));
    let retained = AtomicBool::new(false);
    let closed = AtomicBool::new(false);
    let synced = AtomicBool::new(false);
    let err = crate::shutdown_event_loop(
        DropProbe(drops.clone()),
        |_| false,
        true,
        || {
            synced.store(true, Ordering::SeqCst);
            Ok(())
        },
        || retained.store(true, Ordering::SeqCst),
        || {
            closed.store(true, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("PD handoff flush timed out"));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(retained.load(Ordering::SeqCst));
    assert!(!synced.load(Ordering::SeqCst));
    assert!(!closed.load(Ordering::SeqCst));

    // 2. Shutdown with a succeeding device fence drops the event loop before
    //    calling Python close() and does not quarantine the backing allocation.
    let drops = Arc::new(AtomicUsize::new(0));
    let retained = AtomicBool::new(false);
    let closed_after_drop = AtomicBool::new(false);
    crate::shutdown_event_loop(
        DropProbe(drops.clone()),
        |_| true,
        true,
        || Ok(()),
        || retained.store(true, Ordering::SeqCst),
        || {
            closed_after_drop.store(drops.load(Ordering::SeqCst) == 1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(!retained.load(Ordering::SeqCst));
    assert!(closed_after_drop.load(Ordering::SeqCst));

    // 3. Deferred warm-up failure followed by a failed device fence quarantines
    //    the native registration owner and retains the backing Host allocation.
    let drops = Arc::new(AtomicUsize::new(0));
    let retained = AtomicBool::new(false);
    let err = crate::finish_cann_host_registration(
        DropProbe(drops.clone()),
        || Err(crate::HostError::Interpreter("warmup dma failed".into())),
        || {
            Err(crate::HostError::Interpreter(
                "sync failed after warmup".into(),
            ))
        },
        || retained.store(true, Ordering::SeqCst),
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("warmup dma failed"));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(retained.load(Ordering::SeqCst));

    // 4. Deferred warm-up failure with a clean device fence drops the native
    //    registration owner normally without quarantining.
    let drops = Arc::new(AtomicUsize::new(0));
    let retained = AtomicBool::new(false);
    let err = crate::finish_cann_host_registration(
        DropProbe(drops.clone()),
        || {
            Err(crate::HostError::Interpreter(
                "warmup failed cleanly".into(),
            ))
        },
        || Ok(()),
        || retained.store(true, Ordering::SeqCst),
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("warmup failed cleanly"));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(!retained.load(Ordering::SeqCst));
}

#[test]
fn ascend_direct_buffer_pool_disables_external_cann_handoff_and_peer_regions_extract() {
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = std::env::var_os("ASCEND_BUFFER_POOL");
    struct RestoreEnv(Option<std::ffi::OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("ASCEND_BUFFER_POOL", v),
                None => std::env::remove_var("ASCEND_BUFFER_POOL"),
            }
        }
    }
    let _restore = RestoreEnv(prev);

    // Match Mooncake TransferExecutorBase: only unset or exact "0:0" disables buffer pool.
    std::env::remove_var("ASCEND_BUFFER_POOL");
    assert!(!crate::ascend_direct_buffer_pool_enabled());
    std::env::set_var("ASCEND_BUFFER_POOL", "0:0");
    assert!(!crate::ascend_direct_buffer_pool_enabled());

    for enabled in ["", "0", " 0:0 ", "false", "off", "none", "4:8"] {
        std::env::set_var("ASCEND_BUFFER_POOL", enabled);
        assert!(
            crate::ascend_direct_buffer_pool_enabled(),
            "expected buffer-pool enable for {enabled:?}"
        );
    }
    std::env::remove_var("ASCEND_BUFFER_POOL");
    assert!(!crate::ascend_direct_buffer_pool_enabled());

    interpreter();
    Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            cr#"
from types import SimpleNamespace
host_addr = 0x1000_0000
host_pool = SimpleNamespace(address=host_addr, groups=[])
geometry = SimpleNamespace(
    device=[],
    host=host_pool,
    regions=[
        (0x0100_0000, 0x0010_0000),
        (host_addr, 0x0020_0000),
        (host_addr + 0x0020_0000, 0x0020_0000),
        (host_addr + 0x0040_0000, 0x0010_0000),
    ],
    transfer_contract=b"",
    host_virtual_bounds=[],
    semantic_id=b"\x00" * 32,
)
peer_settings = SimpleNamespace(
    geometry=geometry,
    name="rank0",
    incarnation=1,
    deployment_id="dep",
    weight_version="v1",
    answer_timeout_s=1.0,
    quarantine_s=1.0,
    push_timeout_s=1.0,
    record_lifetime_s=1.0,
    node_leaders=[],
    bind_host="127.0.0.1",
    port=0,
    push_host="127.0.0.1",
    library="/tmp/libmooncake.so",
    local_ip="127.0.0.1",
    protocol="ascend_direct",
    ib_device="",
    source_role="prefill",
)
"#,
            None,
            Some(&locals),
        )
        .unwrap();
        let peer_py = locals.get_item("peer_settings").unwrap().unwrap();
        let settings = crate::peer::Settings::from_python(&peer_py)
            .unwrap()
            .unwrap();
        assert!(settings.owns_cann_host_registration());
        assert_eq!(
            settings.cann_host_region_lengths(),
            Some(vec![0x0020_0000, 0x0020_0000, 0x0010_0000])
        );

        std::env::set_var("ASCEND_BUFFER_POOL", "4:8");
        assert!(crate::ascend_direct_buffer_pool_enabled());
        assert!(!settings.owns_cann_host_registration());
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


class Plane:
    def __init__(self):
        self.calls = []
        self.admissions = []
        self.next_token = 100
        self.held = None
        self.unblock = threading.Event()
        self.failing = False
        self.completion_failing = False
        self.cumulative_probs = None

    def note(self, name):
        self.calls.append((name, threading.get_ident()))

    def control_thread_guard(self):
        return Guard(self)

    def enter_forward_thread(self):
        self.note("enter_forward_thread")

    def exit_forward_thread(self):
        self.note("exit_forward_thread")

    def admit(self, rows):
        self.admissions.extend(rows)

    def execute(self, plan, dp, ngram, grammar_advance, logprobs, history):
        self.note("execute")
        token = self.next_token
        self.next_token += 1
        if token == self.held:
            self.unblock.wait()
        if self.failing:
            raise RuntimeError("the launch failed")
        return token

    def complete(self, launched):
        self.note("complete")
        if self.completion_failing:
            raise RuntimeError("the completion failed")
        from array import array
        cumulative = None if self.cumulative_probs is None else array('d', self.cumulative_probs)
        return ([launched], [1], None, None, None, None, None, None, cumulative, [0])

    def note_committed(self, launched):
        self.note("note_committed")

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

/// The data plane of a rank that joined no shared L2 pool.
fn start(plane: &Py<PyAny>) -> PythonDataPlane {
    let (plane, shared_l2_handle) = Python::attach(|py| {
        let shared_l2_handle = Py::new(py, crate::shared_l2::Handle::new()).unwrap();
        (plane.clone_ref(py), shared_l2_handle)
    });
    PythonDataPlane::start(plane, None, None, false, shared_l2_handle).unwrap()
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

fn set(plane: &Py<PyAny>, name: &str, value: i64) {
    Python::attach(|py| plane.setattr(py, name, value).unwrap());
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
        ["guard enter", "complete", "poll_cache_events", "guard exit"]
    );
    let forward_thread = calls
        .iter()
        .find(|(name, _)| name == "enter_forward_thread")
        .unwrap()
        .1;
    assert_ne!(forward_thread, control);
    assert_eq!(
        on(forward_thread),
        [
            "enter_forward_thread",
            "execute",
            "note_committed",
            "release",
            "exit_forward_thread"
        ]
    );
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
    set(&plane, "held", 101);
    let mut data_plane = start(&plane);
    let first = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    // The forward thread will sit in this launch until released.
    let second = data_plane
        .execute(scheduler.next_execution_plan(true, false), &dispatch)
        .unwrap()
        .unwrap();
    // A commit queued behind it would wait forever; release the held
    // launch after a while regardless, and fail the test then.
    let (cancel, cancelled) = mpsc::channel::<()>();
    let held = Python::attach(|py| plane.clone_ref(py));
    let watchdog = thread::spawn(move || {
        let timed_out = cancelled.recv_timeout(Duration::from_secs(10)).is_err();
        Python::attach(|py| held.getattr(py, "unblock")?.call_method0(py, "set")).unwrap();
        timed_out
    });
    assert_eq!(data_plane.complete(first).unwrap().output_tokens, [100]);
    cancel.send(()).unwrap();
    assert!(
        !watchdog.join().unwrap(),
        "the commit waited for the launch"
    );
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
        PythonDataPlane::start(plane, None, None, false, handle).unwrap()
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
