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

//! Deferred decode allocation's one link between the scheduler and the
//! transfer peers: a Prefill scheduler's plans go through the data plane to
//! a Prefill peer, and a Decode peer hears of a request when the plan
//! carrying its prompt's last chunk is handed to the device.

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use ts_control::batch_rows;
use ts_pd::{BootstrapInfo, PdEvent, TransferPeer};
use ts_scheduler::{ExecutionPlan, ForwardEvent, ForwardEventKind, RequestSpec};

use super::*;
use crate::pd::Streams;

#[path = "../../../../ts-pd/src/tests_support.rs"]
mod native;
#[path = "../../../../ts-pd/tests/support/mod.rs"]
mod support;

#[test]
fn a_python_outbox_can_outlive_the_native_peer() {
    interpreter();
    let library = native::NativeLibrary::new();
    let arena = vec![0u8; support::BYTES];
    let address = arena.as_ptr() as usize;
    let mut shutdown = crate::pd::Shutdown::default();
    let (outbox, peers) = Python::attach(|py| -> PyResult<_> {
        let locals = PyDict::new(py);
        locals.set_item("library", library.path().to_str().unwrap())?;
        locals.set_item("address", address)?;
        locals.set_item("size", arena.len())?;
        let layout = support::layout(Some(address as u64));
        locals.set_item("layout", pyo3::types::PyBytes::new(py, layout.as_bytes()))?;
        py.run(
            pyo3::ffi::c_str!(
                "from types import SimpleNamespace as Settings
peer = Settings(mode='decode',
    settings=Settings(library=library, local_ip='127.0.0.1', protocol='rdma',
        ib_device='', regions=[(address, size)], engine_rank=0),
    role_settings=Settings(arena_base=address, layout=layout, tp_size=1, tp_rank=0,
        waiting_timeout_s=10.0, retirement_timeout_s=None, heartbeat_interval_s=1.0,
        heartbeat_max_failures=2, ready_write_tasks=0,
        ready_control_port=None, ready_control_key=None))
bootstrap = Settings(transfer_peer=peer, epd_receive=None)"
            ),
            Some(&locals),
            None,
        )?;
        let outbox = Py::new(py, crate::pd::Outbox::new())?;
        let peers = crate::pd::start(
            py,
            &locals.get_item("bootstrap")?.unwrap(),
            &outbox.borrow(py),
            &mut shutdown,
            None,
        )?;
        outbox.bind(py).call_method0("release_registration")?;
        Ok((outbox, peers))
    })
    .unwrap();
    drop(peers);
    let (done, completion) = std::sync::mpsc::channel();
    let waiter = thread::spawn(move || {
        shutdown.wait();
        let _ = done.send(());
    });
    let completed_with_python_alive = completion.recv_timeout(Duration::from_secs(5));
    let rejected = Python::attach(|py| {
        let error = outbox.bind(py).call_method0("release_registration").err();
        drop(outbox);
        error.is_some_and(|e| {
            e.is_instance_of::<PyRuntimeError>(py)
                && e.to_string().contains("the host's PD peer is not running")
        })
    });
    waiter.join().unwrap();
    assert!(completed_with_python_alive.is_ok());
    assert!(rejected);
}

/// A Prefill scheduler configured by `device_pages`, `token_budget`, and
/// `deferred` decode allocation (16-token pages).
const PREFILL_SCHEDULER: &str = r#"
import tokenspeed_scheduler as ts

cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.P
cfg.decode_allocation_policy = (
    ts.SchedulerConfig.DecodeAllocationPolicy.Deferred
    if deferred else ts.SchedulerConfig.DecodeAllocationPolicy.Early
)
cfg.prefix_granularity = 16
cfg.max_scheduled_tokens = token_budget
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = device_pages
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.cache_groups = [
    ts.CacheGroupConfig(
        group_id="history",
        block_granularity=16,
        total_pages=device_pages,
        transfer_policy=ts.CacheTransferPolicy.FullSuffix,
        attn_kind=ts.AttnKind.Full,
    )
]
result = ts.Scheduler(cfg)
"#;

fn prefill_scheduler(device_pages: i32, token_budget: i32, deferred: bool) -> Scheduler {
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("device_pages", device_pages).unwrap();
        globals.set_item("token_budget", token_budget).unwrap();
        globals.set_item("deferred", deferred).unwrap();
        py.run(
            &CString::new(PREFILL_SCHEDULER).unwrap(),
            Some(&globals),
            None,
        )
        .unwrap_or_else(|error| panic!("{}", describe(py, &error)));
        Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
    })
}

#[test]
fn a_decode_peer_hears_of_a_prompt_when_the_plan_with_its_last_chunk_reaches_the_device() {
    interpreter();
    let library = native::NativeLibrary::new();
    let (source, destination) = (support::pattern(), vec![0; support::BYTES]);
    let mut pair = support::pair_on_port(
        library.path().to_owned(),
        &source,
        &destination,
        Duration::from_secs(60),
        None,
        0,
        "deferred",
    );
    let (mut mesh, group) = support::single_rank();
    let streams = Arc::new(Streams::Prefill(pair.prefill_outbox.clone()));
    let (plane, _) = plane();
    // The rank joined no shared L2 pool.
    let shared_l2_handle =
        Python::attach(|py| Py::new(py, crate::shared_l2::Handle::new()).unwrap());
    let mut data_plane =
        PythonDataPlane::start(plane, Some(streams.clone()), None, false, shared_l2_handle)
            .unwrap();
    let mut scheduler = prefill_scheduler(64, 64, true);
    let event = |kind, rid: &str, tokens| ForwardEvent {
        kind,
        request_id: rid.to_owned(),
        tokens,
        spec_candidate_ids: Vec::new(),
        reserve_num_tokens: 0,
        bootstrap_token: -1,
    };
    // The plan's rows, with the tokens each feeds.
    let rows = |plan: &ExecutionPlan| {
        let batch = plan.forward_batches().remove(0);
        batch
            .request_ids
            .into_iter()
            .zip(batch.input_lengths)
            .collect::<Vec<_>>()
    };
    // The loop hands a plan with a batch to the device and commits it.
    let mut launch = |plan: ExecutionPlan| {
        let batch = plan.forward_batches().remove(0);
        let dispatch = Dispatch {
            forward: Some(&batch),
            ..Dispatch::default()
        };
        let forward = data_plane.execute(plan, &dispatch).unwrap().unwrap();
        data_plane.complete(forward).unwrap();
    };

    // A one-page prompt and a ten-page one arrive on both nodes: the Decode
    // peer announces each while the Prefill scheduler admits it locally.
    for (rid, room, tokens) in [("short", 1, 16), ("long", 2, 160)] {
        let bootstrap = BootstrapInfo {
            room,
            ..pair.bootstrap.clone()
        };
        pair.decode.register(rid, &bootstrap).unwrap();
        pair.prefill.register(rid, &bootstrap).unwrap();
        scheduler
            .submit_requests(&[RequestSpec {
                admission_id: 0,
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: Vec::new(),
                peer_holder: String::new(),
                request_id: rid.to_owned(),
                tokens: (0..tokens).map(|t| 1000 * room as i32 + t).collect(),
                max_new_tokens: 4,
                max_cached_prefix_tokens: i32::MAX,
                imported_ready: false,
            }])
            .unwrap();
    }
    // What the Decode peer reports first, within `wait`.
    let mut reports = |wait: Duration| {
        let deadline = Instant::now() + wait;
        loop {
            let events = pair.decode.poll(&mut mesh, &group).unwrap();
            if !events.is_empty() || Instant::now() >= deadline {
                return events;
            }
            thread::sleep(Duration::from_millis(5));
        }
    };
    let (quiet, soon) = (Duration::from_millis(200), Duration::from_secs(30));
    assert_eq!(reports(quiet), []);

    // The whole short prompt beside the long one's first chunk: only the
    // short one holds all its pages.
    let plan = scheduler.next_execution_plan(true, false);
    assert_eq!(
        rows(&plan),
        [("short".to_owned(), 16), ("long".to_owned(), 48)]
    );
    launch(plan);
    assert_eq!(reports(soon), [PdEvent::Bootstrapped("short".to_owned())]);
    assert_eq!(reports(quiet), []);
    // A middle chunk.
    scheduler
        .advance(&[event(ForwardEventKind::ExtendResult, "long", vec![])])
        .unwrap();
    let plan = scheduler.next_execution_plan(true, false);
    assert_eq!(rows(&plan), [("long".to_owned(), 64)]);
    launch(plan);
    assert_eq!(reports(quiet), []);
    // The last chunk: a round that launches no forward tells no one, the
    // launch does.
    scheduler
        .advance(&[event(ForwardEventKind::ExtendResult, "long", vec![])])
        .unwrap();
    let plan = scheduler.next_execution_plan(true, false);
    assert_eq!(rows(&plan), [("long".to_owned(), 48)]);
    streams.before_execute(&plan, false).unwrap();
    assert_eq!(reports(quiet), []);
    launch(plan);
    assert_eq!(reports(soon), [PdEvent::Bootstrapped("long".to_owned())]);
    assert_eq!(reports(quiet), []);
}

#[test]
fn completed_prefill_kv_does_not_wait_for_the_forward_thread() {
    interpreter();
    let library = native::NativeLibrary::new();
    let (source, destination) = (support::pattern(), vec![0; support::BYTES]);
    let mut pair = support::pair(
        library.path().to_owned(),
        &source,
        &destination,
        Duration::from_secs(10),
    );
    let (mut mesh, group) = support::single_rank();
    let rid = "ready";
    let bootstrap = BootstrapInfo {
        room: 1,
        ..pair.bootstrap.clone()
    };
    pair.prefill.register(rid, &bootstrap).unwrap();
    pair.decode.register(rid, &bootstrap).unwrap();
    assert_eq!(
        support::next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    let mut admission = support::admission(rid);
    admission.input_lengths[0] = 16;
    admission.prefill_lengths[0] = 16;
    pair.decode_outbox.stage_remote_prefill(admission).unwrap();
    pair.decode_outbox.hand_over_remote_prefill().unwrap();
    assert_eq!(
        support::next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );

    let (base, _) = plane();
    let plane = Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("Base", base.bind(py).get_type()).unwrap();
        py.run(
            &CString::new(
                r#"
class BlockingForwardPlane(Base):
    def execute(self, plan, *args):
        if not plan.forward or not plan.forward[0].request_ids:
            return None
        return super().execute(plan, *args)

    def note_committed(self, launched):
        super().note_committed(launched)
        self.unblock.wait()
"#,
            )
            .unwrap(),
            Some(&globals),
            None,
        )
        .unwrap();
        globals
            .get_item("BlockingForwardPlane")
            .unwrap()
            .unwrap()
            .call0()
            .unwrap()
            .unbind()
    });
    let shared_l2_handle =
        Python::attach(|py| Py::new(py, crate::shared_l2::Handle::new()).unwrap());
    let mut data_plane = PythonDataPlane::start(
        Python::attach(|py| plane.clone_ref(py)),
        Some(Arc::new(Streams::Prefill(pair.prefill_outbox.clone()))),
        None,
        false,
        shared_l2_handle,
    )
    .unwrap();
    let mut scheduler = prefill_scheduler(3, 16, false);
    scheduler
        .submit_requests(&[RequestSpec {
            admission_id: 0,
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: Vec::new(),
            peer_holder: String::new(),
            request_id: rid.to_owned(),
            tokens: (0..16).collect(),
            max_new_tokens: 4,
            max_cached_prefix_tokens: i32::MAX,
            imported_ready: false,
        }])
        .unwrap();
    scheduler
        .advance(&[ForwardEvent {
            kind: ForwardEventKind::PdBootstrapped,
            request_id: rid.to_owned(),
            tokens: Vec::new(),
            spec_candidate_ids: Vec::new(),
            reserve_num_tokens: 0,
            bootstrap_token: -1,
        }])
        .unwrap();
    let first_plan = scheduler.next_execution_plan(true, false);
    let first_batch = first_plan.forward_batches().remove(0);
    let first = data_plane
        .execute(
            first_plan,
            &Dispatch {
                forward: Some(&first_batch),
                ..Dispatch::default()
            },
        )
        .unwrap()
        .unwrap();

    // Hold forward-thread bookkeeping after the GPU stand-in completes.
    let (cancel, cancelled) = std::sync::mpsc::channel::<()>();
    let held = Python::attach(|py| plane.clone_ref(py));
    let watchdog = thread::spawn(move || {
        let timed_out = cancelled.recv_timeout(Duration::from_secs(10)).is_err();
        Python::attach(|py| held.getattr(py, "unblock")?.call_method0(py, "set")).unwrap();
        timed_out
    });
    let token = data_plane.complete(first).unwrap().output_tokens[0];
    scheduler
        .advance(&[ForwardEvent {
            kind: ForwardEventKind::ExtendResult,
            request_id: rid.to_owned(),
            tokens: vec![token],
            spec_candidate_ids: Vec::new(),
            reserve_num_tokens: 0,
            bootstrap_token: token,
        }])
        .unwrap();
    let plan = scheduler.next_execution_plan(true, false);
    assert!(
        !plan.needs_device(),
        "a remote-decode-only plan should not enter the forward queue"
    );
    let remote_decode = plan.remote_decode_transfer().unwrap();
    let source_page = remote_decode.block_tables[0].blocks[0] as usize;
    pair.prefill
        .send_remote_decode(batch_rows(remote_decode))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut landed = false;
    while Instant::now() < deadline && !landed {
        landed = pair
            .decode
            .poll(&mut mesh, &group)
            .unwrap()
            .iter()
            .any(|event| matches!(event, PdEvent::RemotePrefillDone(_)));
        thread::sleep(Duration::from_millis(5));
    }
    cancel.send(()).unwrap();
    assert!(
        !watchdog.join().unwrap(),
        "native publication waited for the forward thread"
    );
    assert!(landed, "completed KV waited for the forward thread");
    for base in [0, 2048] {
        assert_eq!(
            &destination[base + 512..base + 1024],
            &source[base + source_page * 512..base + (source_page + 1) * 512]
        );
    }
}
