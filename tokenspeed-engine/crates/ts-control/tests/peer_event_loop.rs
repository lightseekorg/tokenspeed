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

//! CPU `EventLoop` regression tests for peer prefix sharing scheduler-lock and
//! hard-pin invariants.

use std::{
    collections::{HashMap, VecDeque},
    ffi::CString,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex as StdMutex, Once,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use pyo3::{prelude::*, types::PyDict};
use ts_collective::{Group, Listener, Mesh};
use ts_control::{
    batch_log::BatchLogConfig,
    control::ControlConfig,
    eplb::SlotMoves,
    event_loop::{
        DataPlane, DataPlaneError, Dispatch, DpRound, EventLoop, Frontend, Load, LoopConfig,
        LoopError, Ranks, SpeculativeLanding, Subsystems,
    },
    ingress::{Admission, IngressLimits, LogprobServability},
    output::{ForwardResult, OutputProcessor, RequestLogConfig, Role, StreamedOutput},
    peer::{
        geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
        landing::Timeouts,
        push::{PagePusher, PushItem},
        read::Arena,
        registered::{Member, Replica},
        Peer, PeerListener, PeerSettings, PeerTransfers, PreparedRegistration, Registration,
        RegistrationGeometry,
    },
};
use ts_pd::{BootstrapInfo, LandedItems, PdError, PdEvent, TransferPeer};
use ts_scheduler::{CacheEvent, CacheEventKind, CacheOpKind, ExecutionPlan, Scheduler};
use ts_wire::{
    control::{
        FlushCacheReqInput, IsSchedulerPausedReqInput, ProfileReq, ReleaseMemoryOccupationReqInput,
        ResumeMemoryOccupationReqInput, ResumeSchedulerReqInput, UpdateWeightsFromMooncakeReqInput,
    },
    ControlOutput, ControlRequest, EngineRequest, SamplingParams, TokenizedGenerateReqInput,
};

const PAGE: i32 = 16;
const PAGE_BYTES: u64 = 64;
const PAGES: usize = 65;

fn interpreter() {
    static START: Once = Once::new();
    START.call_once(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
        Python::attach(|py| {
            let m = ts_scheduler::python_module(py).unwrap();
            let sys = py.import("sys").unwrap();
            sys.getattr("modules")
                .unwrap()
                .set_item("tokenspeed_scheduler.tokenspeed_scheduler_ext", m)
                .unwrap();
            let pkg = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../tokenspeed-scheduler/python"
            );
            sys.getattr("path")
                .unwrap()
                .call_method1("insert", (0, pkg))
                .unwrap();
        });
    });
}

fn configured_peer_scheduler(name: &str, incarnation: u64, role: &str) -> Scheduler {
    interpreter();
    Python::attach(|py| {
        let code = format!(
            "import tokenspeed_scheduler as ts\n\
             cfg = ts.SchedulerConfig()\n\
             cfg.role = ts.SchedulerConfig.Role.{role}\n\
             cfg.prefix_granularity = {PAGE}; cfg.max_scheduled_tokens = 256\n\
             cfg.max_batch_size = 8; cfg.max_resident_requests = 8\n\
             cfg.num_device_pages = {PAGES}; cfg.num_snapshot_pages = 1; cfg.disable_l2_cache = False; cfg.num_host_pages = {PAGES}; cfg.host_group_packing = [1]; cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack\n\
             cfg.cache_groups = [ts.CacheGroupConfig(group_id='full_attention', block_granularity={PAGE}, \
               total_pages={PAGES}, attn_kind=ts.AttnKind.Full, transfer_policy=ts.CacheTransferPolicy.FullSuffix)]\n\
             cfg.peer_config = ts.PeerConfig(name='{name}', incarnation={incarnation}, max_leases=16, \
               lookup_timeout_us=2_000_000, \
               min_fetch_tokens={PAGE}, landing_tier=ts.PeerLandingTier.Host, \
               max_host_landing_bytes=64 * {PAGE_BYTES}, host_block_bytes=[{PAGE_BYTES}], host_rank_count=1, host_ready_timeout_us=1_000_000, versioned_shards=True)\n\
             result = ts.Scheduler(cfg)\n"
        );
        let g = PyDict::new(py);
        py.run(&CString::new(code).unwrap(), Some(&g), None)
            .unwrap();
        Scheduler::from_python(&g.get_item("result").unwrap().unwrap()).unwrap()
    })
}

struct NoPushes;
impl PagePusher for NoPushes {
    fn push(
        &self,
        _: (u64, u64, u64),
        _: &str,
        _: &str,
        _: Duration,
        _: Vec<PushItem>,
    ) -> Result<(), String> {
        Err("no pushes".into())
    }
}

fn rank_geometry(base: u64) -> RankGeometry {
    RankGeometry {
        session: "local".into(),
        device: vec![DeviceField {
            group_id: 0,
            field_id: "layer.0.kv".into(),
            address: base,
            page_stride: PAGE_BYTES,
            bytes: PAGE_BYTES,
        }],
        host: Some(HostPool {
            address: base + PAGES as u64 * PAGE_BYTES,
            groups: vec![HostGroup {
                parent_bytes: PAGE_BYTES,
                packing: 1,
                block_bytes: PAGE_BYTES,
                field_offsets: vec![("layer.0.kv".into(), 0)],
            }],
        }),
        push: None,
    }
}

fn peer_settings(name: &str) -> PeerSettings {
    PeerSettings {
        name: name.to_owned(),
        incarnation: 1,
        deployment_id: "deployment".into(),
        weight_version: "v1".into(),
        timeouts: Timeouts {
            answer_us: 1_000_000,
            quarantine_us: 5_000_000,
            push_us: 10_000_000,
        },
        record_lifetime: Duration::from_secs(10),
    }
}

fn loop_config(in_flight_depth: usize) -> LoopConfig {
    let kv = (PAGES - 1) as i64;
    LoopConfig {
        in_flight_depth,
        required_draft_width: None,
        limits: IngressLimits {
            vocab_size: 100_000,
            eos_token_ids: Vec::new(),
            top_k_exclusive_max: Some(ts_control::sampling::TOP_K_FUSED_MAX),
            max_model_len: 4096,
            max_req_input_len: 4000,
            enable_output_logprobs: false,
            requires_bootstrap: false,
            multimodal: false,
            grammar: false,
            reasoning: None,
            reasoning_usage: None,
            logprobs: LogprobServability {
                supports_prompt_logprobs: true,
                logprob_order: "torch".into(),
                blockwise_logprob_order: false,
                full_vocab_top_k: 0,
                pipeline_parallel: false,
                disaggregated: false,
                computes_prompt_logprobs: true,
            },
        },
        kv_total_pages: kv,
        kv_token_capacity: kv * i64::from(PAGE),
        ngram_context_len: 0,
        request_token_history: false,
        request_token_history_lookback: None,
        controls: ControlConfig {
            backup_device_kv: false,
            release_host_cache_on_sleep: false,
            release_snapshot_on_sleep: false,
            memory_saver: true,
            replica_memory_transitions: false,
            memory_regions: vec!["kv_cache".into(), "weights".into()],
            shared_weight_version: None,
            allow_reload_forward: true,
        },
        batch_log: BatchLogConfig {
            enabled: false,
            decode_log_interval: 40,
            num_total_pages: kv,
            spec_num_steps: 0,
            dp_rank: 0,
            disaggregated: false,
            cache_state_group_ids: Vec::new(),
            log_spec_accept_lengths: false,
        },
        kv_events: false,
        epd_admission: None,
        epd_receive_enabled: false,
        eager_grammar: false,
        prefill_delay: None,
    }
}

#[derive(Default)]
struct FrontendState {
    inbox: StdMutex<VecDeque<EngineRequest>>,
    finished: StdMutex<HashMap<String, StreamedOutput>>,
    replies: StdMutex<Vec<ControlOutput>>,
}
impl FrontendState {
    fn push(&self, req: EngineRequest) {
        self.inbox.lock().unwrap().push_back(req);
    }
    fn wait_finished(&self, rid: &str) -> &'static str {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(5) {
            if let Some(output) = self.finished.lock().unwrap().get(rid) {
                return output.finish_reason.unwrap();
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for {rid}");
    }
    fn wait_replies(&self, count: usize) -> Vec<ControlOutput> {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(5) {
            let r = self.replies.lock().unwrap();
            if r.len() >= count {
                return r.clone();
            }
            drop(r);
            thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for {count} replies");
    }
}

struct ChannelFrontend {
    state: Arc<FrontendState>,
}
impl Frontend for ChannelFrontend {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        let mut items: Vec<_> = self.state.inbox.lock().unwrap().drain(..).collect();
        if items.is_empty() {
            if let Some(w) = wait {
                thread::sleep(w.min(Duration::from_millis(2)));
                items.extend(self.state.inbox.lock().unwrap().drain(..));
            }
        }
        items
    }
    fn closed(&self) -> bool {
        false
    }
    fn send(&mut self, outputs: Vec<StreamedOutput>, _: Load) {
        let mut fin = self.state.finished.lock().unwrap();
        for o in outputs {
            if o.finish_reason.is_some() {
                fin.insert(o.rid.clone(), o);
            }
        }
    }
    fn reply(&mut self, output: ControlOutput) {
        self.state.replies.lock().unwrap().push(output);
    }
}

#[derive(Default)]
struct MemoryProbe(StdMutex<Vec<&'static str>>);

impl MemoryProbe {
    fn mark(&self, event: &'static str) {
        self.0.lock().unwrap().push(event);
    }

    fn events(&self) -> Vec<&'static str> {
        self.0.lock().unwrap().clone()
    }
}

struct TestRegistration {
    probe: Arc<MemoryProbe>,
    layouts: VecDeque<Arc<Replica>>,
    fail: bool,
    wait_for: Option<mpsc::Receiver<()>>,
}

impl Registration for TestRegistration {
    fn release(&mut self) -> Result<(), String> {
        self.probe.mark("unregister");
        Ok(())
    }

    fn prepare(&mut self, _: RegistrationGeometry) -> Result<PreparedRegistration, String> {
        self.probe.mark("register");
        if let Some(wait) = self.wait_for.take() {
            wait.recv_timeout(Duration::from_secs(5))
                .expect("registration test never released the delayed rank");
        }
        if self.fail {
            return Err("induced peer registration failure".into());
        }
        let layout = self
            .layouts
            .pop_front()
            .ok_or_else(|| "test has no further restored layout".into())?;
        Ok(PreparedRegistration {
            layout,
            reused_engine: false,
        })
    }
}

fn release_kv() -> EngineRequest {
    release_regions(&["kv_cache"])
}

fn release_regions(tags: &[&str]) -> EngineRequest {
    EngineRequest::Control(Box::new(ControlRequest::ReleaseMemoryOccupation(
        ReleaseMemoryOccupationReqInput {
            tags: Some(tags.iter().map(|&tag| tag.to_owned()).collect()),
            transition_id: Some("release".into()),
            rid: None,
            http_worker_ipc: None,
        },
    )))
}

fn resume_kv() -> EngineRequest {
    resume_regions(&["kv_cache"])
}

fn resume_regions(tags: &[&str]) -> EngineRequest {
    EngineRequest::Control(Box::new(ControlRequest::ResumeMemoryOccupation(
        ResumeMemoryOccupationReqInput {
            tags: Some(tags.iter().map(|&tag| tag.to_owned()).collect()),
            transition_id: Some("resume".into()),
            rid: None,
            http_worker_ipc: None,
        },
    )))
}

fn resume_scheduler() -> EngineRequest {
    EngineRequest::Control(Box::new(ControlRequest::ResumeScheduler(
        ResumeSchedulerReqInput {
            rid: None,
            http_worker_ipc: None,
        },
    )))
}

fn query_scheduler_pause() -> EngineRequest {
    EngineRequest::Control(Box::new(ControlRequest::IsSchedulerPaused(
        IsSchedulerPausedReqInput {
            rid: None,
            http_worker_ipc: None,
        },
    )))
}

#[derive(Default)]
struct DeviceHooks {
    peer_fence: Option<ts_control::peer::PeerFence>,
    memory: Option<Arc<MemoryProbe>>,
    async_complete: bool,
    complete_ready: Option<Arc<AtomicBool>>,
    fail_complete_ready: Option<Arc<AtomicBool>>,
    events: Option<Arc<StdMutex<Vec<String>>>>,
    hold_state_commits: Option<Arc<AtomicBool>>,
    saw_state_commit: Option<Arc<AtomicBool>>,
    hold_copy_forward: Option<Arc<AtomicBool>>,
    saw_copy_forward: Option<Arc<AtomicBool>>,
    forward_count: Option<Arc<AtomicU64>>,
}
struct HookedDevice {
    gen: HashMap<String, i32>,
    acks: Vec<CacheEvent>,
    held_state_commits: Vec<CacheEvent>,
    hooks: Arc<DeviceHooks>,
}
impl DataPlane for HookedDevice {
    type Pending = ForwardResult;
    fn admit(&mut self, reqs: &[Admission]) -> Result<(), DataPlaneError> {
        for r in reqs {
            self.gen.insert(r.rid.clone(), 0);
        }
        Ok(())
    }
    fn execute(
        &mut self,
        plan: ExecutionPlan,
        d: &Dispatch<'_>,
    ) -> Result<Option<ForwardResult>, DataPlaneError> {
        if plan.has_pages_to_copy() {
            if let Some(saw) = &self.hooks.saw_copy_forward {
                saw.store(true, Ordering::Release);
            }
        }
        if let Some(fence) = &self.hooks.peer_fence {
            if !plan.peer_fetches().is_empty() {
                fence.ready();
            }
        }
        let hold_state_commits = self
            .hooks
            .hold_state_commits
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire));
        for op in plan.cache_ops() {
            let kind = match op.kind {
                CacheOpKind::WriteBack => CacheEventKind::WriteBackDone,
                CacheOpKind::LoadBack => CacheEventKind::LoadBackDone,
                CacheOpKind::SnapshotStore => CacheEventKind::SnapshotDone,
                CacheOpKind::SnapshotRestore => CacheEventKind::RestoreDone,
                CacheOpKind::StateCommit => {
                    if let Some(saw) = &self.hooks.saw_state_commit {
                        saw.store(true, Ordering::Release);
                    }
                    CacheEventKind::StateCommitDone
                }
                _ => unreachable!(),
            };
            let event = CacheEvent {
                kind,
                op_id: op.op_id,
            };
            if op.kind == CacheOpKind::StateCommit && hold_state_commits {
                self.held_state_commits.push(event);
            } else {
                self.acks.push(event);
            }
        }
        let Some(b) = d.forward else {
            return Ok(None);
        };
        if let Some(count) = &self.hooks.forward_count {
            count.fetch_add(1, Ordering::AcqRel);
        }
        if let Some(log) = &self.hooks.events {
            let mut entries = log.lock().unwrap();
            for rid in &b.request_ids {
                entries.push(format!("execute:{rid}"));
            }
        }
        let mut res = ForwardResult::default();
        for rid in &b.request_ids {
            let g = self.gen.entry(rid.clone()).or_default();
            *g += 1;
            res.output_tokens.push(1000 + *g - 1);
            res.output_lengths.push(1);
        }
        res.output_logprobs = Some(vec![-1.0; res.output_tokens.len()]);
        Ok(Some(res))
    }
    fn wait_for_completion(
        &self,
        _p: &ForwardResult,
        timeout: Duration,
    ) -> Result<bool, DataPlaneError> {
        if self
            .hooks
            .saw_copy_forward
            .as_ref()
            .is_some_and(|saw| saw.load(Ordering::Acquire))
            && self
                .hooks
                .hold_copy_forward
                .as_ref()
                .is_some_and(|hold| hold.load(Ordering::Acquire))
        {
            thread::sleep(timeout.min(Duration::from_millis(2)));
            return Ok(false);
        }
        Ok(true)
    }
    fn supports_async_complete(&self) -> bool {
        self.hooks.async_complete
    }
    fn is_complete_ready(&self, _: &ForwardResult) -> Result<bool, DataPlaneError> {
        if self
            .hooks
            .fail_complete_ready
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(DataPlaneError("injected forward failure".into()));
        }
        Ok(self
            .hooks
            .complete_ready
            .as_ref()
            .is_none_or(|flag| flag.load(Ordering::Acquire)))
    }
    fn complete(&mut self, p: ForwardResult) -> Result<ForwardResult, DataPlaneError> {
        Ok(p)
    }
    fn poll_cache_events(&mut self) -> Result<Vec<CacheEvent>, DataPlaneError> {
        let mut ready = std::mem::take(&mut self.acks);
        if !self
            .hooks
            .hold_state_commits
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            ready.append(&mut self.held_state_commits);
        }
        Ok(ready)
    }
    fn replay_retirement_enabled(&self) -> bool {
        false
    }
    fn poll_replay_retirement(&mut self) -> Result<u64, DataPlaneError> {
        Ok(0)
    }
    fn release(&mut self, rids: &[String], _: Option<u64>) -> Result<(), DataPlaneError> {
        if let Some(log) = &self.hooks.events {
            let mut entries = log.lock().unwrap();
            for r in rids {
                entries.push(format!("release:{r}"));
            }
        }
        for r in rids {
            self.gen.remove(r);
        }
        Ok(())
    }
    fn land(
        &mut self,
        _: Option<SpeculativeLanding>,
        _: Option<i32>,
    ) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn idle_forward(&mut self, _: &DpRound) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn check_weight_update(
        &mut self,
        _: &ControlRequest,
    ) -> Result<(bool, String), DataPlaneError> {
        Ok((true, "ok".into()))
    }
    fn update_weights(&mut self, _: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        if let Some(probe) = &self.hooks.memory {
            probe.mark("weight load");
        }
        Ok((true, "ok".into()))
    }
    fn commit_weight_update(&mut self, _: bool) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn profile(&mut self, _: &ProfileReq) -> Result<(bool, String), DataPlaneError> {
        Ok((true, "ok".into()))
    }
    fn check_memory_transition(
        &mut self,
        _tags: &[String],
        _release: bool,
    ) -> Result<(bool, String), DataPlaneError> {
        assert!(self.hooks.memory.is_some());
        Ok((true, String::new()))
    }
    fn release_memory(&mut self, _: &[String]) -> Result<(), DataPlaneError> {
        if let Some(probe) = &self.hooks.memory {
            probe.mark("unmap");
        }
        Ok(())
    }
    fn reload_forward(&mut self, _: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        Ok((true, "ok".into()))
    }
    fn resume_memory(&mut self, _: &[String]) -> Result<(), DataPlaneError> {
        if let Some(probe) = &self.hooks.memory {
            probe.mark("remap");
        }
        Ok(())
    }
    fn describe_resumed_peer_cache(
        &mut self,
        _: &str,
    ) -> Result<RegistrationGeometry, DataPlaneError> {
        let probe = self.hooks.memory.as_ref().expect("remappable test");
        probe.mark("fenced");
        // Geometry is supplied to the fake native registration, which returns its layout.
        Ok(RegistrationGeometry {
            device: Vec::new(),
            host: None,
            regions: Vec::new(),
            contract: Vec::new(),
            host_bounds: Vec::new(),
            semantic: [9; 32],
        })
    }
    fn finish_memory_resume(&mut self) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn attach_grammars(&mut self, _: &[(String, u64, Vec<i32>)]) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn epd_publish(&mut self, _: &[LandedItems]) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn epd_rebuild(&mut self, _: &[(String, Vec<usize>)]) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn epd_released(&mut self) -> Result<Vec<usize>, DataPlaneError> {
        Ok(Vec::new())
    }
    fn snapshot_expert_load(&mut self) -> Result<ts_control::eplb::ExpertLoad, DataPlaneError> {
        Ok((Vec::new(), Vec::new(), Vec::new()))
    }
    fn set_expert_recording(&mut self, _: bool) -> Result<(), DataPlaneError> {
        Ok(())
    }
    fn apply_expert_placement(
        &mut self,
        _: &[usize],
        _: &[Vec<i32>],
        _: &[SlotMoves],
    ) -> Result<(), DataPlaneError> {
        Ok(())
    }
}

fn add_req(rid: &str, tokens: Vec<i32>, max_new: i64) -> EngineRequest {
    EngineRequest::Add(Box::new(TokenizedGenerateReqInput {
        input_ids: Some(tokens),
        stream: true,
        ..TokenizedGenerateReqInput::new(
            rid,
            SamplingParams {
                max_new_tokens: Some(max_new),
                ..Default::default()
            },
        )
    }))
}

#[allow(clippy::too_many_arguments)]
fn spawn_rank(
    rank: usize,
    listener: Listener,
    addrs: Vec<String>,
    rep_ranks: Vec<usize>,
    dp_ranks: Option<Vec<usize>>,
    sched: Arc<Mutex<Scheduler>>,
    fe: Option<Arc<FrontendState>>,
    hooks: Arc<DeviceHooks>,
    peer: Option<Peer>,
    transfer: Option<Box<dyn TransferPeer + Send>>,
    depth: usize,
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<Result<(), LoopError>> {
    thread::spawn(move || {
        let mesh = Mesh::connect(rank, listener, &addrs, Duration::from_secs(10)).unwrap();
        let outputs = OutputProcessor::new(
            None,
            1,
            None,
            if transfer.is_some() {
                Role::Prefill
            } else {
                Role::Plain
            },
            false,
            RequestLogConfig {
                is_reporting_rank: false,
                include_finish_stats: false,
            },
            false,
            None,
        );
        let mut config = loop_config(depth);
        config.limits.requires_bootstrap = transfer.is_some();
        if hooks.memory.is_some() {
            config.controls.replica_memory_transitions = true;
            config.controls.memory_regions.push("acl_graph".into());
            config.controls.shared_weight_version = peer.as_ref().map(|_| "v1".into());
            config.controls.allow_reload_forward = false;
        }
        let mut ev = EventLoop::new(
            sched,
            HookedDevice {
                gen: HashMap::new(),
                acks: Vec::new(),
                held_state_commits: Vec::new(),
                hooks,
            },
            fe.map(|state| ChannelFrontend { state }),
            outputs,
            config,
            Ranks {
                mesh,
                replica: Group::new(1, rep_ranks, rank).unwrap(),
                pp: None,
                dp: dp_ranks.map(|r| Group::new(0, r, rank).unwrap()),
                ep: None,
            },
            Subsystems {
                transfer,
                embeddings: None,
                metrics: None,
                kv_events: None,
                eplb: None,
                grammars: None,
                l3_metrics: None,
                l3: None,
                disk: None,
                disk_metrics: None,
                shared_l2: None,
                peer,
            },
        );
        ev.run(&stop)
    })
}

fn test_layout(base: u64, session: &str) -> Arc<Replica> {
    let contract = serde_json::json!({
        "plan": {"prefix_granularity": PAGE, "lcm_block_bytes": PAGE_BYTES, "num_lcm_blocks": PAGES-1,
            "groups": [{"group_id":"full_attention","cache_blocks_per_lcm_block":1,"page_count":PAGES}],
            "planes": [{"plane_id":"kv","bytes_per_lcm_block":PAGE_BYTES,"arena_offset_bytes":0}],
            "fields": [{"group_id":"full_attention","field_id":"layer.0.kv","plane_id":"kv",
                "shape":[PAGE,4],"dtype":"uint8","field_offset_bytes":0,"page_stride_bytes":PAGE_BYTES}],
            "resident_block_bytes":null},
        "group_specs":[{"group_id":"full_attention","attn_kind":"full_history","rows_per_page":PAGE,
            "entry_stride_tokens":1,"sliding_window_tokens":null,"replayable":false,
            "transfer_policy":"full_suffix","shard_count":1}],
        "transfer_schema":{"fields":[]},"field_addresses":null
    });
    let member = Member {
        geometry: RankGeometry {
            session: session.into(),
            ..rank_geometry(base)
        },
        bounds: vec![PAGES as i64],
        disk_bounds: vec![],
        regions: vec![(base, 2 * PAGES as u64 * PAGE_BYTES)],
    };
    let layout = Replica::register(
        [9; 32],
        contract.to_string().as_bytes(),
        &[member.encode(0)],
        true,
    )
    .unwrap();
    Arc::new(layout)
}

#[test]
fn cancelling_a_blocked_peer_read_holds_the_target_and_keeps_the_engine_serving() {
    blocked_peer_read_case(false);
}

#[test]
fn both_arenas_remain_mapped_until_a_blocked_native_read_returns() {
    blocked_peer_read_case(true);
}

fn blocked_peer_read_case(remappable: bool) {
    use ts_control::peer::{geometry::Spans, net::PeerNet, read::PageReader, v1::Message};

    struct BlockedRead {
        arena: Arena,
        entered: mpsc::Sender<()>,
        resume: StdMutex<mpsc::Receiver<()>>,
    }
    impl PageReader for BlockedRead {
        fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
            self.entered.send(()).unwrap();
            self.resume
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .expect("peer read was not released");
            self.arena.read(session, spans)
        }
    }

    // The Decode side supplies only PD control events; the holder and reader
    // run real event loops, including the peer worker and its release protocol.
    struct DecodeRoom {
        incoming: mpsc::Receiver<Vec<PdEvent>>,
        pending: Vec<PdEvent>,
    }
    impl TransferPeer for DecodeRoom {
        fn register(&mut self, rid: &str, _: &BootstrapInfo) -> Result<(), PdError> {
            self.pending.push(PdEvent::Bootstrapped(rid.to_owned()));
            Ok(())
        }
        fn poll(&mut self, _: &mut Mesh, _: &Group) -> Result<Vec<PdEvent>, PdError> {
            self.pending.extend(self.incoming.try_iter().flatten());
            Ok(std::mem::take(&mut self.pending))
        }
        fn record_usage(&mut self, rid: &str, _: i64, _: Option<f64>, _: Option<&[u8]>) {
            self.pending.push(PdEvent::Succeeded(rid.to_owned()));
        }
        fn cancel(&mut self, _: &str) {}
        fn abort_room(&mut self, _: &str, _: u64) {}
        fn has_in_flight(&self) -> bool {
            !self.pending.is_empty()
        }
        fn has_room(&self, _: u64) -> bool {
            false
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let start = |incarnation, base, transport: Arc<dyn PageReader>, pd: Option<DecodeRoom>| {
        let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
        let name = format!("127.0.0.1:{}", pl.port());
        let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(
            &name,
            incarnation,
            if pd.is_some() { "P" } else { "Fused" },
        )));
        let layout = test_layout(base, "local");
        let mut peer = Peer::start(
            PeerSettings {
                incarnation,
                ..peer_settings(&name)
            },
            0,
            layout.clone(),
            Some(pl),
            scheduler.clone(),
            PeerTransfers {
                reader: transport,
                pusher: Arc::new(NoPushes),
            },
            300_000,
        )
        .unwrap();
        let memory = remappable.then(|| Arc::new(MemoryProbe::default()));
        if let Some(probe) = &memory {
            peer.enable_memory_transitions(Box::new(TestRegistration {
                probe: probe.clone(),
                layouts: [layout].into(),
                fail: false,
                wait_for: None,
            }));
        }
        peer.start_versioned_progress(None).unwrap();
        let fe = Arc::new(FrontendState::default());
        let mesh = Listener::bind("127.0.0.1").unwrap();
        let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
        let thread = spawn_rank(
            0,
            mesh,
            vec![addr],
            vec![0],
            None,
            scheduler.clone(),
            Some(fe.clone()),
            Arc::new(DeviceHooks {
                peer_fence: Some(peer.fence()),
                memory: memory.clone(),
                ..DeviceHooks::default()
            }),
            Some(peer),
            pd.map(|pd| Box::new(pd) as Box<dyn TransferPeer + Send>),
            1,
            stop.clone(),
        );
        (name, scheduler, fe, thread, memory)
    };
    let arena = Arena::new(200_000);
    let (holder_name, holder, holder_fe, holder_thread, holder_memory) =
        start(1, 4096, Arc::new(arena.clone()), None);
    let (entered, entered_rx) = mpsc::channel();
    let (resume, resume_rx) = mpsc::channel();
    let (remote, incoming) = mpsc::channel();
    let (_, reader, reader_fe, reader_thread, reader_memory) = start(
        2,
        50_000,
        Arc::new(BlockedRead {
            arena,
            entered,
            resume: StdMutex::new(resume_rx),
        }),
        Some(DecodeRoom {
            incoming,
            pending: Vec::new(),
        }),
    );
    let mut tokens: Vec<i32> = (1..=4 * PAGE).collect();
    holder_fe.push(add_req("seed", tokens.clone(), 1));
    holder_fe.wait_finished("seed");
    tokens.push(91);
    let EngineRequest::Add(mut read) = add_req("read", tokens, 1) else {
        unreachable!()
    };
    read.bootstrap_host = Some("127.0.0.1".into());
    read.bootstrap_port = Some(8998);
    read.bootstrap_room = Some(1);
    read.peer_holder = Some(holder_name.clone());
    read.peer_expected_tokens = Some(4 * PAGE as u64);
    reader_fe.push(EngineRequest::Add(read));
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("peer read never started");

    remote
        .send(vec![
            PdEvent::Failed("read".into()),
            PdEvent::Stopped("read".into()),
        ])
        .unwrap();
    assert_eq!(reader_fe.wait_finished("read"), "abort");
    if remappable {
        reader_fe.push(release_kv());
        holder_fe.push(release_kv());
        let (incoming, replies) = mpsc::channel();
        let discovery = PeerNet::start("127.0.0.1", 0, incoming).unwrap();
        let callback = format!("127.0.0.1:{}", discovery.port());
        // A release queued on the frontend has not closed discovery yet.
        // Wait until the same event loop has entered its drain.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut holder_replies = 0;
        loop {
            holder_fe.push(query_scheduler_pause());
            holder_replies += 1;
            let ControlOutput::IsSchedulerPaused(reply) =
                &holder_fe.wait_replies(holder_replies)[holder_replies - 1]
            else {
                panic!("release answered before the blocked read returned");
            };
            if reply.is_paused {
                break;
            }
            assert!(Instant::now() < deadline, "holder did not enter the drain");
        }
        discovery
            .versioned(&holder_name, &Message::LayoutReq(1, callback.clone()))
            .unwrap();
        assert_eq!(
            replies.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        holder_fe.push(resume_scheduler());
        let cancelled = holder_fe.wait_replies(holder_replies + 2);
        assert!(matches!(&cancelled[holder_replies],
                         ControlOutput::ReleaseMemoryOccupation(reply) if !reply.success));
        assert!(
            matches!(&cancelled[holder_replies + 1], ControlOutput::ResumeScheduler(reply) if reply.success)
        );
        discovery
            .versioned(&holder_name, &Message::LayoutReq(3, callback))
            .unwrap();
        let frames = replies
            .recv_timeout(Duration::from_secs(2))
            .expect("cancelled release did not restore the old layout");
        assert!(matches!(
            Message::decode(&frames[1], true),
            Some(Message::LayoutReply(3, generation, _, _, _)) if generation.epoch == 1
        ));
        assert!(holder_memory.as_ref().unwrap().events().is_empty());
        holder_fe.push(release_kv());

        // Stop the business request and wait beyond the static READ timeout
        // fallback. The holder must keep its earlier grant pinned all the way
        // through the actual native completion.
        let deadline = Instant::now() + Duration::from_millis(550);
        while Instant::now() < deadline {
            assert!(holder.lock().peer_stats().pinned_blocks > 0);
            assert!(reader_memory.as_ref().unwrap().events().is_empty());
            assert!(holder_memory.as_ref().unwrap().events().is_empty());
            thread::sleep(Duration::from_millis(5));
        }
        resume.send(()).unwrap();
        for (frontend, count) in [(&reader_fe, 1), (&holder_fe, holder_replies + 3)] {
            assert!(matches!(&frontend.wait_replies(count)[count-1],
                             ControlOutput::ReleaseMemoryOccupation(reply) if reply.success));
        }
        for probe in [reader_memory.unwrap(), holder_memory.unwrap()] {
            assert_eq!(probe.events(), ["unregister", "unmap"]);
        }
        stop.store(true, Ordering::Relaxed);
        reader_thread.join().unwrap().unwrap();
        holder_thread.join().unwrap().unwrap();
        return;
    }
    let flush = || {
        EngineRequest::Control(Box::new(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })))
    };
    reader_fe.push(flush());
    assert!(
        matches!(&reader_fe.wait_replies(1)[0], ControlOutput::FlushCache(reply) if !reply.success)
    );
    assert_eq!(reader.lock().active_lcm_blocks(), 0);
    assert!(reader.lock().peer_stats().landing_requests > 0);
    resume.send(()).unwrap();

    let until = Instant::now() + Duration::from_secs(5);
    while reader.lock().peer_stats().landing_requests != 0
        || holder.lock().peer_stats().pinned_blocks != 0
    {
        assert!(
            Instant::now() < until,
            "reader or holder did not retire the read"
        );
        thread::sleep(Duration::from_millis(1));
    }
    reader_fe.push(flush());
    assert!(
        matches!(&reader_fe.wait_replies(2)[1], ControlOutput::FlushCache(reply) if reply.success)
    );
    let EngineRequest::Add(mut next) = add_req("after-cancel", vec![8, 9], 1) else {
        unreachable!()
    };
    next.bootstrap_host = Some("127.0.0.1".into());
    next.bootstrap_port = Some(8998);
    next.bootstrap_room = Some(2);
    reader_fe.push(EngineRequest::Add(next));
    assert_eq!(reader_fe.wait_finished("after-cancel"), "length");
    stop.store(true, Ordering::Relaxed);
    reader_thread.join().unwrap().unwrap();
    holder_thread.join().unwrap().unwrap();
}

#[test]
fn one_rank_registration_failure_rolls_back_all_restored_peers() {
    peer_registration_case(true);
}

#[test]
fn successful_remap_publishes_every_new_generation_but_holds_dispatch() {
    peer_registration_case(false);
}

struct MemoryRank {
    frontend: Arc<FrontendState>,
    probe: Arc<MemoryProbe>,
    thread: thread::JoinHandle<Result<(), LoopError>>,
    endpoint: String,
}

fn paired_memory_ranks(
    stop: &Arc<AtomicBool>,
    registrations: [Option<TestRegistration>; 2],
) -> Vec<MemoryRank> {
    let listeners: Vec<_> = (0..registrations.len())
        .map(|_| Listener::bind("127.0.0.1").unwrap())
        .collect();
    let addrs: Vec<_> = listeners
        .iter()
        .map(|listener| format!("127.0.0.1:{}", listener.port().unwrap()))
        .collect();
    listeners
        .into_iter()
        .zip(registrations)
        .enumerate()
        .map(|(rank, (listener, registration))| {
            let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
            let name = format!("127.0.0.1:{}", pl.port());
            let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(&name, 1, "Fused")));
            let probe = registration
                .as_ref()
                .map(|r| r.probe.clone())
                .unwrap_or_default();
            let peer = registration.map(|registration| {
                let mut peer = Peer::start(
                    peer_settings(&name),
                    0,
                    test_layout(4096, "old"),
                    Some(pl),
                    scheduler.clone(),
                    PeerTransfers {
                        reader: Arc::new(Arena::new(200_000)),
                        pusher: Arc::new(NoPushes),
                    },
                    300_000,
                )
                .unwrap();
                peer.enable_memory_transitions(Box::new(registration));
                peer.start_versioned_progress(None).unwrap();
                peer
            });
            let frontend = Arc::new(FrontendState::default());
            let thread = spawn_rank(
                rank,
                listener,
                addrs.clone(),
                vec![rank],
                Some(vec![0, 1]),
                scheduler,
                Some(frontend.clone()),
                Arc::new(DeviceHooks {
                    peer_fence: peer.as_ref().map(Peer::fence),
                    memory: Some(probe.clone()),
                    ..DeviceHooks::default()
                }),
                peer,
                None,
                0,
                stop.clone(),
            );
            MemoryRank {
                frontend,
                probe,
                thread,
                endpoint: name,
            }
        })
        .collect()
}

fn peer_registration_case(registration_fails: bool) {
    use ts_control::peer::{
        net::PeerNet,
        v1::{Generation, Key, Message, Offer},
    };

    let stop = Arc::new(AtomicBool::new(false));
    let (continue_registration, delayed_rank) = mpsc::channel();
    let registration = |wait_for, fail| TestRegistration {
        probe: Arc::new(MemoryProbe::default()),
        layouts: [test_layout(8192, "new")].into(),
        fail,
        wait_for,
    };
    let ranks = paired_memory_ranks(
        &stop,
        [
            Some(registration(None, false)),
            Some(registration(Some(delayed_rank), registration_fails)),
        ],
    );
    for rank in &ranks {
        rank.frontend
            .push(release_regions(&["kv_cache", "acl_graph"]));
    }
    for rank in &ranks {
        assert!(matches!(&rank.frontend.wait_replies(1)[0],
                         ControlOutput::ReleaseMemoryOccupation(reply) if reply.success));
        assert_eq!(rank.probe.events(), ["unregister", "unmap"]);
    }
    for rank in &ranks {
        rank.frontend.push(resume_kv());
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while !ranks
        .iter()
        .all(|rank| rank.probe.events().contains(&"register"))
    {
        assert!(
            Instant::now() < deadline,
            "both ranks did not begin registration"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let (incoming, replies) = mpsc::channel();
    let probe = PeerNet::start("127.0.0.1", 0, incoming).unwrap();
    let callback = format!("127.0.0.1:{}", probe.port());
    for (idx, rank) in ranks.iter().enumerate() {
        probe
            .versioned(
                &rank.endpoint,
                &Message::LayoutReq(idx as u64 + 1, callback.clone()),
            )
            .unwrap();
    }
    assert_eq!(
        replies.recv_timeout(Duration::from_millis(300)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    continue_registration.send(()).unwrap();
    if registration_fails {
        for rank in ranks {
            assert!(rank
                .thread
                .join()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("peer cache remains paused"));
            assert_eq!(
                rank.probe.events(),
                [
                    "unregister",
                    "unmap",
                    "remap",
                    "fenced",
                    "register",
                    "unregister"
                ]
            );
            assert_eq!(rank.frontend.replies.lock().unwrap().len(), 1);
        }
        return;
    }

    for (idx, rank) in ranks.iter().enumerate() {
        assert!(matches!(&rank.frontend.wait_replies(2)[1],
                         ControlOutput::ResumeMemoryOccupation(reply) if reply.success));
        assert_eq!(
            rank.probe.events(),
            ["unregister", "unmap", "remap", "fenced", "register"]
        );
        let lookup_id = idx as u64 + 10;
        probe
            .versioned(
                &rank.endpoint,
                &Message::LayoutReq(lookup_id, callback.clone()),
            )
            .unwrap();
        let frames = replies.recv_timeout(Duration::from_secs(2)).unwrap();
        let Some(Message::LayoutReply(id, generation, semantic, _, descriptor)) =
            Message::decode(&frames[1], true)
        else {
            panic!("expected the resumed peer layout");
        };
        assert_eq!(id, lookup_id);
        assert_eq!(generation.name, rank.endpoint);
        assert_eq!(generation.epoch, 2);
        let layout = Replica::decode(semantic, descriptor).unwrap();
        assert_eq!(layout.members[0].geometry.session, "new");
        assert_eq!(layout.members[0].geometry.device[0].address, 8192);
        let key = Key {
            reader: Generation {
                name: callback.clone(),
                incarnation: 7,
                epoch: 1,
            },
            holder: Generation {
                epoch: 1,
                ..generation
            },
            lease: lookup_id,
        };
        let offer = Offer {
            id: 7,
            end: PAGE,
            manifest: [0; 32],
            submit_ms: Offer::window_ms(0),
        };
        probe
            .versioned(&rank.endpoint, &Message::Pin(key.clone(), offer.clone()))
            .unwrap();
        let frames = replies.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            Message::decode(&frames[1], true),
            Some(Message::Grant(key, offer, false))
        );
        rank.frontend.push(add_req("held", vec![1, 2, 3], 1));
        rank.frontend.push(resume_regions(&["acl_graph"]));
    }
    for rank in &ranks {
        assert!(matches!(&rank.frontend.wait_replies(3)[2],
                         ControlOutput::ResumeMemoryOccupation(reply) if reply.success));
        rank.frontend.push(query_scheduler_pause());
        assert!(matches!(&rank.frontend.wait_replies(4)[3],
                         ControlOutput::IsSchedulerPaused(reply) if reply.is_paused));
        assert!(rank.frontend.finished.lock().unwrap().is_empty());
    }
    for rank in &ranks {
        rank.frontend.push(resume_scheduler());
    }
    for rank in &ranks {
        assert!(matches!(&rank.frontend.wait_replies(5)[4],
                         ControlOutput::ResumeScheduler(reply) if reply.success));
        assert_eq!(rank.frontend.wait_finished("held"), "length");
        rank.frontend.push(release_regions(&["weights"]));
    }
    for rank in &ranks {
        assert!(matches!(&rank.frontend.wait_replies(6)[5],
                         ControlOutput::ReleaseMemoryOccupation(reply) if reply.success));
        rank.frontend
            .push(add_req("weights-only", vec![4, 5, 6], 1));
        rank.frontend.push(resume_regions(&["weights"]));
    }
    for rank in &ranks {
        assert!(matches!(&rank.frontend.wait_replies(7)[6],
                         ControlOutput::ResumeMemoryOccupation(reply) if reply.success));
        assert_eq!(rank.frontend.wait_finished("weights-only"), "length");
    }
    stop.store(true, Ordering::Relaxed);
    for rank in ranks {
        rank.thread.join().unwrap().unwrap();
    }
}

#[test]
fn mixed_remappable_participation_refuses_memory_and_weight_calls() {
    let stop = Arc::new(AtomicBool::new(false));
    let ranks = paired_memory_ranks(
        &stop,
        [
            Some(TestRegistration {
                probe: Arc::new(MemoryProbe::default()),
                layouts: [test_layout(8192, "new")].into(),
                fail: false,
                wait_for: None,
            }),
            None,
        ],
    );
    for rank in &ranks {
        rank.frontend.push(release_kv());
        rank.frontend.push(EngineRequest::Control(Box::new(
            ControlRequest::UpdateWeightsFromMooncake(UpdateWeightsFromMooncakeReqInput {
                version: 2,
                weight_version: None,
                flush_cache: true,
                snapshot: None,
                rid: None,
                http_worker_ipc: None,
            }),
        )));
        rank.frontend
            .push(add_req("still-serving", vec![1, 2, 3], 1));
    }
    for rank in &ranks {
        let replies = rank.frontend.wait_replies(2);
        assert!(
            matches!(&replies[0], ControlOutput::ReleaseMemoryOccupation(reply)
                         if !reply.success && reply.message.contains("every rank in the memory domain"))
        );
        assert!(
            matches!(&replies[1], ControlOutput::UpdateWeightsFromMooncake(reply)
                         if !reply.success && reply.message.contains("every rank in the memory domain"))
        );
        assert_eq!(rank.frontend.wait_finished("still-serving"), "length");
        assert!(rank.probe.events().is_empty());
    }
    stop.store(true, Ordering::Relaxed);
    for rank in ranks {
        rank.thread.join().unwrap().unwrap();
    }
}

#[test]
fn a_live_reader_rediscovers_the_holder_and_fences_reused_transport_addresses() {
    reused_transport_address_case(true);
}

#[test]
fn a_non_remappable_reader_fences_reused_transport_addresses_and_reads_fresh_ones() {
    reused_transport_address_case(false);
}

fn reused_transport_address_case(remappable: bool) {
    use ts_control::peer::{geometry::Spans, read::PageReader};

    const STRIDE: u64 = 32_768;
    struct CachingReader {
        arena: Arena,
        bases: StdMutex<HashMap<String, u64>>,
        reads: mpsc::Sender<(String, Vec<u8>)>,
    }
    impl PageReader for CachingReader {
        fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
            // Model a transfer engine that keeps the first mapping of a
            // transport address. A stale native READ would return A's bytes.
            let advertised = (spans.sources[0] / STRIDE) * STRIDE;
            let base = *self
                .bases
                .lock()
                .unwrap()
                .entry(session.to_owned())
                .or_insert(advertised);
            let mut cached = spans.clone();
            for source in &mut cached.sources {
                *source = base + (*source - advertised);
            }
            self.arena.read(session, &cached)?;
            let bytes = self
                .arena
                .read_bytes(cached.destinations[0], cached.lengths[0] as usize);
            self.reads.send((session.to_owned(), bytes)).unwrap();
            Ok(())
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let start = |port,
                 incarnation,
                 initial,
                 layouts: Option<VecDeque<Arc<Replica>>>,
                 reader: Arc<dyn PageReader>,
                 rank_stop: Arc<AtomicBool>| {
        let listener = PeerListener::bind("127.0.0.1", port).unwrap();
        let bound_port = listener.port();
        let name = format!("127.0.0.1:{bound_port}");
        let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(
            &name,
            incarnation,
            "Fused",
        )));
        let probe = Arc::new(MemoryProbe::default());
        let mut peer = Peer::start(
            PeerSettings {
                incarnation,
                ..peer_settings(&name)
            },
            0,
            initial,
            Some(listener),
            scheduler.clone(),
            PeerTransfers {
                reader,
                pusher: Arc::new(NoPushes),
            },
            300_000,
        )
        .unwrap();
        let memory = layouts.map(|layouts| {
            peer.enable_memory_transitions(Box::new(TestRegistration {
                probe: probe.clone(),
                layouts,
                fail: false,
                wait_for: None,
            }));
            probe.clone()
        });
        peer.start_versioned_progress(None).unwrap();
        let frontend = Arc::new(FrontendState::default());
        let listener = Listener::bind("127.0.0.1").unwrap();
        let address = format!("127.0.0.1:{}", listener.port().unwrap());
        let thread = spawn_rank(
            0,
            listener,
            vec![address],
            vec![0],
            None,
            scheduler.clone(),
            Some(frontend.clone()),
            Arc::new(DeviceHooks {
                peer_fence: Some(peer.fence()),
                memory,
                ..DeviceHooks::default()
            }),
            Some(peer),
            None,
            0,
            rank_stop,
        );
        (
            MemoryRank {
                frontend,
                probe,
                thread,
                endpoint: name,
            },
            scheduler,
            bound_port,
        )
    };
    let arena = Arena::new(6 * STRIDE as usize);
    for (base, byte) in [(STRIDE, 11), (2 * STRIDE, 22), (3 * STRIDE, 33)] {
        arena.write(base, &[byte; PAGE_BYTES as usize * PAGES]);
    }
    let (native, reads) = mpsc::channel();
    let (reader, scheduler, _) = start(
        0,
        1,
        test_layout(5 * STRIDE, "reader"),
        remappable.then(VecDeque::new),
        Arc::new(CachingReader {
            arena: arena.clone(),
            bases: StdMutex::default(),
            reads: native,
        }),
        stop.clone(),
    );

    let prefix: Vec<_> = (1..=48 * PAGE).collect();
    let seed = |rank: &MemoryRank, rid| {
        rank.frontend.push(add_req(rid, prefix.clone(), 1));
        assert_eq!(rank.frontend.wait_finished(rid), "length");
    };
    let mut flush_count = 0;
    let mut try_read = |endpoint: &str, rid: &str| -> (u64, Vec<(String, Vec<u8>)>) {
        reader.frontend.push(EngineRequest::Control(Box::new(
            ControlRequest::FlushCache(FlushCacheReqInput {
                rid: None,
                http_worker_ipc: None,
            }),
        )));
        flush_count += 1;
        assert!(
            matches!(&reader.frontend.wait_replies(flush_count)[flush_count - 1],
                         ControlOutput::FlushCache(reply) if reply.success)
        );
        let mut tokens = prefix.clone();
        tokens.push(900);
        let EngineRequest::Add(mut request) = add_req(rid, tokens, 1) else {
            unreachable!()
        };
        request.peer_holder = Some(endpoint.to_owned());
        request.peer_expected_tokens = Some(prefix.len() as u64);
        let before = scheduler.lock().peer_stats().landed_tokens;
        reader.frontend.push(EngineRequest::Add(request));
        assert_eq!(reader.frontend.wait_finished(rid), "length");
        let landed = scheduler.lock().peer_stats().landed_tokens - before;
        let outputs = reader.frontend.finished.lock().unwrap();
        let output = &outputs[rid];
        assert_eq!(output.cached_tokens, landed as i64, "{rid}");
        assert_eq!(output.output_ids.len(), 1, "{rid}");
        eprintln!(
            "{rid}: peer={landed} cached={} output={:?}",
            output.cached_tokens, output.output_ids
        );
        (landed, reads.try_iter().collect())
    };
    let mut read = |endpoint: &str, rid, expected_hits: usize| {
        let (landed, reports) = try_read(endpoint, rid);
        assert_eq!(landed, expected_hits as u64, "{rid}");
        reports
    };
    let check_bytes = |reports: Vec<(String, Vec<u8>)>, session, value| {
        assert!(!reports.is_empty(), "no Device READ for {session}");
        for (reported_session, bytes) in reports {
            assert_eq!(reported_session, session);
            assert!(!bytes.is_empty());
            assert!(bytes.iter().all(|&byte| byte == value));
        }
    };

    let mut holders = Vec::new();
    if remappable {
        let (holder_a, _, _) = start(
            0,
            1,
            test_layout(STRIDE, "reused"),
            Some([test_layout(2 * STRIDE, "a-new")].into()),
            Arc::new(arena.clone()),
            stop.clone(),
        );
        let (holder_b, _, _) = start(
            0,
            1,
            test_layout(4 * STRIDE, "b-old"),
            Some(
                [
                    test_layout(3 * STRIDE, "reused"),
                    test_layout(3 * STRIDE, "b-new"),
                ]
                .into(),
            ),
            Arc::new(arena),
            stop.clone(),
        );
        let cycle = |rank: &MemoryRank, previous_replies| {
            rank.frontend.push(release_kv());
            assert!(
                matches!(&rank.frontend.wait_replies(previous_replies + 1)[previous_replies],
                             ControlOutput::ReleaseMemoryOccupation(reply) if reply.success)
            );
            rank.frontend.push(resume_kv());
            assert!(
                matches!(&rank.frontend.wait_replies(previous_replies + 2)[previous_replies + 1],
                             ControlOutput::ResumeMemoryOccupation(reply) if reply.success)
            );
            rank.frontend.push(resume_scheduler());
            assert!(
                matches!(&rank.frontend.wait_replies(previous_replies + 3)[previous_replies + 2],
                             ControlOutput::ResumeScheduler(reply) if reply.success)
            );
        };

        assert!(read(&holder_a.endpoint, "cold", 0).is_empty());
        seed(&holder_a, "seed-a");
        check_bytes(
            read(&holder_a.endpoint, "read-a", prefix.len()),
            "reused",
            11,
        );
        cycle(&holder_a, 0);
        seed(&holder_a, "seed-a-recovered");
        check_bytes(
            read(&holder_a.endpoint, "first-after-resume", prefix.len()),
            "a-new",
            22,
        );
        {
            let outputs = reader.frontend.finished.lock().unwrap();
            assert_eq!(
                outputs["first-after-resume"].output_ids,
                outputs["read-a"].output_ids
            );
        }

        cycle(&holder_b, 0);
        seed(&holder_b, "seed-b-reused");
        let failed = scheduler.lock().peer_stats().failed_landings;
        assert!(read(&holder_b.endpoint, "reused-address", 0).is_empty());
        assert_eq!(scheduler.lock().peer_stats().failed_landings, failed + 1);
        cycle(&holder_b, 3);
        seed(&holder_b, "seed-b-fresh");
        check_bytes(
            read(&holder_b.endpoint, "first-b-fresh", prefix.len()),
            "b-new",
            33,
        );
        // A listener which never serves discovery must fall back under the lookup budget.
        let unavailable = PeerListener::bind("127.0.0.1", 0).unwrap();
        assert!(read(
            &format!("127.0.0.1:{}", unavailable.port()),
            "unavailable",
            0
        )
        .is_empty());
        holders.extend([holder_a, holder_b]);
    } else {
        // Non-remappable holder restarts on the same endpoint across incarnations
        // 1 -> 2 (reusing "reused") -> 3 (fresh "a-fresh"), exercising cached
        // generation mismatch, rediscovery, session fencing, and recovery.
        let stop_a1 = Arc::new(AtomicBool::new(false));
        let (holder_a1, _, holder_a_port) = start(
            0,
            1,
            test_layout(STRIDE, "reused"),
            None,
            Arc::new(arena.clone()),
            stop_a1.clone(),
        );
        let endpoint_a = holder_a1.endpoint.clone();
        seed(&holder_a1, "seed-a-1");
        check_bytes(read(&endpoint_a, "read-a-1", prefix.len()), "reused", 11);
        stop_a1.store(true, Ordering::Relaxed);
        holder_a1.thread.join().unwrap().unwrap();

        let stop_a2 = Arc::new(AtomicBool::new(false));
        let (holder_a2, _, _) = start(
            holder_a_port,
            2,
            test_layout(2 * STRIDE, "reused"),
            None,
            Arc::new(arena.clone()),
            stop_a2.clone(),
        );
        seed(&holder_a2, "seed-a-2");
        // After the holder restarts on the same endpoint, the reader's PUSH
        // socket reconnects, observes a miss on cached incarnation 1,
        // rediscovers incarnation 2, and must reject the reused session without
        // issuing any native read.
        let failed = scheduler.lock().peer_stats().failed_landings;
        for attempt in 0..5 {
            let (landed, reports) = try_read(&endpoint_a, &format!("a-reused-{attempt}"));
            assert_eq!(landed, 0);
            assert!(reports.is_empty());
            if scheduler.lock().peer_stats().failed_landings > failed {
                break;
            }
        }
        assert_eq!(scheduler.lock().peer_stats().failed_landings, failed + 1);
        stop_a2.store(true, Ordering::Relaxed);
        holder_a2.thread.join().unwrap().unwrap();

        let (holder_a3, _, _) = start(
            holder_a_port,
            3,
            test_layout(2 * STRIDE, "a-fresh"),
            None,
            Arc::new(arena.clone()),
            stop.clone(),
        );
        seed(&holder_a3, "seed-a-3");
        let mut landed_fresh = Vec::new();
        for attempt in 0..5 {
            let (landed, reports) = try_read(&endpoint_a, &format!("a-fresh-{attempt}"));
            if landed == prefix.len() as u64 {
                landed_fresh = reports;
                break;
            }
            assert_eq!(landed, 0);
            assert!(reports.is_empty());
        }
        check_bytes(landed_fresh, "a-fresh", 22);

        let (holder_b_reused, _, _) = start(
            0,
            1,
            test_layout(3 * STRIDE, "reused"),
            None,
            Arc::new(arena),
            stop.clone(),
        );
        seed(&holder_b_reused, "seed-b-reused");
        let failed = scheduler.lock().peer_stats().failed_landings;
        let (landed, reports) = try_read(&holder_b_reused.endpoint, "b-reused-rejected");
        assert_eq!(landed, 0);
        assert!(reports.is_empty());
        assert_eq!(scheduler.lock().peer_stats().failed_landings, failed + 1);
        holders.extend([holder_a3, holder_b_reused]);
    }

    assert!(reader.probe.events().is_empty());
    stop.store(true, Ordering::Relaxed);
    for rank in std::iter::once(reader).chain(holders) {
        rank.thread.join().unwrap().unwrap();
    }
}

struct InstantPrefillTransfer {
    incoming: mpsc::Receiver<Vec<PdEvent>>,
    pending: Vec<PdEvent>,
}

impl TransferPeer for InstantPrefillTransfer {
    fn register(&mut self, rid: &str, _: &BootstrapInfo) -> Result<(), PdError> {
        self.pending.push(PdEvent::Bootstrapped(rid.to_owned()));
        Ok(())
    }
    fn poll(&mut self, _: &mut Mesh, _: &Group) -> Result<Vec<PdEvent>, PdError> {
        self.pending.extend(self.incoming.try_iter().flatten());
        Ok(std::mem::take(&mut self.pending))
    }
    fn send_remote_decode(&mut self, rows: ts_pd::BatchRows) -> Result<(), PdError> {
        for rid in rows.request_ids {
            self.pending.push(PdEvent::Succeeded(rid));
        }
        Ok(())
    }
    fn record_usage(&mut self, _: &str, _: i64, _: Option<f64>, _: Option<&[u8]>) {}
    fn cancel(&mut self, rid: &str) {
        self.pending.push(PdEvent::Stopped(rid.to_owned()));
    }
    fn abort_room(&mut self, _: &str, _: u64) {}
    fn has_in_flight(&self) -> bool {
        !self.pending.is_empty()
    }
    fn has_room(&self, _: u64) -> bool {
        false
    }
}

fn add_pd_req(rid: &str, tokens: Vec<i32>, room: u64) -> EngineRequest {
    let EngineRequest::Add(mut req) = add_req(rid, tokens, 1) else {
        unreachable!()
    };
    req.bootstrap_host = Some("127.0.0.1".into());
    req.bootstrap_port = Some(8998);
    req.bootstrap_room = Some(room);
    EngineRequest::Add(req)
}

#[test]
fn async_complete_releases_finished_request_before_next_execute() {
    let stop = Arc::new(AtomicBool::new(false));
    let arena = Arena::new(200_000);
    let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
    let name = format!("127.0.0.1:{}", pl.port());
    let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(&name, 1, "P")));
    let layout = test_layout(4096, "local");
    let mut peer = Peer::start(
        peer_settings(&name),
        0,
        layout,
        Some(pl),
        scheduler.clone(),
        PeerTransfers {
            reader: Arc::new(arena),
            pusher: Arc::new(NoPushes),
        },
        300_000,
    )
    .unwrap();
    peer.start_versioned_progress(None).unwrap();

    let fe = Arc::new(FrontendState::default());
    let complete_ready = Arc::new(AtomicBool::new(false));
    let events = Arc::new(StdMutex::new(Vec::<String>::new()));
    let (pd_tx, pd_rx) = mpsc::channel();
    let mesh = Listener::bind("127.0.0.1").unwrap();
    let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
    let handle = spawn_rank(
        0,
        mesh,
        vec![addr],
        vec![0],
        None,
        scheduler,
        Some(fe.clone()),
        Arc::new(DeviceHooks {
            peer_fence: Some(peer.fence()),
            async_complete: true,
            complete_ready: Some(complete_ready.clone()),
            events: Some(events.clone()),
            ..DeviceHooks::default()
        }),
        Some(peer),
        Some(Box::new(InstantPrefillTransfer {
            incoming: pd_rx,
            pending: Vec::new(),
        })),
        1,
        stop.clone(),
    );

    let wait_count = |count: usize| {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            if events.lock().unwrap().len() >= count {
                return;
            }
            thread::sleep(Duration::from_millis(2));
        }
        panic!(
            "timed out waiting for {count} events; got {:?}",
            *events.lock().unwrap()
        );
    };

    // Depth=1 allows two forwards in flight before saturation: a 300-token
    // prompt (max_scheduled_tokens=256) dispatches two chunks of r1 while
    // complete_ready is false.
    fe.push(add_pd_req("r1", (1..=300).collect(), 1));
    wait_count(2);

    // While head forward is still not ready, r2 must wait behind the saturated
    // depth-1 queue instead of dispatching a third forward.
    fe.push(add_pd_req("r2", (301..=316).collect(), 2));
    thread::sleep(Duration::from_millis(20));
    assert!(
        !events.lock().unwrap().iter().any(|e| e == "execute:r2"),
        "r2 executed while queue was saturated and head forward was not ready"
    );

    // Fail and stop r1's transfer while its two chunks are still in flight so
    // commit_ready finishes and releases r1 directly BEFORE plan_and_dispatch
    // executes r2.
    pd_tx
        .send(vec![
            PdEvent::Failed("r1".into()),
            PdEvent::Stopped("r1".into()),
        ])
        .unwrap();
    thread::sleep(Duration::from_millis(10));
    complete_ready.store(true, Ordering::Release);
    assert_eq!(fe.wait_finished("r1"), "abort");
    assert_eq!(fe.wait_finished("r2"), "length");

    let log = events.lock().unwrap().clone();
    let release_r1 = log
        .iter()
        .position(|e| e == "release:r1")
        .expect("r1 was released");
    let execute_r2 = log
        .iter()
        .position(|e| e == "execute:r2")
        .expect("r2 was executed");
    assert!(
        release_r1 < execute_r2,
        "expected release:r1 before execute:r2, got {log:?}"
    );

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
}

#[test]
fn async_complete_propagates_forward_failure_without_hanging() {
    let stop = Arc::new(AtomicBool::new(false));
    let arena = Arena::new(200_000);
    let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
    let name = format!("127.0.0.1:{}", pl.port());
    let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(&name, 1, "P")));
    let layout = test_layout(4096, "local");
    let mut peer = Peer::start(
        peer_settings(&name),
        0,
        layout,
        Some(pl),
        scheduler.clone(),
        PeerTransfers {
            reader: Arc::new(arena),
            pusher: Arc::new(NoPushes),
        },
        300_000,
    )
    .unwrap();
    peer.start_versioned_progress(None).unwrap();

    let fe = Arc::new(FrontendState::default());
    let complete_ready = Arc::new(AtomicBool::new(false));
    let fail_complete_ready = Arc::new(AtomicBool::new(false));
    let events = Arc::new(StdMutex::new(Vec::<String>::new()));
    let mesh = Listener::bind("127.0.0.1").unwrap();
    let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
    let handle = spawn_rank(
        0,
        mesh,
        vec![addr],
        vec![0],
        None,
        scheduler,
        Some(fe.clone()),
        Arc::new(DeviceHooks {
            peer_fence: Some(peer.fence()),
            async_complete: true,
            complete_ready: Some(complete_ready),
            fail_complete_ready: Some(fail_complete_ready.clone()),
            events: Some(events.clone()),
            ..DeviceHooks::default()
        }),
        Some(peer),
        Some(Box::new(InstantPrefillTransfer {
            incoming: mpsc::channel().1,
            pending: Vec::new(),
        })),
        1,
        stop,
    );

    fe.push(add_pd_req("r-fail", (1..=16).collect(), 1));
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if events.lock().unwrap().iter().any(|e| e == "execute:r-fail") {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(events.lock().unwrap().iter().any(|e| e == "execute:r-fail"));

    // Inject a forward-thread failure while the head forward is in flight;
    // commit_ready must surface DataPlaneError immediately rather than hang.
    fail_complete_ready.store(true, Ordering::Release);
    let result = handle.join().unwrap();
    assert!(
        matches!(result, Err(LoopError::DataPlane(_))),
        "expected LoopError::DataPlane, got {result:?}"
    );
}

#[test]
fn fused_peer_engine_keeps_blocking_commit_without_async_poll() {
    let stop = Arc::new(AtomicBool::new(false));
    let arena = Arena::new(200_000);
    let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
    let name = format!("127.0.0.1:{}", pl.port());
    let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(&name, 1, "Fused")));
    let layout = test_layout(4096, "local");
    let mut peer = Peer::start(
        peer_settings(&name),
        0,
        layout,
        Some(pl),
        scheduler.clone(),
        PeerTransfers {
            reader: Arc::new(arena),
            pusher: Arc::new(NoPushes),
        },
        300_000,
    )
    .unwrap();
    peer.start_versioned_progress(None).unwrap();

    let fe = Arc::new(FrontendState::default());
    // Leave complete_ready=false: a Fused peer engine must NOT enter
    // async_complete polling, so r1 finishes immediately via blocking complete().
    let complete_ready = Arc::new(AtomicBool::new(false));
    let mesh = Listener::bind("127.0.0.1").unwrap();
    let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
    let handle = spawn_rank(
        0,
        mesh,
        vec![addr],
        vec![0],
        None,
        scheduler,
        Some(fe.clone()),
        Arc::new(DeviceHooks {
            peer_fence: Some(peer.fence()),
            async_complete: true,
            complete_ready: Some(complete_ready),
            ..DeviceHooks::default()
        }),
        Some(peer),
        None,
        1,
        stop.clone(),
    );

    fe.push(add_req("r-fused", (1..=16).collect(), 1));
    assert_eq!(fe.wait_finished("r-fused"), "length");

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
}

const COMPACTION_PAGE: i32 = 8;
const COMPACTION_PARENTS: usize = 29;
const COMPACTION_HOST_PAGES: usize = 33;

fn compaction_peer_scheduler(name: &str, incarnation: u64) -> Scheduler {
    interpreter();
    Python::attach(|py| {
        let code = format!(
            "import tokenspeed_scheduler as ts\n\
             cfg = ts.SchedulerConfig()\n\
             cfg.role = ts.SchedulerConfig.Role.Fused\n\
             cfg.prefix_granularity = {COMPACTION_PAGE}\n\
             cfg.max_scheduled_tokens = 64\n\
             cfg.max_batch_size = 64\n\
             cfg.max_resident_requests = 64\n\
             cfg.decode_input_tokens = 1\n\
             cfg.overlap_schedule_depth = 0\n\
             cfg.num_device_pages = {}\n\
             cfg.num_snapshot_pages = 1\n\
             cfg.max_retracted_requests = 0\n\
             cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = {COMPACTION_HOST_PAGES}\n\
             cfg.host_group_packing = [2, 1]\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack\n\
             cfg.cache_groups = [\n\
               ts.CacheGroupConfig(group_id='full_attention', block_granularity={COMPACTION_PAGE}, \
                 total_pages={}, cache_blocks_per_lcm_block=2, attn_kind=ts.AttnKind.Full, \
                 transfer_policy=ts.CacheTransferPolicy.FullSuffix),\n\
               ts.CacheGroupConfig(group_id='sliding', block_granularity={COMPACTION_PAGE}, \
                 total_pages={}, attn_kind=ts.AttnKind.SlidingWindow, sliding_window_tokens=64, \
                 transfer_policy=ts.CacheTransferPolicy.FullSuffix),\n\
             ]\n\
             cfg.peer_config = ts.PeerConfig(name='{name}', incarnation={incarnation}, max_leases=16, \
               lookup_timeout_us=2_000_000, min_fetch_tokens={COMPACTION_PAGE}, \
               landing_tier=ts.PeerLandingTier.Host, max_host_landing_bytes=64 * {PAGE_BYTES}, \
               host_block_bytes=[{PAGE_BYTES}, {PAGE_BYTES}], host_rank_count=1, \
               host_ready_timeout_us=1_000_000, versioned_shards=True)\n\
             result = ts.Scheduler(cfg)\n",
            COMPACTION_PARENTS + 1,
            (COMPACTION_PARENTS + 1) * 2,
            COMPACTION_PARENTS + 1,
        );
        let g = PyDict::new(py);
        py.run(&CString::new(code).unwrap(), Some(&g), None)
            .unwrap();
        Scheduler::from_python(&g.get_item("result").unwrap().unwrap()).unwrap()
    })
}

fn compaction_layout(base: u64, session: &str) -> Arc<Replica> {
    let full_pages = (COMPACTION_PARENTS + 1) * 2;
    let sliding_pages = COMPACTION_PARENTS + 1;
    let lcm_bytes = 2 * PAGE_BYTES;
    let contract = serde_json::json!({
        "plan": {
            "prefix_granularity": COMPACTION_PAGE,
            "lcm_block_bytes": lcm_bytes,
            "num_lcm_blocks": COMPACTION_PARENTS,
            "groups": [
                {"group_id": "full_attention", "cache_blocks_per_lcm_block": 2, "page_count": full_pages},
                {"group_id": "sliding", "cache_blocks_per_lcm_block": 1, "page_count": sliding_pages}
            ],
            "planes": [
                {"plane_id": "kv0", "bytes_per_lcm_block": lcm_bytes, "arena_offset_bytes": 0},
                {"plane_id": "kv1", "bytes_per_lcm_block": PAGE_BYTES, "arena_offset_bytes": 0}
            ],
            "fields": [
                {"group_id": "full_attention", "field_id": "layer.0.kv", "plane_id": "kv0",
                 "shape": [COMPACTION_PAGE, 8], "dtype": "uint8", "field_offset_bytes": 0, "page_stride_bytes": PAGE_BYTES},
                {"group_id": "sliding", "field_id": "layer.1.kv", "plane_id": "kv1",
                 "shape": [COMPACTION_PAGE, 8], "dtype": "uint8", "field_offset_bytes": 0, "page_stride_bytes": PAGE_BYTES}
            ],
            "resident_block_bytes": null
        },
        "group_specs": [
            {"group_id": "full_attention", "attn_kind": "full_history", "rows_per_page": COMPACTION_PAGE,
             "entry_stride_tokens": 1, "sliding_window_tokens": null, "replayable": false,
             "transfer_policy": "full_suffix", "shard_count": 1},
            {"group_id": "sliding", "attn_kind": "sliding_window", "rows_per_page": COMPACTION_PAGE,
             "entry_stride_tokens": 1, "sliding_window_tokens": 64, "replayable": false,
             "transfer_policy": "full_suffix", "shard_count": 1}
        ],
        "transfer_schema": {"fields": []},
        "field_addresses": null
    });
    let full_bytes = full_pages as u64 * PAGE_BYTES;
    let sliding_bytes = sliding_pages as u64 * PAGE_BYTES;
    let host_base = base + full_bytes + sliding_bytes;
    let host_bytes = COMPACTION_HOST_PAGES as u64 * lcm_bytes;
    let member = Member {
        geometry: RankGeometry {
            session: session.into(),
            device: vec![
                DeviceField {
                    group_id: 0,
                    field_id: "layer.0.kv".into(),
                    address: base,
                    page_stride: PAGE_BYTES,
                    bytes: PAGE_BYTES,
                },
                DeviceField {
                    group_id: 1,
                    field_id: "layer.1.kv".into(),
                    address: base + full_bytes,
                    page_stride: PAGE_BYTES,
                    bytes: PAGE_BYTES,
                },
            ],
            host: Some(HostPool {
                address: host_base,
                groups: vec![
                    HostGroup {
                        parent_bytes: lcm_bytes,
                        packing: 2,
                        block_bytes: PAGE_BYTES,
                        field_offsets: vec![("layer.0.kv".into(), 0)],
                    },
                    HostGroup {
                        parent_bytes: lcm_bytes,
                        packing: 1,
                        block_bytes: PAGE_BYTES,
                        field_offsets: vec![("layer.1.kv".into(), 0)],
                    },
                ],
            }),
            push: None,
        },
        bounds: vec![full_pages as i64, sliding_pages as i64],
        disk_bounds: vec![],
        regions: vec![(base, full_bytes + sliding_bytes + host_bytes)],
    };
    Arc::new(
        Replica::register(
            [9; 32],
            contract.to_string().as_bytes(),
            &[member.encode(0)],
            true,
        )
        .unwrap(),
    )
}

fn make_lookup_prompt_with(
    mut sched: Scheduler,
    mut prefix: Vec<i32>,
) -> ts_control::peer::wire::Prompt {
    prefix.push(999_999);
    sched
        .submit_requests(&[ts_scheduler::RequestSpec {
            admission_id: 0,
            request_id: "probe".into(),
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: Vec::new(),
            peer_holder: "probe-holder:1".into(),
            tokens: prefix,
            max_new_tokens: 1,
            max_cached_prefix_tokens: i32::MAX,
        }])
        .unwrap();
    sched.next_execution_plan(true, false);
    let lookup = sched
        .take_peer_lookups()
        .pop()
        .expect("cold reader emits a peer lookup");
    ts_control::peer::wire::Prompt {
        prefix_hashes: lookup.prefix_hashes,
        tokens: lookup.tokens,
        max_tokens: lookup.max_tokens,
    }
}

fn discover_holder(
    probe: &ts_control::peer::net::PeerNet,
    replies: &mpsc::Receiver<Vec<bytes::Bytes>>,
    holder_endpoint: &str,
    callback: &str,
) -> (ts_control::peer::v1::Generation, [u8; 32], [u8; 32]) {
    use ts_control::peer::v1::Message;

    probe
        .versioned(holder_endpoint, &Message::LayoutReq(1, callback.to_owned()))
        .unwrap();
    let frames = replies
        .recv_timeout(Duration::from_secs(3))
        .expect("holder did not reply to LayoutReq");
    match Message::decode(&frames[1], true) {
        Some(Message::LayoutReply(1, generation, semantic, digest, _)) => {
            (generation, semantic, digest)
        }
        other => panic!("expected LayoutReply, got {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn lookup_and_pin_prompt(
    probe: &ts_control::peer::net::PeerNet,
    replies: &mpsc::Receiver<Vec<bytes::Bytes>>,
    holder_endpoint: &str,
    reader_gen: &ts_control::peer::v1::Generation,
    holder_gen: &ts_control::peer::v1::Generation,
    semantic: [u8; 32],
    digest: [u8; 32],
    lease: u64,
    prompt: ts_control::peer::wire::Prompt,
) -> (
    ts_control::peer::v1::Key,
    ts_control::peer::v1::Offer,
    Vec<ts_scheduler::PeerPageView>,
    bool,
) {
    use ts_control::peer::v1::{Closure, Disposition, Key, Message};

    let key = Key {
        reader: reader_gen.clone(),
        holder: holder_gen.clone(),
        lease,
    };
    probe
        .versioned(
            holder_endpoint,
            &Message::Lookup(key.clone(), semantic, digest, digest, prompt),
        )
        .unwrap();
    let frames = replies
        .recv_timeout(Duration::from_secs(3))
        .expect("holder did not reply to Lookup");
    let Some(Message::Offered(k, Some((offer, _, pages)))) = Message::decode(&frames[1], true)
    else {
        panic!(
            "expected Offered hit for lease {lease}, got {:?}",
            Message::decode(&frames[1], true)
        );
    };
    assert_eq!(k, key);
    probe
        .versioned(holder_endpoint, &Message::Pin(key.clone(), offer.clone()))
        .unwrap();
    let frames = replies
        .recv_timeout(Duration::from_secs(3))
        .expect("holder did not reply to Pin");
    match Message::decode(&frames[1], true) {
        Some(Message::Grant(k, o, ok)) => {
            assert_eq!(k, key);
            assert_eq!(o, offer);
            if !ok {
                let ack_frames = replies
                    .recv_timeout(Duration::from_secs(3))
                    .expect("holder did not emit rollback Ack after refused Pin");
                assert_eq!(
                    Message::decode(&ack_frames[1], true),
                    Some(Message::Ack(
                        key.clone(),
                        offer.id,
                        Disposition::Abort,
                        Closure::Closed,
                    ))
                );
            }
            (key, offer, pages, ok)
        }
        other => panic!("expected Grant for lease {lease}, got {other:?}"),
    }
}

fn release_offer(
    probe: &ts_control::peer::net::PeerNet,
    replies: &mpsc::Receiver<Vec<bytes::Bytes>>,
    holder_endpoint: &str,
    key: ts_control::peer::v1::Key,
    offer_id: u64,
) {
    use ts_control::peer::v1::{Closure, Disposition, Message};

    probe
        .versioned(
            holder_endpoint,
            &Message::Release(key.clone(), offer_id, Disposition::Abort),
        )
        .unwrap();
    let frames = replies
        .recv_timeout(Duration::from_secs(3))
        .expect("holder did not reply to Release");
    assert_eq!(
        Message::decode(&frames[1], true),
        Some(Message::Ack(
            key,
            offer_id,
            Disposition::Abort,
            Closure::Closed,
        ))
    );
}

#[test]
fn compaction_relocated_pages_wait_for_state_commit_fence_including_copies_only_plan() {
    use ts_control::peer::{net::PeerNet, v1::Generation};
    use ts_scheduler::PeerTier;

    for copies_only in [false, true] {
        let stop = Arc::new(AtomicBool::new(false));
        let arena = Arena::new(200_000);
        let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
        let holder_name = format!("127.0.0.1:{}", pl.port());
        let scheduler = Arc::new(Mutex::new(compaction_peer_scheduler(&holder_name, 1)));
        let layout = compaction_layout(4096, "local");
        let mut peer = Peer::start(
            peer_settings(&holder_name),
            0,
            layout,
            Some(pl),
            scheduler.clone(),
            PeerTransfers {
                reader: Arc::new(arena),
                pusher: Arc::new(NoPushes),
            },
            300_000,
        )
        .unwrap();
        peer.start_versioned_progress(None).unwrap();

        let fe = Arc::new(FrontendState::default());
        // Queue all eight one-page seeds before starting the loop so they are
        // admitted in one plan, leaving eight [cached | hole] history parents.
        for k in 0..8 {
            let base = 100 + 50 * k;
            let rid = format!("a{k}");
            fe.push(add_req(&rid, (base..base + COMPACTION_PAGE).collect(), 1));
        }
        let hold_state_commits = Arc::new(AtomicBool::new(false));
        let saw_state_commit = Arc::new(AtomicBool::new(false));
        let forward_count = Arc::new(AtomicU64::new(0));
        let mesh = Listener::bind("127.0.0.1").unwrap();
        let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
        let handle = spawn_rank(
            0,
            mesh,
            vec![addr],
            vec![0],
            None,
            scheduler.clone(),
            Some(fe.clone()),
            Arc::new(DeviceHooks {
                peer_fence: Some(peer.fence()),
                hold_state_commits: Some(hold_state_commits.clone()),
                saw_state_commit: Some(saw_state_commit.clone()),
                forward_count: Some(forward_count.clone()),
                ..DeviceHooks::default()
            }),
            Some(peer),
            None,
            0,
            stop.clone(),
        );

        for k in 0..8 {
            assert_eq!(fe.wait_finished(&format!("a{k}")), "length");
        }

        let (tx, replies) = mpsc::channel();
        let probe = PeerNet::start("127.0.0.1", 0, tx).unwrap();
        let callback = format!("127.0.0.1:{}", probe.port());
        let reader_gen = Generation {
            name: callback.clone(),
            incarnation: 7,
            epoch: 1,
        };
        let (holder_gen, semantic, digest) =
            discover_holder(&probe, &replies, &holder_name, &callback);
        let mut lease = 1u64;

        // Pin all eight seed prefixes via real peer leases.
        let mut seed_leases = Vec::new();
        for k in 0..8 {
            let base = 100 + 50 * k;
            let prefix: Vec<i32> = (base..base + COMPACTION_PAGE).collect();
            let prompt = make_lookup_prompt_with(compaction_peer_scheduler("probe:1", 99), prefix);
            let (k_offer, offer, _, ok) = lookup_and_pin_prompt(
                &probe,
                &replies,
                &holder_name,
                &reader_gen,
                &holder_gen,
                semantic,
                digest,
                lease,
                prompt,
            );
            lease += 1;
            assert!(ok, "seed pin a{k} must succeed");
            seed_leases.push((k_offer, offer.id));
        }

        // Submit R (126 tokens, 64-token chunk). Chunk 1 finishes and publishes
        // R's first 64 tokens while a0..a7 remain pinned.
        let prompt_r: Vec<i32> = (3000..3126).collect();
        fe.push(add_req("R", prompt_r.clone(), 1));
        let wait = Instant::now();
        loop {
            let lookup_prompt = make_lookup_prompt_with(
                compaction_peer_scheduler("probe:1", 99),
                prompt_r[..64].to_vec(),
            );
            let key = ts_control::peer::v1::Key {
                reader: reader_gen.clone(),
                holder: holder_gen.clone(),
                lease,
            };
            lease += 1;
            probe
                .versioned(
                    &holder_name,
                    &ts_control::peer::v1::Message::Lookup(
                        key,
                        semantic,
                        digest,
                        digest,
                        lookup_prompt,
                    ),
                )
                .unwrap();
            let frames = replies
                .recv_timeout(Duration::from_secs(3))
                .expect("holder did not reply while waiting for R chunk 1 publication");
            if let Some(ts_control::peer::v1::Message::Offered(_, Some((offer, _, _)))) =
                ts_control::peer::v1::Message::decode(&frames[1], true)
            {
                if offer.end == 64 {
                    break;
                }
            }
            assert!(
                wait.elapsed() < Duration::from_secs(5),
                "R's first chunk never published (copies_only={copies_only})"
            );
            thread::sleep(Duration::from_millis(5));
        }

        // Hold StateCommitDone and release enough seed leases to trigger
        // lone-request compaction relocating R's published page. Keeping a0,
        // a6, and a7 pinned leaves the retry short of sliding parents, yielding
        // a copies-only compaction plan with no forward.
        let forwards_before_compaction = forward_count.load(Ordering::Acquire);
        hold_state_commits.store(true, Ordering::Release);
        let release_end = if copies_only { 6 } else { 8 };
        for (k_offer, offer_id) in seed_leases.drain(1..release_end) {
            release_offer(&probe, &replies, &holder_name, k_offer, offer_id);
        }

        let wait = Instant::now();
        while !saw_state_commit.load(Ordering::Acquire) {
            assert!(
                wait.elapsed() < Duration::from_secs(5),
                "compaction never emitted StateCommit (copies_only={copies_only})"
            );
            thread::sleep(Duration::from_millis(2));
        }

        if copies_only {
            // Abort R so the holder goes idle with zero forwards following the
            // copies-only compaction plan.
            fe.push(EngineRequest::Abort(vec!["R".to_owned()]));
            let wait = Instant::now();
            while scheduler.lock().request_token_size("R") != -1 {
                assert!(
                    wait.elapsed() < Duration::from_secs(5),
                    "R did not retire after abort in copies_only mode"
                );
                thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(
                forward_count.load(Ordering::Acquire),
                forwards_before_compaction,
                "copies-only compaction must not require any forward"
            );
        } else {
            assert_eq!(fe.wait_finished("R"), "length");
        }

        // While StateCommitDone is withheld, PIN on R's relocated 64-token
        // prefix must be refused...
        let relocated_prompt = make_lookup_prompt_with(
            compaction_peer_scheduler("probe:1", 99),
            prompt_r[..64].to_vec(),
        );
        let (_, _, reloc_pages, reloc_ok) = lookup_and_pin_prompt(
            &probe,
            &replies,
            &holder_name,
            &reader_gen,
            &holder_gen,
            semantic,
            digest,
            lease,
            relocated_prompt.clone(),
        );
        lease += 1;
        assert!(reloc_pages.iter().any(|p| p.tier == PeerTier::Device));
        assert!(
            !reloc_ok,
            "relocated Device page must not be pinnable before StateCommitDone (copies_only={copies_only})"
        );

        // ...while an unrelated settled Device prefix (a0) remains pinnable.
        let unrelated_prompt = make_lookup_prompt_with(
            compaction_peer_scheduler("probe:1", 99),
            (100..100 + COMPACTION_PAGE).collect(),
        );
        let (unrel_key, unrel_offer, unrel_pages, unrel_ok) = lookup_and_pin_prompt(
            &probe,
            &replies,
            &holder_name,
            &reader_gen,
            &holder_gen,
            semantic,
            digest,
            lease,
            unrelated_prompt,
        );
        lease += 1;
        assert!(unrel_pages.iter().any(|p| p.tier == PeerTier::Device));
        assert!(
            unrel_ok,
            "unrelated settled Device pages must stay pinnable during compaction commit (copies_only={copies_only})"
        );
        release_offer(&probe, &replies, &holder_name, unrel_key, unrel_offer.id);

        // Release StateCommitDone (with zero forwards following in copies_only
        // mode): the EventLoop polls StateCommitDone and the relocated prefix
        // becomes pinnable without waiting for later traffic.
        hold_state_commits.store(false, Ordering::Release);
        let wait = Instant::now();
        loop {
            let (k_ok, o_ok, pages_ok, ok) = lookup_and_pin_prompt(
                &probe,
                &replies,
                &holder_name,
                &reader_gen,
                &holder_gen,
                semantic,
                digest,
                lease,
                relocated_prompt.clone(),
            );
            lease += 1;
            assert!(pages_ok.iter().any(|p| p.tier == PeerTier::Device));
            if ok {
                release_offer(&probe, &replies, &holder_name, k_ok, o_ok.id);
                break;
            }
            assert!(
                wait.elapsed() < Duration::from_secs(5),
                "relocated Device prefix never became pinnable after StateCommitDone (copies_only={copies_only})"
            );
            thread::sleep(Duration::from_millis(5));
        }
        if copies_only {
            assert_eq!(
                forward_count.load(Ordering::Acquire),
                forwards_before_compaction,
                "copies-only compaction fence must retire without any subsequent forward"
            );
        }

        for (k_offer, offer_id) in seed_leases {
            release_offer(&probe, &replies, &holder_name, k_offer, offer_id);
        }
        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap().unwrap();
    }
}

#[test]
fn private_tail_copy_does_not_emit_state_commit_or_block_unrelated_device_pins() {
    use ts_control::peer::{net::PeerNet, v1::Generation};
    use ts_scheduler::PeerTier;

    let stop = Arc::new(AtomicBool::new(false));
    let arena = Arena::new(200_000);
    let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
    let holder_name = format!("127.0.0.1:{}", pl.port());
    let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(
        &holder_name,
        1,
        "Fused",
    )));
    let layout = test_layout(4096, "local");
    let mut peer = Peer::start(
        peer_settings(&holder_name),
        0,
        layout,
        Some(pl),
        scheduler.clone(),
        PeerTransfers {
            reader: Arc::new(arena),
            pusher: Arc::new(NoPushes),
        },
        300_000,
    )
    .unwrap();
    peer.start_versioned_progress(None).unwrap();

    let fe = Arc::new(FrontendState::default());
    let hold_copy_forward = Arc::new(AtomicBool::new(false));
    let saw_copy_forward = Arc::new(AtomicBool::new(false));
    let saw_state_commit = Arc::new(AtomicBool::new(false));
    let mesh = Listener::bind("127.0.0.1").unwrap();
    let addr = format!("127.0.0.1:{}", mesh.port().unwrap());
    let handle = spawn_rank(
        0,
        mesh,
        vec![addr],
        vec![0],
        None,
        scheduler,
        Some(fe.clone()),
        Arc::new(DeviceHooks {
            peer_fence: Some(peer.fence()),
            hold_copy_forward: Some(hold_copy_forward.clone()),
            saw_copy_forward: Some(saw_copy_forward.clone()),
            saw_state_commit: Some(saw_state_commit.clone()),
            ..DeviceHooks::default()
        }),
        Some(peer),
        None,
        0,
        stop.clone(),
    );

    let device_prefix: Vec<i32> = (5001..=5000 + 4 * PAGE).collect();
    fe.push(add_req("device-seed", device_prefix.clone(), 1));
    assert_eq!(fe.wait_finished("device-seed"), "length");

    let (tx, replies) = mpsc::channel();
    let probe = PeerNet::start("127.0.0.1", 0, tx).unwrap();
    let callback = format!("127.0.0.1:{}", probe.port());
    let reader_gen = Generation {
        name: callback.clone(),
        incarnation: 8,
        epoch: 1,
    };
    let (holder_gen, semantic, digest) = discover_holder(&probe, &replies, &holder_name, &callback);

    // Submit an unaligned prompt whose first decode emits a request-private
    // tail copy (`OwnerTail::kCopiedIn`) and hold that forward in flight.
    hold_copy_forward.store(true, Ordering::Release);
    fe.push(add_req("copy-req", (6001..=6000 + PAGE + 3).collect(), 2));
    let wait = Instant::now();
    while !saw_copy_forward.load(Ordering::Acquire) {
        assert!(
            wait.elapsed() < Duration::from_secs(5),
            "copy-req never emitted a plan with pages_to_copy"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !saw_state_commit.load(Ordering::Acquire),
        "request-private tail copy must not emit a StateCommit fence"
    );

    let prompt = make_lookup_prompt_with(
        configured_peer_scheduler("probe:1", 99, "Fused"),
        device_prefix,
    );
    let (k, o, pages, ok) = lookup_and_pin_prompt(
        &probe,
        &replies,
        &holder_name,
        &reader_gen,
        &holder_gen,
        semantic,
        digest,
        1,
        prompt,
    );
    assert!(pages.iter().any(|p| p.tier == PeerTier::Device));
    assert!(
        ok,
        "unrelated settled Device pin must succeed during a request-private tail copy"
    );
    release_offer(&probe, &replies, &holder_name, k, o.id);

    hold_copy_forward.store(false, Ordering::Release);
    assert_eq!(fe.wait_finished("copy-req"), "length");
    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
}

fn make_lookup_prompt(prefix: Vec<i32>) -> ts_control::peer::wire::Prompt {
    make_lookup_prompt_with(
        configured_peer_scheduler("probe-reader:1", 99, "Fused"),
        prefix,
    )
}

#[test]
fn late_release_during_kv_sleep_does_not_panic_install_layout_on_resume() {
    use ts_control::peer::{
        net::PeerNet,
        v1::{Closure, Disposition, Generation, Key, Message},
    };

    let arena = Arena::new(200_000);
    let pl = PeerListener::bind("127.0.0.1", 0).unwrap();
    let holder_name = format!("127.0.0.1:{}", pl.port());
    let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(
        &holder_name,
        1,
        "Fused",
    )));
    let memory = Arc::new(MemoryProbe::default());
    let initial = test_layout(4096, "old");
    let restored = test_layout(8192, "new");
    let mut peer = Peer::start(
        peer_settings(&holder_name),
        0,
        initial,
        Some(pl),
        scheduler.clone(),
        PeerTransfers {
            reader: Arc::new(arena),
            pusher: Arc::new(NoPushes),
        },
        300_000,
    )
    .unwrap();
    peer.enable_memory_transitions(Box::new(TestRegistration {
        probe: memory.clone(),
        layouts: [restored].into(),
        fail: false,
        wait_for: None,
    }));

    let fe = Arc::new(FrontendState::default());
    let listener = Listener::bind("127.0.0.1").unwrap();
    let addr = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[addr], Duration::from_secs(10)).unwrap();
    let outputs = OutputProcessor::new(
        None,
        1,
        None,
        Role::Plain,
        false,
        RequestLogConfig {
            is_reporting_rank: false,
            include_finish_stats: false,
        },
        false,
        None,
    );
    let mut config = loop_config(0);
    config.controls.replica_memory_transitions = true;
    config.controls.shared_weight_version = Some("v1".into());
    config.controls.allow_reload_forward = false;

    let mut ev = EventLoop::new(
        scheduler,
        HookedDevice {
            gen: HashMap::new(),
            acks: Vec::new(),
            held_state_commits: Vec::new(),
            hooks: Arc::new(DeviceHooks {
                peer_fence: Some(peer.fence()),
                memory: Some(memory.clone()),
                ..DeviceHooks::default()
            }),
        },
        Some(ChannelFrontend { state: fe.clone() }),
        outputs,
        config,
        Ranks {
            mesh,
            replica: Group::new(1, vec![0], 0).unwrap(),
            pp: None,
            dp: None,
            ep: None,
        },
        Subsystems {
            transfer: None,
            embeddings: None,
            metrics: None,
            kv_events: None,
            eplb: None,
            grammars: None,
            l3_metrics: None,
            l3: None,
            disk: None,
            disk_metrics: None,
            shared_l2: None,
            peer: Some(peer),
        },
    );

    let prefix: Vec<i32> = (1..=4 * PAGE).collect();
    fe.push(add_req("seed", prefix.clone(), 1));
    let deadline = Instant::now() + Duration::from_secs(5);
    while !fe.finished.lock().unwrap().contains_key("seed") {
        assert!(Instant::now() < deadline, "seed never finished");
        ev.round(false).unwrap();
    }

    let (tx, replies) = mpsc::channel();
    let probe = PeerNet::start("127.0.0.1", 0, tx).unwrap();
    let callback = format!("127.0.0.1:{}", probe.port());
    let (holder_gen, semantic, digest) = discover_holder(&probe, &replies, &holder_name, &callback);
    assert_eq!(holder_gen.epoch, 1);

    // Send Lookup to create a Phase::Soft offer on the holder, without pinning it.
    let key = Key {
        reader: Generation {
            name: callback.clone(),
            incarnation: 9,
            epoch: 1,
        },
        holder: holder_gen,
        lease: 1,
    };
    probe
        .versioned(
            &holder_name,
            &Message::Lookup(
                key.clone(),
                semantic,
                digest,
                digest,
                make_lookup_prompt(prefix),
            ),
        )
        .unwrap();
    let offer = loop {
        ev.round(false).unwrap();
        if let Ok(frames) = replies.try_recv() {
            match Message::decode(&frames[1], true) {
                Some(Message::Offered(k, Some((offer, _, _)))) => {
                    assert_eq!(k, key);
                    break offer;
                }
                other => panic!("expected Offered, got {other:?}"),
            }
        }
        assert!(Instant::now() < deadline, "holder never answered Lookup");
    };

    // Release KV memory occupation (`pause_admission` -> `memory_drained` -> unmap).
    fe.push(release_kv());
    while fe.replies.lock().unwrap().is_empty() {
        assert!(Instant::now() < deadline, "release_kv never replied");
        ev.round(false).unwrap();
    }
    assert!(matches!(
        &fe.replies.lock().unwrap()[0],
        ControlOutput::ReleaseMemoryOccupation(reply) if reply.success
    ));
    assert_eq!(memory.events(), ["unregister", "unmap"]);

    // While KV is asleep, send a late Release(Abort) for the unpinned Soft offer,
    // wait for demux delivery, then queue resume_kv() in the same round so
    // `peer_round()` runs immediately before `gate()` -> `install_layout()`.
    probe
        .versioned(
            &holder_name,
            &Message::Release(key.clone(), offer.id, Disposition::Abort),
        )
        .unwrap();
    thread::sleep(Duration::from_millis(50));
    fe.push(resume_kv());
    while fe.replies.lock().unwrap().len() < 2 {
        assert!(Instant::now() < deadline, "resume_kv never replied");
        ev.round(false).unwrap();
    }
    assert!(matches!(
        &fe.replies.lock().unwrap()[1],
        ControlOutput::ResumeMemoryOccupation(reply) if reply.success
    ));

    // The late Release must have been answered as Closure::Gone before epoch bumped
    // (if it arrived after resume it would have answered Closure::Stale).
    let frames = replies
        .recv_timeout(Duration::from_secs(2))
        .expect("holder did not ack late Release");
    assert_eq!(
        Message::decode(&frames[1], true),
        Some(Message::Ack(
            key,
            offer.id,
            Disposition::Abort,
            Closure::Gone
        ))
    );

    // Confirm the resumed layout advertised epoch 2 cleanly.
    let (resumed_gen, _, _) = discover_holder(&probe, &replies, &holder_name, &callback);
    assert_eq!(resumed_gen.epoch, 2);
}

#[test]
fn in_place_remapping_holder_and_reader_reuse_session_and_fence_new_incarnation() {
    use ts_control::peer::{geometry::Spans, read::PageReader};

    const STRIDE: u64 = 0x10_000;
    const PAGE_BYTES: u64 = 64;
    const PAGES: usize = 64;

    struct ReusingRegistration {
        inner: TestRegistration,
    }

    impl Registration for ReusingRegistration {
        fn release(&mut self) -> Result<(), String> {
            self.inner.release()
        }

        fn prepare(
            &mut self,
            geometry: RegistrationGeometry,
        ) -> Result<PreparedRegistration, String> {
            let mut prepared = self.inner.prepare(geometry)?;
            prepared.reused_engine = true;
            Ok(prepared)
        }
    }

    struct InPlaceReader {
        arena: Arena,
        reads: mpsc::Sender<(String, Vec<u8>)>,
    }

    impl PageReader for InPlaceReader {
        fn supports_in_place_session_remap(&self) -> bool {
            true
        }

        fn read(&self, session: &str, spans: &Spans) -> Result<(), String> {
            self.arena.read(session, spans)?;
            let bytes = self
                .arena
                .read_bytes(spans.destinations[0], spans.lengths[0] as usize);
            self.reads.send((session.to_owned(), bytes)).unwrap();
            Ok(())
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let start = |port,
                 incarnation,
                 initial,
                 layouts: Option<VecDeque<Arc<Replica>>>,
                 reader: Arc<dyn PageReader>,
                 rank_stop: Arc<AtomicBool>| {
        let listener = PeerListener::bind("127.0.0.1", port).unwrap();
        let bound_port = listener.port();
        let name = format!("127.0.0.1:{bound_port}");
        let scheduler = Arc::new(Mutex::new(configured_peer_scheduler(
            &name,
            incarnation,
            "Fused",
        )));
        let probe = Arc::new(MemoryProbe::default());
        let mut peer = Peer::start(
            PeerSettings {
                incarnation,
                ..peer_settings(&name)
            },
            0,
            initial,
            Some(listener),
            scheduler.clone(),
            PeerTransfers {
                reader,
                pusher: Arc::new(NoPushes),
            },
            300_000,
        )
        .unwrap();
        let memory = layouts.map(|layouts| {
            peer.enable_memory_transitions(Box::new(ReusingRegistration {
                inner: TestRegistration {
                    probe: probe.clone(),
                    layouts,
                    fail: false,
                    wait_for: None,
                },
            }));
            probe.clone()
        });
        peer.start_versioned_progress(None).unwrap();
        let frontend = Arc::new(FrontendState::default());
        let listener = Listener::bind("127.0.0.1").unwrap();
        let address = format!("127.0.0.1:{}", listener.port().unwrap());
        let thread = spawn_rank(
            0,
            listener,
            vec![address],
            vec![0],
            None,
            scheduler.clone(),
            Some(frontend.clone()),
            Arc::new(DeviceHooks {
                peer_fence: Some(peer.fence()),
                memory,
                ..DeviceHooks::default()
            }),
            Some(peer),
            None,
            0,
            rank_stop,
        );
        (
            MemoryRank {
                frontend,
                probe,
                thread,
                endpoint: name,
            },
            scheduler,
            bound_port,
        )
    };

    let arena = Arena::new(6 * STRIDE as usize);
    arena.write(STRIDE, &[11; PAGE_BYTES as usize * PAGES]);
    arena.write(2 * STRIDE, &[22; PAGE_BYTES as usize * PAGES]);
    arena.write(3 * STRIDE, &[33; PAGE_BYTES as usize * PAGES]);
    arena.write(4 * STRIDE, &[44; PAGE_BYTES as usize * PAGES]);

    let (native, reads) = mpsc::channel();
    let (reader, scheduler, _) = start(
        0,
        1,
        test_layout(5 * STRIDE, "adxl-reader"),
        Some(
            [
                test_layout(5 * STRIDE, "adxl-reader"),
                test_layout(6 * STRIDE, "adxl-reader"),
            ]
            .into(),
        ),
        Arc::new(InPlaceReader {
            arena: arena.clone(),
            reads: native,
        }),
        stop.clone(),
    );

    let stop_h1 = Arc::new(AtomicBool::new(false));
    let (holder, _, holder_port) = start(
        0,
        1,
        test_layout(STRIDE, "adxl-holder"),
        Some(
            [
                test_layout(2 * STRIDE, "adxl-holder"),
                test_layout(3 * STRIDE, "adxl-holder"),
            ]
            .into(),
        ),
        Arc::new(arena.clone()),
        stop_h1.clone(),
    );
    let holder_endpoint = holder.endpoint.clone();

    let prefix: Vec<_> = (1..=48 * PAGE).collect();
    let seed = |rank: &MemoryRank, rid| {
        rank.frontend.push(add_req(rid, prefix.clone(), 1));
        assert_eq!(rank.frontend.wait_finished(rid), "length");
    };
    let cycle = |rank: &MemoryRank, previous_replies| {
        rank.frontend.push(release_kv());
        assert!(
            matches!(&rank.frontend.wait_replies(previous_replies + 1)[previous_replies],
                         ControlOutput::ReleaseMemoryOccupation(reply) if reply.success)
        );
        rank.frontend.push(resume_kv());
        assert!(
            matches!(&rank.frontend.wait_replies(previous_replies + 2)[previous_replies + 1],
                         ControlOutput::ResumeMemoryOccupation(reply) if reply.success)
        );
        rank.frontend.push(resume_scheduler());
        assert!(
            matches!(&rank.frontend.wait_replies(previous_replies + 3)[previous_replies + 2],
                         ControlOutput::ResumeScheduler(reply) if reply.success)
        );
    };
    let reader_replies = std::cell::Cell::new(0usize);
    let try_read = |endpoint: &str, rid: &str| -> (u64, Vec<(String, Vec<u8>)>) {
        reader.frontend.push(EngineRequest::Control(Box::new(
            ControlRequest::FlushCache(FlushCacheReqInput {
                rid: None,
                http_worker_ipc: None,
            }),
        )));
        let next = reader_replies.get() + 1;
        reader_replies.set(next);
        assert!(matches!(&reader.frontend.wait_replies(next)[next - 1],
                         ControlOutput::FlushCache(reply) if reply.success));
        let mut tokens = prefix.clone();
        tokens.push(900);
        let EngineRequest::Add(mut request) = add_req(rid, tokens, 1) else {
            unreachable!()
        };
        request.peer_holder = Some(endpoint.to_owned());
        request.peer_expected_tokens = Some(prefix.len() as u64);
        let before = scheduler.lock().peer_stats().landed_tokens;
        reader.frontend.push(EngineRequest::Add(request));
        assert_eq!(reader.frontend.wait_finished(rid), "length");
        let landed = scheduler.lock().peer_stats().landed_tokens - before;
        (landed, reads.try_iter().collect())
    };
    let check_bytes = |reports: Vec<(String, Vec<u8>)>, session, value| {
        assert!(!reports.is_empty(), "expected native READ for {session}");
        for (reported_session, bytes) in reports {
            assert_eq!(reported_session, session);
            assert!(!bytes.is_empty());
            assert!(bytes.iter().all(|&byte| byte == value));
        }
    };

    // Round 1 (holder epoch=1): initial read over "adxl-holder".
    seed(&holder, "seed-r1");
    let (landed, reports) = try_read(&holder_endpoint, "read-r1");
    assert_eq!(landed, prefix.len() as u64);
    check_bytes(reports, "adxl-holder", 11);

    // Round 2 (asymmetric holder-only remap, epoch=2, same session "adxl-holder"):
    // live reader must rediscover and read fresh post-remap bytes (22).
    cycle(&holder, 0);
    seed(&holder, "seed-r2");
    let (landed, reports) = try_read(&holder_endpoint, "read-r2");
    assert_eq!(landed, prefix.len() as u64);
    check_bytes(reports, "adxl-holder", 22);

    // Round 3 (both holder and reader remap, preserving engine & session_owners):
    // holder epoch=3, reader epoch=2; reader must read fresh bytes (33).
    cycle(&holder, 3);
    cycle(&reader, reader_replies.get());
    reader_replies.set(reader_replies.get() + 3);
    seed(&holder, "seed-r3");
    let (landed, reports) = try_read(&holder_endpoint, "read-r3");
    assert_eq!(landed, prefix.len() as u64);
    check_bytes(reports, "adxl-holder", 33);

    // Remap the reader once more without reading. This makes the next fence
    // depend on preserving session_owners across reader-only remaps.
    cycle(&reader, reader_replies.get());
    reader_replies.set(reader_replies.get() + 3);

    // Round 4 (holder restarts with incarnation=2 reusing "adxl-holder"):
    // because reader retained session_owners across its own engine reuse,
    // cross-incarnation reuse MUST still be fenced with zero native reads.
    stop_h1.store(true, Ordering::Relaxed);
    holder.thread.join().unwrap().unwrap();
    let (restarted, _, _) = start(
        holder_port,
        2,
        test_layout(4 * STRIDE, "adxl-holder"),
        None,
        Arc::new(arena),
        stop.clone(),
    );
    seed(&restarted, "seed-r4-restarted");
    let failed_before = scheduler.lock().peer_stats().failed_landings;
    for attempt in 0..5 {
        let (landed, reports) = try_read(&holder_endpoint, &format!("read-r4-fenced-{attempt}"));
        assert_eq!(landed, 0);
        assert!(reports.is_empty());
        if scheduler.lock().peer_stats().failed_landings > failed_before {
            break;
        }
    }
    assert_eq!(
        scheduler.lock().peer_stats().failed_landings,
        failed_before + 1
    );

    stop.store(true, Ordering::Relaxed);
    restarted.thread.join().unwrap().unwrap();
    reader.thread.join().unwrap().unwrap();
}
