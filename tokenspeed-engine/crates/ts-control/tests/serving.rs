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

//! The Rust control plane end to end without a GPU: a `ts-client` frontend,
//! the engine-side wire, the real scheduler and a stand-in for the device.
//!
//! The stand-in samples a request's `k`-th generated token as `1000 + k`
//! (from 0), so outputs say exactly which tokens each request was given.
//! Several ranks run as threads with their own schedulers and devices,
//! connected by a real collective mesh.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    ffi::CString,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, Once, PoisonError,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use pyo3::{prelude::*, types::PyDict};
use ts_client::{
    ClientConfig, ClientListener, EngineClient, LoadBalance, OutputChunk, RequestStream, Routing,
};
use ts_collective::{Group, Listener, Mesh, Reduce};
use ts_control::{
    batch_log::BatchLogConfig,
    control::ControlConfig,
    eplb::{Algorithm, Controller, EplbConfig, EplbSpecs, SlotMoves},
    event_loop::{
        CompletedForward, DataPlane, DataPlaneError, Dispatch, DpRound, EventLoop, Frontend, Load,
        LoopConfig, LoopError, PrefillDelay, Ranks, Subsystems,
    },
    grammar::{GrammarCompiler, GrammarConfig, GrammarKey, Grammars, ReasoningGrammar},
    health::{Health, HealthLifecycle},
    ingress::{Admission, IngressLimits, LogprobServability},
    kv_events::{KvEventProgress, KvEventPublisher, KvEventsConfig},
    output::{ForwardResult, LogprobPlan, OutputProcessor, RequestLogConfig, Role, StreamedOutput},
    shared_l2::{LookupReplySender, PoolClient, PoolError},
    startup,
    transport::EngineTransport,
};
use ts_l3::{
    monotonic_clock, Executor, ExecutorConfig, GroupLayout, HostBuffer, HostLayout, IoResult,
    MemoryStore, Namespace, Operation, Range, StorageCompletion, StorageKey, Store, StoreError,
};
use ts_metrics::{EngineLabels, EngineMetrics, Exporter, MetricsConfig};
use ts_pd::{
    BootstrapInfo, EmbeddingItem, EmbeddingReceiver, LandedItem, LandedItems, PdError, PdEvent,
    Received, RemotePrefill, TransferPeer, TransferPoll,
};
use ts_scheduler::{
    profile, CacheEvent, CacheEventKind, CacheOpKind, CacheOpView, ExecutionPlan, ForwardEvent,
    ForwardEventKind, RequestSpec, Scheduler, SharedL2AnswerView, SharedL2LookupView,
    SharedL2OpKind, SharedL2OpView, SharedL2ProxyBlockView, StorageKeyView, StorageRound,
    StorageTickView,
};
use ts_wire::{
    codec::{Dict, StrOrList},
    control::{
        FlushCacheReqInput, GetAdmissionReqInput, GetAdmissionReqOutput,
        GetSharedPrefixPublicationReqInput, GetSharedPrefixPublicationReqOutput,
        IsSchedulerPausedReqInput, IsSleepingReqInput, PauseSchedulerReqInput, ProfileReq,
        ReleaseMemoryOccupationReqInput, ReloadForwardReqInput, ResumeMemoryOccupationReqInput,
        ResumeSchedulerReqInput, UpdateWeightFromDiskReqInput,
        UpdateWeightsFromDistributedReqInput, PROFILE_START,
    },
    multimodal::{Modality, MultimodalDataItem, MultimodalInputs},
    ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineRequest, SamplingParams,
    TokenizedGenerateReqInput, Value,
};
use zeromq::{DealerSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

// The EPD tests' CPU stand-in for the transfer engine, shared so the serving
// binary compiles it once.
#[path = "../../ts-pd/src/tests_support.rs"]
mod native;

fn interpreter() {
    static START: Once = Once::new();
    START.call_once(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
        Python::attach(|py| {
            let module = ts_scheduler::python_module(py).unwrap();
            py.import("sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .set_item("tokenspeed_scheduler.tokenspeed_scheduler_ext", module)
                .unwrap();
            let package = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../tokenspeed-scheduler/python"
            );
            py.import("sys")
                .unwrap()
                .getattr("path")
                .unwrap()
                .call_method1("insert", (0, package))
                .unwrap();
        });
    });
}

const MAX_SCHEDULED_TOKENS: usize = 256;

/// The cache the scheduler manages besides the device pages.
#[derive(Clone, Copy)]
enum Tiers {
    /// None: no op ever needs an acknowledgment.
    DeviceOnly,
    /// A retraction snapshot pool, with a retraction forced every few plans.
    ForcedRetraction,
    /// A Host L2 tier that published prefixes are written back to.
    HostL2,
    /// A Host L2 tier that what the Device evicts is written back to.
    HostL2WriteBack,
    DiskQuarantined,
    /// A Disk tier disabled with a still-pending issued write that never
    /// retires (not marked quarantined), exercising clear drain timeout.
    DiskStalledDisabled,
    /// `HostL2WriteBack` beside `ForcedRetraction`'s snapshot pool and
    /// retractions, on 64 usable Full blocks, few enough that restores evict
    /// cache.
    HostL2WriteBackForcedRetraction,
    /// A Host L2 tier backed by an L3 store, which holds every prefix page
    /// a query asks for.
    L3,
    /// A Host tier that is the proxy of a shared L2 pool.
    SharedL2,
    /// A shared L2 pool with KV and recurrent State in separate or mixed writes.
    SharedL2State {
        max_keys_per_write: usize,
    },
}

/// The scheduler over `tiers` for `role`, its KV cache split over
/// `kv_shard_count` shards: an LCM block then packs one Full block per
/// shard, so the Device keeps 512 usable Full blocks (64 on
/// `HostL2WriteBackForcedRetraction`) and a tier with Host pages 1024, the
/// counts the tests' numbers rely on.
fn new_scheduler(tiers: Tiers, role: Role, kv_shard_count: usize, setup: &Setup) -> Scheduler {
    interpreter();
    let max_scheduled_tokens = setup.max_scheduled_tokens.unwrap_or(MAX_SCHEDULED_TOKENS);
    let device_pages = setup.device_pages.unwrap_or(513);
    let resident_requests = setup.resident_requests.unwrap_or(8);
    let host_blocks = setup.l3_host_blocks.unwrap_or(1024);
    let forced_interval = setup.debug_force_retraction_interval.unwrap_or(3);
    let policy = if setup.deferred_allocation {
        "Deferred"
    } else {
        "Early"
    };
    let role = match role {
        Role::Plain => "Fused",
        Role::Prefill => "P",
        Role::Decode => "D",
    };
    let tiers = match tiers {
        Tiers::DeviceOnly => "",
        Tiers::ForcedRetraction => {
            "cfg.num_snapshot_pages = 65\n\
             cfg.max_retracted_requests = 8\n\
             cfg.debug_force_retraction_interval = forced_interval"
        }
        Tiers::HostL2 => {
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough"
        }
        Tiers::HostL2WriteBack => {
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack"
        }
        Tiers::DiskQuarantined | Tiers::DiskStalledDisabled => {
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 65\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack\n\
             cfg.num_disk_pages = 33\n\
             cfg.disk_config = ts.DiskConfig(max_operations=4, max_blocks_per_operation=64,\n\
                 max_host_blocks=64, max_write_host_blocks=64, max_queued_cleanings=64,\n\
                 min_prefetch_tokens=1, wait_timeout_us=1000, ready_timeout_us=1000,\n\
                 min_clean_tokens=0, require_reuse_for_cleaning=False)"
        }
        Tiers::HostL2WriteBackForcedRetraction => {
            "cfg.num_device_pages = 64 // cfg.cache_groups[0].shard_count + 1\n\
             cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack\n\
             cfg.num_snapshot_pages = 65\n\
             cfg.max_retracted_requests = 8\n\
             cfg.debug_force_retraction_interval = forced_interval"
        }
        Tiers::L3 => {
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough\n\
             cfg.enable_l3_storage = True\n\
             cfg.storage_config = ts.StorageConfig(\n\
                 8, 8, storage_host_credits, 64, 1024, 1, 10**9, 10**9,\n\
                 storage_pressure_high, storage_pressure_low)"
        }
        Tiers::SharedL2 => {
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough\n\
             cfg.shared_l2_config = ts.SharedL2Config(max_writes_in_flight=2, max_keys_per_write=64)"
        }
        Tiers::SharedL2State { max_keys_per_write } => &format!(
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = 1025\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough\n\
             cfg.shared_l2_config = ts.SharedL2Config(max_writes_in_flight=4, max_keys_per_write={max_keys_per_write})\n\
             state = ts.CacheGroupConfig('state', 0, cfg.num_device_pages, ts.AttnKind.State)\n\
             cfg.cache_groups = [*cfg.cache_groups, state]"
        ),
    };
    let l3_default_pressure = if setup.l3_default_pressure {
        "True"
    } else {
        "False"
    };
    let kv_events = if setup.enable_kv_cache_events {
        "True"
    } else {
        "False"
    };
    let code = format!(
        r#"
import tokenspeed_scheduler as ts
cfg = ts.SchedulerConfig()
cfg.prefix_granularity = 16
cfg.max_scheduled_tokens = {max_scheduled_tokens}
cfg.max_batch_size = 8
cfg.max_resident_requests = {resident_requests}
cfg.num_device_pages = ({device_pages} - 1) // {kv_shard_count} + 1
cfg.num_snapshot_pages = 1
cfg.enable_kv_cache_events = {kv_events}
forced_interval = {forced_interval}
cfg.cache_groups = [ts.CacheGroupConfig(group_id="full_attention", block_granularity=16,
                                        total_pages={device_pages}, attn_kind=ts.AttnKind.Full,
                                        cache_blocks_per_lcm_block={kv_shard_count},
                                        shard_count={kv_shard_count})]
cfg.role = ts.SchedulerConfig.Role.{role}
if cfg.role == ts.SchedulerConfig.Role.P:
    cfg.decode_allocation_policy = ts.SchedulerConfig.DecodeAllocationPolicy.{policy}
if cfg.role != ts.SchedulerConfig.Role.Fused:
    cfg.cache_groups[0].transfer_policy = ts.CacheTransferPolicy.FullSuffix
storage_host_credits = min(64, {host_blocks} // {kv_shard_count})
if {l3_default_pressure}:
    storage_pressure_high = ts.StoragePressure(8, 256 * 1024 * 1024, 500_000)
    storage_pressure_low = ts.StoragePressure(4, 128 * 1024 * 1024, 250_000)
else:
    storage_pressure_high = ts.StoragePressure(64, 2**40, 10**9)
    storage_pressure_low = ts.StoragePressure(32, 2**39, 5 * 10**8)
{tiers}
if cfg.num_host_pages > 1:
    cfg.num_host_pages = {host_blocks} // {kv_shard_count} + 1
if cfg.num_host_pages > 1 or cfg.num_snapshot_pages > 1:
    cfg.host_group_packing = [group.cache_blocks_per_lcm_block for group in cfg.cache_groups]
result = ts.Scheduler(cfg)
"#
    );
    Python::attach(|py| {
        let globals = PyDict::new(py);
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
    })
}

/// The prompt logprob the fake device reports for the token after prompt
/// position `p`, and the alternatives of a row whose own logprob is
/// `logprob`: itself as `id`, then lower ones with ids 900, 901, ...
fn fake_prompt_logprob(p: i64) -> f64 {
    -(p as f64 + 1.0) / 10.0
}

fn fake_alternatives(logprob: f64, id: i32, k: usize) -> (Vec<f64>, Vec<i32>) {
    (0..k)
        .map(|r| {
            if r == 0 {
                (logprob, id)
            } else {
                (logprob - r as f64, 900 + r as i32)
            }
        })
        .unzip()
}

/// What the device computes for a forward's logprob plan: the planned prompt
/// rows (the prompt is `1..=n`, so the token after position `p` is `p + 2`)
/// and the prefill rows' sampled-token alternatives.
fn fake_logprobs(plan: &LogprobPlan, result: &mut ForwardResult) {
    if let Some(input) = &plan.input {
        let mut values = Vec::new();
        let mut tops = (Vec::new(), Vec::new());
        for (&count, &start) in input.counts.iter().zip(&input.position_starts) {
            for p in start..start + count {
                values.push(fake_prompt_logprob(p));
                let (top_values, top_ids) =
                    fake_alternatives(fake_prompt_logprob(p), p as i32 + 2, input.top_k);
                tops.0.push(top_values);
                tops.1.push(top_ids);
            }
        }
        result.input_token_logprobs = Some(values);
        if input.top_k > 0 {
            result.input_top_logprobs = Some(tops);
        }
    }
    if plan.sampled_top_k > 0 {
        let logprobs = result.output_logprobs.as_ref().expect("set above");
        let rows: Vec<_> = result
            .output_tokens
            .iter()
            .zip(logprobs)
            .map(|(&token, &logprob)| fake_alternatives(logprob, token, plan.sampled_top_k))
            .collect();
        result.output_top_logprobs = Some(rows.into_iter().unzip());
    }
}

/// One token-history seed as the device saw it: (slot, prefix).
type HistorySeed = (i32, Vec<i32>);

/// One row's n-gram window as the device saw it: (position, window).
type NgramRow = (i64, Vec<i32>);

/// How long a fake forward takes; long enough that a request with a large
/// budget is still running when the test acts on it.
const FORWARD_TIME: Duration = Duration::from_millis(1);

/// One plan as a rank ran it: the cache-event polls before it, its
/// forward's request ids and its cache ops.
type ExecutedPlan = (usize, Vec<String>, Vec<CacheOpView>);

/// One prefill row as a rank ran it: its plan's index, its request and the
/// prefix it started behind.
type PrefillRow = (usize, String, i32);

/// Stands in for the device: results are ready when the forward returns,
/// and a cache op is acknowledged once, on the first poll after it ran or
/// `ack_polls` polls later, and never while `ack_gate` is closed.
#[derive(Default)]
struct FakeDevice {
    completion_gate: Option<Arc<Gate>>,
    /// Hold result delivery after the device completion time was captured.
    completion_return_gate: Option<Arc<Gate>>,
    /// Holds the ordinary release after a valid business commit.
    release_gate: Option<Arc<Gate>>,
    image_queue: Option<Arc<Mutex<Vec<Admission>>>>,
    /// Metadata replies must precede the next device dispatch.
    required_demote_ack: Option<Arc<Mutex<Vec<ControlOutput>>>>,
    /// Exported gauges checked against the actual dispatch.
    metrics_dir: Option<PathBuf>,
    /// Every data-plane admission must already have a fresh identity.
    last_admission: u64,
    /// Tokens generated per request so far.
    generated: HashMap<String, i32>,
    /// Each released request with the tokens it was given.
    released: Arc<Mutex<Vec<(String, i32)>>>,
    /// Every plan run, in order.
    plans: Arc<Mutex<Vec<ExecutedPlan>>>,
    forward_gate: Arc<Gate>,
    finish_forward_on_admit: Option<&'static str>,
    /// Every prefill row's request ID and matching prefix length.
    prefill_prefixes: Arc<Mutex<Vec<(String, i32)>>>,
    prefill_lengths: Arc<Mutex<Vec<(String, i32)>>>,
    /// Cache ops run and not acknowledged yet, in the order they ran, each
    /// with the polls it still waits.
    unacknowledged: Vec<(usize, CacheOpView)>,
    /// The polls a cache op waits after the first one before it is
    /// acknowledged.
    ack_polls: usize,
    /// The replay polls a retirement waits after the first, or disabled.
    replay_ack_polls: Option<usize>,
    replay_pending: VecDeque<(u64, usize)>,
    replay_completed: u64,
    replay_retirement_gate: Option<Arc<Gate>>,
    launch_gate: Option<Arc<Gate>>,
    probe_admission_gate: Option<Arc<Gate>>,
    probe_admission_reached: Arc<AtomicBool>,
    /// Cache-event polls so far.
    polls: usize,
    /// While closed, a poll acknowledges nothing.
    ack_gate: Arc<Gate>,
    /// Every acknowledgment sent, in order: the poll that sent it, its kind
    /// and op id.
    acknowledged: Arc<Mutex<Vec<(usize, CacheEventKind, u32)>>>,
    /// Idle forwards run for attention-DP peers.
    idle_forwards: Arc<Mutex<usize>>,
    idle_liveness_graphs: Arc<AtomicUsize>,
    idle_metadata_widths: Arc<Mutex<Option<[usize; 3]>>>,
    idle_synchronizations: Arc<AtomicUsize>,
    fail_idle_sync: bool,
    /// A pipeline stage before the last: it samples nothing meaningful.
    placeholder_stage: bool,
    /// Every forward's n-gram windows: (position, window) per row.
    ngram: Arc<Mutex<Vec<NgramRow>>>,
    /// Every token-history seed: (slot, prefix).
    history: Arc<Mutex<Vec<HistorySeed>>>,
    /// PD: the transfers this engine's peer node sees.
    wire: Option<Arc<Mutex<Wire>>>,
    /// PD: each admitted request's room.
    rooms: HashMap<String, u64>,
    /// PD, D role: every landing, in order.
    landed: Arc<Mutex<Vec<Landing>>>,
    /// Control operations the device ran, in order.
    device_ops: Arc<Mutex<Vec<String>>>,
    /// Version identities seen by the fake weight loader, in execution order.
    weight_load_versions: Arc<Mutex<Vec<Option<String>>>>,
    /// Results published after the control plane's all-rank agreement.
    weight_commits: Arc<Mutex<Vec<bool>>>,
    /// Inject a local loading failure while other ranks succeed.
    fail_weight_update: bool,
    fail_completion: bool,
    /// A test-only device callback after the stand-in loader executes.
    weight_update_hook: Option<fn(&ControlRequest)>,
    /// The rank's load prerequisites refuse (weights released, KV still
    /// resident); a test clears it before retrying.
    weight_load_refused: Arc<AtomicBool>,
    /// Model a discard-policy prerequisite on one rank.
    discard_memory: bool,
    /// Inject a device error after release was admitted.
    fail_memory_release: bool,
    /// Inject a device error after wake was admitted.
    fail_memory_resume: bool,
    /// Count prerequisite checks while a queued load yields to cache I/O.
    weight_load_checks: Arc<AtomicUsize>,
    /// EPLB: this rank's EP rank, which skews the load it counts.
    ep_rank: usize,
    /// Inject a failed device update when the real EPLB window changes.
    fail_expert_recording: bool,
    /// EPLB: the placement the experts sit in, as the routing tables say.
    placement: Arc<Mutex<Vec<Vec<i32>>>>,
    /// The forwards committed so far.
    commits: Arc<Mutex<usize>>,
    /// Each prefill row run: its plan's index, its request and the prefix
    /// it started behind.
    prefixes: Arc<Mutex<Vec<PrefillRow>>>,
    /// EPLB: every chunk applied, with its layers' rows.
    applied: Applied,
    /// EPD: requests admitted once their embeddings were received, in order.
    epd_admitted: Arc<Mutex<Vec<String>>>,
    /// Available device capacity for an embedding reservation, in rows.
    epd_available_rows: Option<i64>,
    /// EPD: the data-plane calls in the order they ran.
    epd_log: Arc<Mutex<Vec<EpdCall>>>,
    /// EPD: receive slots published and not yet reported copied out.
    epd_copying: Vec<usize>,
    /// EPD: slots reported copied out.
    epd_released: Arc<Mutex<Vec<usize>>>,
    /// Grammar: each constrained request's matcher handle.
    grammars: HashMap<String, u64>,
    /// The requests among them whose matcher is a thinking budget.
    thinking: HashSet<String>,
}

/// EPLB chunks applied: their layers and those layers' new rows.
type Applied = Arc<Mutex<Vec<(Vec<usize>, Vec<Vec<i32>>)>>>;

/// EPD: one data-plane call, in the order the fake device ran it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum EpdCall {
    Publish {
        rid: String,
        indices: Vec<usize>,
    },
    /// A round with nothing landed still publishes, to settle the pending
    /// draft round at the same point on every rank.
    PublishNothing,
    Rebuild {
        rid: String,
        indices: Vec<usize>,
    },
    Release {
        slots: Vec<usize>,
    },
}

/// The toy vocabulary's grammar settings (`ts-grammar`'s fixture: a, b, {, },
/// ", x, :, ",", and the stop token 8).
/// The grammar `Setup::grammar_timeouts` times out.
const TIMED_OUT_GRAMMAR: &str = "a(b|x)";

fn toy_grammar_config() -> GrammarConfig {
    GrammarConfig {
        tokenizer_info: include_str!("../../ts-grammar/tests/fixtures/toy_tokenizer_info.json")
            .to_owned(),
        any_whitespace: true,
        compile_timeout: Duration::from_secs(30),
        max_retries: 2,
        json_framing: None,
    }
}

fn toy_grammars() -> Grammars {
    Grammars::new(toy_grammar_config()).unwrap()
}

/// Hold compilation off the scheduling loop, then compile the real grammar.
struct HeldGrammarCompiler {
    compiler: ts_grammar::Compiler,
    gate: Arc<Gate>,
}

impl HeldGrammarCompiler {
    fn new(gate: Arc<Gate>) -> Self {
        let info =
            ts_grammar::TokenizerInfo::from_json(&toy_grammar_config().tokenizer_info).unwrap();
        Self {
            compiler: ts_grammar::Compiler::new(&info, 1).unwrap(),
            gate,
        }
    }
}

impl GrammarCompiler for HeldGrammarCompiler {
    fn compile(&self, key: &GrammarKey) -> Result<ts_grammar::CompiledGrammar, String> {
        self.gate.pass();
        assert_eq!(key.kind, "regex");
        self.compiler
            .compile(ts_grammar::GrammarKind::Regex, &key.source, true)
            .map_err(|error| error.to_string())
    }
}

/// The lowest token the matcher behind `handle` allows next; a finished
/// grammar is left alone, as the data plane's fill does, and its row samples
/// anything.
#[allow(unsafe_code)]
fn lowest_allowed(handle: u64) -> i32 {
    let entries: HashMap<&str, usize> = ts_grammar::table::entries().into_iter().collect();
    // SAFETY: the entries' own addresses, with their signatures.
    let (is_terminated, fill) = unsafe {
        (
            std::mem::transmute::<usize, extern "C" fn(u64) -> i32>(entries["is_terminated"]),
            std::mem::transmute::<usize, extern "C" fn(u64, usize, i64, i64, i32) -> i32>(
                entries["fill_bitmask"],
            ),
        )
    };
    if is_terminated(handle) == 1 {
        return 0;
    }
    let mut bitmask = [0i32; 1];
    assert_eq!(fill(handle, bitmask.as_mut_ptr() as usize, 1, 1, 0), 0);
    (0..9)
        .find(|token| bitmask[0] >> token & 1 == 1)
        .expect("some token is allowed")
}

/// The toy vocabulary's thinking markers: ids inside its nine tokens.
const THINK_OPEN: i32 = 7;
const THINK_CLOSE: i32 = 8;

/// A reasoning parser with markers [`THINK_OPEN`] and [`THINK_CLOSE`].
fn thinking_markers() -> ReasoningGrammar {
    ReasoningGrammar {
        continues: String::new(),
        may_open: String::new(),
        schema_slot: String::new(),
        bounded: None,
        budget_slot: String::new(),
        markers: Some((THINK_OPEN, THINK_CLOSE)),
        implicit_closer: vec![],
        boundary: None,
    }
}

/// The lowest token the matcher behind `handle` allows other than `avoid`,
/// or `avoid` when it is the only one.
#[allow(unsafe_code)]
fn lowest_allowed_but_not(handle: u64, avoid: i32) -> i32 {
    let entries: HashMap<&str, usize> = ts_grammar::table::entries().into_iter().collect();
    // SAFETY: the entries' own addresses, with their signatures.
    let fill = unsafe {
        std::mem::transmute::<usize, extern "C" fn(u64, usize, i64, i64, i32) -> i32>(
            entries["fill_bitmask"],
        )
    };
    let mut bitmask = [0i32; 1];
    assert_eq!(fill(handle, bitmask.as_mut_ptr() as usize, 1, 1, 0), 0);
    (0..9)
        .find(|&token| token != avoid && bitmask[0] >> token & 1 == 1)
        .or_else(|| (0..9).find(|&token| bitmask[0] >> token & 1 == 1))
        .expect("some token is allowed")
}

/// A D-role landing: the drafter candidates and the slot made ready.
type Landing = (Option<(i32, Vec<i32>)>, Option<i32>);

/// What two PD engines' stand-in transfer peers share, by room.
#[derive(Default)]
struct Wire {
    /// Decode registrations that carried an embedding readiness proof, by rank.
    ready_routes: Vec<(usize, u64, String)>,
    rooms: HashMap<u64, WireRoom>,
    /// How many attention-TP ranks the prefill engine has; each sends its
    /// part of a request's KV.
    prefill_ranks: usize,
}

#[derive(Default)]
struct WireRoom {
    /// One-shot observation made while the transport is polling this room.
    on_poll: Option<Box<dyn FnOnce() + Send>>,
    /// The decode engine connected to the room.
    decode_registered: bool,
    /// The decode engine admitted the pages, in this slot.
    preallocated: Option<i32>,
    /// The prefill engine sent the KV and this first token.
    sent: Option<i32>,
    /// The prefill ranks that sent their part of the KV.
    sent_by: Vec<usize>,
    /// The transfer breaks.
    fails: bool,
    /// Decode rejected a room still awaiting cancellation acknowledgments.
    retiring: bool,
    /// The transfer breaks on this prefill rank alone.
    fails_on_prefill_rank: Option<usize>,
    /// Cancellation was requested; the peer must still acknowledge retirement.
    cancel_pending: bool,
    /// Keep the cancellation acknowledgment pending, as an in-flight write does.
    hold_cancel: bool,
    /// Delay reporting a successful KV transfer until the test opens the gate.
    transfer_gate: Option<Arc<Gate>>,
    /// The decode engine admits the pages once the prefill engine dispatched
    /// a forward of this room's prompt.
    preallocated_once_dispatched: bool,
}

/// A stand-in transfer peer over a [`Wire`]: a transfer advances as soon as
/// both engines' devices did their part, as every rank of the replica sees
/// it.
struct FakePeer {
    role: Role,
    rank: usize,
    wire: Arc<Mutex<Wire>>,
    /// Deferred prefill waits only for its destination, not for bootstrap.
    deferred: bool,
    /// Tracked requests: rid, room, bootstrapped, failure reported.
    tracked: Vec<(String, u64, bool, bool)>,
}

impl TransferPeer for FakePeer {
    fn register_at_route(
        &mut self,
        rid: &str,
        bootstrap: &BootstrapInfo,
        version: Option<String>,
    ) -> Result<(), PdError> {
        if let Some(version) = version {
            self.wire
                .lock()
                .unwrap()
                .ready_routes
                .push((self.rank, bootstrap.room, version));
        }
        self.register(rid, bootstrap)
    }

    fn register(&mut self, rid: &str, bootstrap: &BootstrapInfo) -> Result<(), PdError> {
        if self.tracked.iter().any(|(id, ..)| id == rid) {
            return Err(PdError::Peer(format!(
                "request {rid} is already registered with the transfer peer"
            )));
        }
        if let Some((existing, ..)) = self
            .tracked
            .iter()
            .find(|(_, room, ..)| *room == bootstrap.room)
        {
            return Err(PdError::Peer(format!(
                "bootstrap room {} for request {rid} is already active for request {existing}",
                bootstrap.room
            )));
        }
        if self.role == Role::Decode {
            self.wire
                .lock()
                .unwrap()
                .rooms
                .entry(bootstrap.room)
                .or_default()
                .decode_registered = true;
        }
        self.tracked
            .push((rid.to_owned(), bootstrap.room, false, false));
        Ok(())
    }

    /// As `ts-pd`'s peers poll: each rank reads its view of every tracked
    /// transfer, the replica agrees on the least advanced one, and the
    /// agreed state is acted on. The wire is unlocked while the replica
    /// agrees: the other ranks lock it to read their own views first.
    fn poll(&mut self, mesh: &mut Mesh, replica: &Group) -> Result<Vec<PdEvent>, PdError> {
        if self.tracked.is_empty() {
            return Ok(Vec::new());
        }
        let (role, rank) = (self.role, self.rank);
        let polls: Vec<i64> = {
            let mut wire = self.wire.lock().unwrap();
            let prefill_ranks = wire.prefill_ranks;
            self.tracked
                .iter()
                .flat_map(|(_, room, bootstrapped, _)| {
                    let room = wire.rooms.entry(*room).or_default();
                    if let Some(observe) = room.on_poll.take() {
                        observe();
                    }
                    let poll = if room.fails
                        || room.cancel_pending
                        || (role == Role::Prefill && room.fails_on_prefill_rank == Some(rank))
                    {
                        TransferPoll::Failed
                    } else if !*bootstrapped {
                        let connected = match role {
                            Role::Prefill => room.preallocated.is_some(),
                            _ => room.decode_registered,
                        };
                        if connected {
                            TransferPoll::Bootstrapped
                        } else {
                            TransferPoll::Bootstrapping
                        }
                    } else {
                        // The KV left this prefill rank, or arrived from
                        // every one.
                        let sent = room.preallocated.is_some()
                            && room
                                .transfer_gate
                                .as_ref()
                                .is_none_or(|gate| *gate.open.lock().unwrap())
                            && match role {
                                Role::Prefill => room.sent_by.contains(&rank),
                                _ => room.sent_by.len() == prefill_ranks,
                            };
                        if sent {
                            TransferPoll::Success
                        } else {
                            TransferPoll::Bootstrapped
                        }
                    };
                    // Retirement must agree too: hold_cancel can change
                    // between ranks polling the shared wire.
                    [poll as i64, i64::from(!room.hold_cancel)]
                })
                .collect()
        };
        let agreed = if replica.size() > 1 {
            mesh.all_reduce(replica, &polls, Reduce::Min)?
        } else {
            polls
        };

        let mut wire = self.wire.lock().unwrap();
        let mut events = Vec::new();
        let mut agreed = agreed.chunks_exact(2);
        let deferred = self.deferred && role == Role::Prefill;
        self.tracked
            .retain_mut(|(rid, room, bootstrapped, failed)| {
                let state = agreed.next().expect("one state per tracked request");
                let (poll, retired) = (state[0], state[1]);
                if wire.rooms.get(room).is_some_and(|room| room.retiring) {
                    events.push(PdEvent::BootstrapFailed {
                        rid: rid.clone(),
                        room: *room,
                    });
                    events.push(PdEvent::Stopped(rid.clone()));
                    return false;
                }
                let room = wire.rooms.entry(*room).or_default();
                match TransferPoll::from_wire(poll).unwrap_or(TransferPoll::Failed) {
                    TransferPoll::Failed => {
                        // Failure ends the output before held writes retire.
                        room.fails = true;
                        if !*failed {
                            events.push(PdEvent::Failed(rid.clone()));
                            *failed = true;
                        }
                        if retired == 0 {
                            true
                        } else {
                            events.push(PdEvent::Stopped(rid.clone()));
                            false
                        }
                    }
                    TransferPoll::Bootstrapped if !*bootstrapped => {
                        *bootstrapped = true;
                        events.push(if deferred {
                            PdEvent::DestinationReady(rid.clone())
                        } else {
                            PdEvent::Bootstrapped(rid.clone())
                        });
                        true
                    }
                    TransferPoll::Success => {
                        events.push(match role {
                            Role::Prefill => PdEvent::Succeeded(rid.clone()),
                            _ => PdEvent::RemotePrefillDone(RemotePrefill {
                                bootstrap_topk_row: None,
                                rid: rid.clone(),
                                bootstrap_token: room.sent.expect("sent with the KV"),
                                kv_ready_at: (
                                    std::time::SystemTime::now(),
                                    std::time::Instant::now(),
                                ),
                                cached_tokens: 0,
                                bootstrap_logprob: None,
                                spec_candidate_ids: None,
                                request_pool_index: room
                                    .preallocated
                                    .expect("admitted before the KV moved"),
                            }),
                        });
                        false
                    }
                    _ => true,
                }
            });
        Ok(events)
    }

    fn send_remote_decode(&mut self, rows: ts_pd::BatchRows) -> Result<(), PdError> {
        let mut wire = self.wire.lock().unwrap();
        for (rid, &first) in rows.request_ids.iter().zip(&rows.decode_input_ids) {
            if let Some((_, room, _, _)) = self.tracked.iter().find(|(id, ..)| id == rid) {
                let room = wire.rooms.entry(*room).or_default();
                room.sent = Some(first);
                room.sent_by.push(self.rank);
            }
        }
        Ok(())
    }

    fn record_usage(
        &mut self,
        _rid: &str,
        _cached_tokens: i64,
        _bootstrap_logprob: Option<f64>,
        _bootstrap_topk_row: Option<&[u8]>,
    ) {
    }

    fn has_in_flight(&self) -> bool {
        !self.tracked.is_empty()
    }

    fn has_room(&self, room: u64) -> bool {
        self.tracked.iter().any(|(_, tracked, ..)| *tracked == room)
    }

    fn abort_room(&mut self, _: &str, _: u64) {}

    fn cancel(&mut self, rid: &str) {
        if let Some((_, room, ..)) = self.tracked.iter().find(|(id, ..)| id == rid) {
            self.wire
                .lock()
                .unwrap()
                .rooms
                .entry(*room)
                .or_default()
                .cancel_pending = true;
        }
    }
}

/// EPD: one staged request as the fake receiver tracks it.
struct FakeStaged {
    rid: String,
    items: Vec<EmbeddingItem>,
    polls: usize,
    /// Whether each item's rows were already handed to the data plane.
    handed: Vec<bool>,
}

impl FakeStaged {
    fn landed(&self) -> bool {
        self.handed.iter().all(|&handed| handed)
    }
}

/// EPD: a `lost-*` request's receive fails at its second poll; a `flip-*`
/// request's items land in opposite orders on the two ranks, and the request
/// completes earlier on the later rank; every other request's items land
/// after three polls, one more on each later rank. An item is handed over as
/// it lands, one per free slot, so a request with more items than the pool
/// has slots recycles them across rounds.
struct FakeReceiver {
    rank: usize,
    staged: Vec<FakeStaged>,
    free: Vec<usize>,
    awaiting: Vec<usize>,
    /// No request's polls advance until this many are staged.
    hold_until_staged: usize,
    /// Set once enough requests were staged: later polls keep advancing
    /// after the first of them settles out.
    started: bool,
    /// Whether this rank receives only its share of an item's rows.
    shards: bool,
}

impl EmbeddingReceiver for FakeReceiver {
    fn stage(&mut self, rid: &str, items: &[EmbeddingItem]) {
        assert!(!items.is_empty());
        self.staged.push(FakeStaged {
            rid: rid.to_owned(),
            items: items.to_vec(),
            polls: 0,
            handed: vec![false; items.len()],
        });
    }

    fn poll(&mut self) -> Received {
        let Self {
            rank,
            staged,
            free,
            awaiting,
            hold_until_staged,
            started,
            ..
        } = self;
        let mut codes = Vec::with_capacity(staged.len());
        let mut landed = Vec::new();
        let mut failures = Vec::with_capacity(staged.len());
        // Sticky: once the batch is staged, requests that settle out must
        // not freeze the ones still receiving.
        *started |= staged.len() >= *hold_until_staged;
        let running = *started;
        for entry in staged.iter_mut() {
            if !running {
                codes.push(1);
                failures.push(None);
                continue;
            }
            entry.polls += 1;
            if entry.rid.starts_with("lost") {
                let lost = entry.polls < 2;
                codes.push(i64::from(lost));
                failures.push((!lost).then(|| "the fake receive failed".to_owned()));
                continue;
            }
            // A `flip-*` request's items land on separate polls, in opposite
            // order on the two ranks, and the request completes earlier on
            // rank 1: a rank's own completion order differs from its peer's
            // without depending on when the request was staged.
            let flipped = entry.rid.starts_with("flip");
            let item_landed_at = |index: usize| {
                if !flipped {
                    3 + *rank
                } else if *rank == 0 {
                    if index == 0 {
                        6
                    } else {
                        2
                    }
                } else if index == 0 {
                    2
                } else {
                    3
                }
            };
            let mut newly = Vec::new();
            for (index, item) in entry.items.iter().enumerate() {
                if entry.handed[index] || free.is_empty() || entry.polls < item_landed_at(index) {
                    continue;
                }
                let slot = free.pop().expect("a free slot");
                awaiting.push(slot);
                entry.handed[index] = true;
                newly.push(LandedItem {
                    index: item.index,
                    slot: Some(slot),
                    row_start: 0,
                    row_count: item.rows,
                    rows: item.rows,
                    rvq_bytes: None,
                });
            }
            if !newly.is_empty() {
                landed.push(LandedItems {
                    rid: entry.rid.clone(),
                    items: newly,
                });
            }
            codes.push(if entry.landed() { 2 } else { 1 });
            failures.push(None);
        }
        Received {
            codes,
            landed,
            failures,
        }
    }

    fn settle(&mut self, codes: &[i64]) {
        assert_eq!(codes.len(), self.staged.len());
        self.staged = std::mem::take(&mut self.staged)
            .into_iter()
            .zip(codes)
            .filter(|(_, &code)| code == 1)
            .map(|(staged, _)| staged)
            .collect();
    }

    fn release(&mut self, slots: &[usize]) {
        for slot in slots {
            let position = self.awaiting.iter().position(|s| s == slot).unwrap();
            self.free.push(self.awaiting.remove(position));
        }
    }

    fn awaiting_release(&self) -> bool {
        !self.awaiting.is_empty()
    }

    fn shards(&self) -> bool {
        self.shards
    }

    fn copies_pending(&self) -> bool {
        !self.awaiting.is_empty()
    }
}

impl FakeDevice {
    fn check_completion(&self) -> Result<(), DataPlaneError> {
        if self.fail_completion {
            return Err(DataPlaneError("injected completion failure".to_owned()));
        }
        Ok(())
    }
}

impl DataPlane for FakeDevice {
    type Pending = ForwardResult;

    fn admit(&mut self, requests: &[Admission]) -> Result<(), DataPlaneError> {
        for request in requests {
            assert!(request.state.admission > self.last_admission);
            assert_eq!(request.spec.admission_id, request.state.admission);
            if self.finish_forward_on_admit == Some(request.rid.as_str()) {
                self.forward_gate.open();
            }
            if let Some(queue) = &self.image_queue {
                if request.multimodal.is_some() {
                    queue.lock().unwrap().push(request.clone());
                }
            }
            self.last_admission = request.state.admission;
            self.generated.insert(request.rid.clone(), 0);
            if request.state.origin.is_probe() {
                if let Some(gate) = &self.probe_admission_gate {
                    self.probe_admission_reached.store(true, Ordering::Release);
                    gate.pass();
                }
            }
            if let Some(bootstrap) = &request.bootstrap {
                self.rooms.insert(request.rid.clone(), bootstrap.room);
            }
        }
        Ok(())
    }

    fn execute(
        &mut self,
        plan: ExecutionPlan,
        dispatch: &Dispatch<'_>,
    ) -> Result<Option<ForwardResult>, DataPlaneError> {
        if let Some(replies) = self.required_demote_ack.take() {
            let replies = replies.lock().unwrap();
            assert!(
                matches!(replies.as_slice(),
                [ControlOutput::DemoteSessions(session), ControlOutput::DemoteCacheGroups(group)]
                if session.success && group.success),
                "metadata ACKs must arrive before dispatching the next forward"
            );
        }
        if let Some(id) = dispatch.retirement_id {
            self.replay_pending
                .push_back((id, self.replay_ack_polls.unwrap_or(0)));
        }
        let forward = dispatch.forward;
        if let Some(directory) = &self.metrics_dir {
            let gauges = exported_gauges(directory);
            assert_eq!(
                gauges["tokenspeed:num_requests_running"],
                forward.map_or(0, |batch| batch.request_ids.len()) as f64,
                "RunningBS must count only the dispatched requests"
            );
            assert!(
                gauges["tokenspeed:num_requests_waiting"]
                    >= gauges["tokenspeed:num_decode_ready_waiting_reqs"]
            );
        }
        if let Some(windows) = dispatch.ngram {
            let mut seen = self.ngram.lock().unwrap();
            seen.extend(
                windows
                    .positions
                    .iter()
                    .copied()
                    .zip(windows.tokens.iter().cloned()),
            );
        }
        if let Some(seeds) = dispatch.history {
            self.history.lock().unwrap().extend(
                seeds
                    .slots
                    .iter()
                    .copied()
                    .zip(seeds.tokens.iter().cloned()),
            );
        }
        if let Some(dp) = dispatch.dp {
            assert_eq!(
                dp.prompt_logprob_ranks.contains(&self.ep_rank),
                dispatch.logprobs.is_some_and(|plan| plan.input.is_some()),
                "the DP agreement must reflect this rank's current prompt chunk"
            );
        }
        if let Some(dp) = dispatch.dp.filter(|dp| dp.idle_forward) {
            assert!(forward.is_none(), "an idle forward replaces the batch");
            *self.idle_forwards.lock().unwrap() += 1;
            if dp.liveness_probe {
                assert!(dp.num_tokens.iter().all(|n| *n == 0));
                *self.idle_metadata_widths.lock().unwrap() = Some([
                    dp.num_tokens.len(),
                    dp.batch_sizes.len(),
                    dp.num_extends.len(),
                ]);
                self.idle_liveness_graphs.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            assert!(
                plan.needs_device() || dispatch.retirement_id.is_some(),
                "a plan without device work (e.g. remote-decode-only) must not enter DataPlane::execute"
            );
        }
        let ops = plan.cache_ops();
        self.plans.lock().unwrap().push((
            self.polls,
            forward.map_or_else(Vec::new, |batch| batch.request_ids.clone()),
            ops.clone(),
        ));
        self.unacknowledged
            .extend(ops.into_iter().map(|op| (self.ack_polls, op)));
        if let Some(wire) = &self.wire {
            let mut wire = wire.lock().unwrap();
            for rid in forward.iter().flat_map(|batch| &batch.request_ids) {
                if let Some(room) = self.rooms.get(rid) {
                    let room = wire.rooms.entry(*room).or_default();
                    if room.preallocated_once_dispatched {
                        room.preallocated.get_or_insert(1);
                    }
                }
            }
            if let Some(admitted) = plan.remote_prefill() {
                for (rid, &slot) in admitted
                    .request_ids
                    .iter()
                    .zip(&admitted.request_pool_indices)
                {
                    wire.rooms.entry(self.rooms[rid]).or_default().preallocated = Some(slot);
                    // The prefill node's token comes first.
                    self.generated.insert(rid.clone(), 1);
                }
            }
        }
        let Some(batch) = forward else {
            return Ok(None);
        };
        if let Some(gate) = &self.launch_gate {
            gate.pass();
        }
        self.prefill_prefixes.lock().unwrap().extend(
            batch.request_ids[..batch.num_extends]
                .iter()
                .cloned()
                .zip(batch.extend_prefix_lens.iter().copied()),
        );
        self.prefill_lengths.lock().unwrap().extend(
            batch.request_ids[..batch.num_extends]
                .iter()
                .cloned()
                .zip(batch.input_lengths.iter().copied()),
        );
        thread::sleep(FORWARD_TIME);
        let plan_index = self.plans.lock().unwrap().len() - 1;
        self.prefixes.lock().unwrap().extend(
            batch.request_ids[..batch.num_extends]
                .iter()
                .zip(&batch.extend_prefix_lens)
                .map(|(rid, &prefix)| (plan_index, rid.clone(), prefix)),
        );
        let mut result = ForwardResult::default();
        for (i, rid) in batch.request_ids.iter().enumerate() {
            let mid_chunk = i < batch.num_extends
                && batch.extend_prefix_lens[i] + batch.input_lengths[i] < batch.prefill_lengths[i];
            let token = if self.placeholder_stage {
                // What a stage without the LM head reports.
                -7
            } else if mid_chunk {
                0
            } else if let Some(&handle) = self.grammars.get(rid) {
                // A constrained request samples the lowest token its grammar
                // allows, read through the entries the data plane uses; a
                // thinking budget avoids its closer until the mask forces it.
                if self.thinking.contains(rid) {
                    lowest_allowed_but_not(handle, THINK_CLOSE)
                } else {
                    lowest_allowed(handle)
                }
            } else {
                let generated = self.generated.entry(rid.clone()).or_default();
                *generated += 1;
                1000 + *generated - 1
            };
            result.output_tokens.push(token);
            result.output_lengths.push(1);
        }
        // Like the sampler, the device always reports each token's logprob:
        // here -token/1000.
        result.output_logprobs = Some(
            result
                .output_tokens
                .iter()
                .map(|&token| -f64::from(token) / 1000.0)
                .collect(),
        );
        if let Some(plan) = dispatch.logprobs {
            fake_logprobs(plan, &mut result);
        }
        Ok(Some(result))
    }

    fn wait_for_completion(
        &self,
        _pending: &ForwardResult,
        timeout: Duration,
    ) -> Result<bool, DataPlaneError> {
        self.check_completion()?;
        Ok(self.forward_gate.wait(timeout))
    }

    fn complete(&mut self, pending: ForwardResult) -> Result<CompletedForward, DataPlaneError> {
        self.check_completion()?;
        self.forward_gate.pass();
        if let Some(gate) = &self.completion_gate {
            gate.pass();
        }
        let completed_at = Instant::now();
        *self.commits.lock().unwrap() += 1;
        if let Some(gate) = &self.completion_return_gate {
            gate.pass();
        }
        Ok(CompletedForward {
            result: pending,
            completed_at,
        })
    }

    fn poll_cache_events(&mut self) -> Result<Vec<CacheEvent>, DataPlaneError> {
        self.polls += 1;
        let mut events = Vec::new();
        if !*self.ack_gate.open.lock().unwrap() {
            return Ok(events);
        }
        for (polls_left, op) in std::mem::take(&mut self.unacknowledged) {
            if polls_left > 0 {
                self.unacknowledged.push((polls_left - 1, op));
                continue;
            }
            let kind = match op.kind {
                CacheOpKind::WriteBack => CacheEventKind::WriteBackDone,
                CacheOpKind::LoadBack => CacheEventKind::LoadBackDone,
                CacheOpKind::SnapshotStore => CacheEventKind::SnapshotDone,
                CacheOpKind::SnapshotRestore => CacheEventKind::RestoreDone,
                CacheOpKind::StateCommit => CacheEventKind::StateCommitDone,
                kind => return Err(DataPlaneError(format!("no fake for {kind:?}"))),
            };
            self.acknowledged
                .lock()
                .unwrap()
                .push((self.polls, kind, op.op_id));
            events.push(CacheEvent {
                kind,
                op_id: op.op_id,
            });
        }
        Ok(events)
    }

    fn replay_retirement_enabled(&self) -> bool {
        self.replay_ack_polls.is_some()
    }

    fn poll_replay_retirement(&mut self) -> Result<u64, DataPlaneError> {
        if self
            .replay_retirement_gate
            .as_ref()
            .is_some_and(|gate| !*gate.open.lock().unwrap())
        {
            return Ok(self.replay_completed);
        }
        for (_, polls_left) in &mut self.replay_pending {
            *polls_left = polls_left.saturating_sub(1);
        }
        while self
            .replay_pending
            .front()
            .is_some_and(|(_, polls)| *polls == 0)
        {
            self.replay_completed = self.replay_pending.pop_front().unwrap().0;
        }
        Ok(self.replay_completed)
    }

    fn release(
        &mut self,
        rids: &[String],
        retirement_id: Option<u64>,
    ) -> Result<(), DataPlaneError> {
        if let Some(gate) = &self.release_gate {
            gate.pass();
        }
        if let Some(id) = retirement_id {
            self.replay_pending
                .push_back((id, self.replay_ack_polls.unwrap_or(0)));
        }
        let mut released = self.released.lock().unwrap();
        for rid in rids {
            let generated = self
                .generated
                .remove(rid)
                .expect("released once, after admission");
            released.push((rid.clone(), generated));
        }
        Ok(())
    }

    fn land(
        &mut self,
        spec_candidates: Option<(i32, Vec<i32>)>,
        cache_slot: Option<i32>,
    ) -> Result<(), DataPlaneError> {
        self.landed
            .lock()
            .unwrap()
            .push((spec_candidates, cache_slot));
        Ok(())
    }

    fn complete_idle_forward(&mut self) -> Result<Instant, DataPlaneError> {
        if self.fail_idle_sync {
            return Err(DataPlaneError("injected idle stream error".to_owned()));
        }
        if let Some(gate) = &self.launch_gate {
            gate.pass();
        }
        self.idle_synchronizations.fetch_add(1, Ordering::Relaxed);
        Ok(Instant::now())
    }

    fn idle_forward(&mut self, _dp: &DpRound) -> Result<(), DataPlaneError> {
        *self.idle_forwards.lock().unwrap() += 1;
        Ok(())
    }

    fn check_weight_update(
        &mut self,
        _op: &ControlRequest,
    ) -> Result<(bool, String), DataPlaneError> {
        self.weight_load_checks.fetch_add(1, Ordering::SeqCst);
        let refused = self.weight_load_refused.load(Ordering::SeqCst);
        Ok((!refused, "local load prerequisite".to_owned()))
    }

    fn update_weights(&mut self, op: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        self.device_ops.lock().unwrap().push(op.tag().to_owned());
        let version = match op {
            ControlRequest::UpdateWeightFromDisk(request) => request.weight_version.clone(),
            ControlRequest::UpdateWeightsFromDistributed(request) => request.weight_version.clone(),
            _ => None,
        };
        self.weight_load_versions.lock().unwrap().push(version);
        if let Some(hook) = self.weight_update_hook {
            hook(op);
        }
        Ok((!self.fail_weight_update, "applied".to_owned()))
    }

    fn commit_weight_update(&mut self, success: bool) -> Result<(), DataPlaneError> {
        self.weight_commits.lock().unwrap().push(success);
        Ok(())
    }

    fn profile(&mut self, request: &ProfileReq) -> Result<(bool, String), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push(format!("profile {}", request.kind));
        Ok((true, "Succeeded".to_owned()))
    }

    fn check_memory_transition(
        &mut self,
        tags: &[String],
        release: bool,
    ) -> Result<(bool, String), DataPlaneError> {
        if self.discard_memory {
            if release && tags == ["weights"] {
                return Ok((false, "release KV before discarding weights".to_owned()));
            }
            if !release
                && tags.iter().any(|tag| tag == "kv_cache")
                && self.weight_commits.lock().unwrap().last() != Some(&true)
            {
                return Ok((false, "weights have not been committed".to_owned()));
            }
        }
        Ok((true, String::new()))
    }

    fn release_memory(&mut self, tags: &[String]) -> Result<(), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push(format!("release {}", tags.join(",")));
        if self.fail_memory_release {
            Err(DataPlaneError("injected memory release failure".to_owned()))
        } else {
            Ok(())
        }
    }

    fn reload_forward(&mut self, op: &ControlRequest) -> Result<(bool, String), DataPlaneError> {
        self.device_ops.lock().unwrap().push(op.tag().to_owned());
        Ok((!self.fail_weight_update, "reloaded".to_owned()))
    }

    fn resume_memory(&mut self, tags: &[String]) -> Result<(), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push(format!("resume {}", tags.join(",")));
        if self.fail_memory_resume {
            Err(DataPlaneError("injected memory resume failure".to_owned()))
        } else {
            Ok(())
        }
    }

    fn finish_memory_resume(&mut self) -> Result<(), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push("finish memory resume".to_owned());
        Ok(())
    }

    fn attach_grammars(
        &mut self,
        grammars: &[(String, u64, Vec<i32>)],
    ) -> Result<(), DataPlaneError> {
        for (rid, handle, stops) in grammars {
            self.grammars.insert(rid.clone(), *handle);
            // This fake tells a budget by its empty stop list; the real data
            // plane does not need to.
            if stops.is_empty() {
                self.thinking.insert(rid.clone());
            }
        }
        Ok(())
    }

    fn epd_reserve(&mut self, _admission: u64, rows: &[i64]) -> Result<bool, DataPlaneError> {
        Ok(self
            .epd_available_rows
            .is_none_or(|available| rows.iter().sum::<i64>() <= available))
    }

    fn epd_publish(&mut self, landed: &[LandedItems]) -> Result<(), DataPlaneError> {
        if landed.is_empty() {
            self.epd_log.lock().unwrap().push(EpdCall::PublishNothing);
        }
        for request in landed {
            self.epd_log.lock().unwrap().push(EpdCall::Publish {
                rid: request.rid.clone(),
                indices: request.items.iter().map(|item| item.index).collect(),
            });
            self.epd_copying
                .extend(request.items.iter().filter_map(|item| item.slot));
        }
        Ok(())
    }

    fn epd_rebuild(&mut self, requests: &[(String, Vec<usize>)]) -> Result<(), DataPlaneError> {
        for (rid, indices) in requests {
            self.epd_log.lock().unwrap().push(EpdCall::Rebuild {
                rid: rid.clone(),
                indices: indices.clone(),
            });
            self.epd_admitted.lock().unwrap().push(rid.clone());
        }
        Ok(())
    }

    /// The published rows are copied out by the next query.
    fn epd_released(&mut self) -> Result<Vec<usize>, DataPlaneError> {
        let slots = std::mem::take(&mut self.epd_copying);
        if !slots.is_empty() {
            self.epd_log.lock().unwrap().push(EpdCall::Release {
                slots: slots.clone(),
            });
        }
        self.epd_released.lock().unwrap().extend(&slots);
        Ok(slots)
    }

    fn snapshot_expert_load(&mut self) -> Result<ts_control::eplb::ExpertLoad, DataPlaneError> {
        let placement = self.placement.lock().unwrap().clone();
        // Expert 0 is hot, more so on rank 0's tokens.
        let counts: Vec<Vec<i64>> = placement
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&expert| {
                        if expert == 0 {
                            100 - 10 * self.ep_rank as i64
                        } else {
                            1
                        }
                    })
                    .collect()
            })
            .collect();
        let logical = counts
            .iter()
            .zip(&placement)
            .map(|(counts, map)| {
                let mut row = vec![0; 4];
                for (&n, &e) in counts.iter().zip(map) {
                    row[e as usize] += n;
                }
                row
            })
            .collect();
        Ok((counts, placement, logical))
    }

    fn set_expert_recording(&mut self, enabled: bool) -> Result<(), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push(format!("record {enabled}"));
        if self.fail_expert_recording {
            return Err(DataPlaneError(
                "injected expert recording failure".to_owned(),
            ));
        }
        Ok(())
    }

    fn apply_expert_placement(
        &mut self,
        layer_ids: &[usize],
        rows: &[Vec<i32>],
        _: &[SlotMoves],
    ) -> Result<(), DataPlaneError> {
        self.device_ops
            .lock()
            .unwrap()
            .push("apply expert chunk".into());
        let mut placement = self.placement.lock().unwrap();
        for (&layer, row) in layer_ids.iter().zip(rows) {
            placement[layer] = row.clone();
        }
        self.applied
            .lock()
            .unwrap()
            .push((layer_ids.to_vec(), rows.to_vec()));
        Ok(())
    }
}

fn ipc(name: &str) -> String {
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    format!(
        "ipc://{}",
        std::env::temp_dir()
            .join(format!("ts-control-{}-{name}-{n}.sock", std::process::id()))
            .display()
    )
}

/// A latch a store's queries wait on, or a device's cache acknowledgments.
#[derive(Default)]
struct Gate {
    entered: AtomicBool,
    open: Mutex<bool>,
    opened: std::sync::Condvar,
}

impl Gate {
    fn closed() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn opened() -> Arc<Self> {
        let gate = Self::default();
        *gate.open.lock().unwrap() = true;
        Arc::new(gate)
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }

    fn pass(&self) {
        self.entered.store(true, Ordering::Release);
        let open = self.open.lock().unwrap();
        drop(self.opened.wait_while(open, |open| !*open).unwrap());
    }

    fn wait(&self, timeout: Duration) -> bool {
        let open = self.open.lock().unwrap();
        if *open || timeout.is_zero() {
            return *open;
        }
        let (open, _) = self
            .opened
            .wait_timeout_while(open, timeout, |open| !*open)
            .unwrap();
        *open
    }
}

/// A remote store shared by the ranks, with observable namespace contents.
#[derive(Default)]
struct StorageProbe {
    memory: Arc<MemoryStore>,
    queries: Mutex<Vec<(Vec<String>, Vec<bool>)>>,
    puts: Mutex<Vec<Vec<String>>>,
    put_results: Mutex<Vec<bool>>,
    get_keys: Mutex<Vec<Vec<String>>>,
    removed: Mutex<Vec<String>>,
    remove_fails: AtomicBool,
    closed: AtomicBool,
    /// A failed PUT's source retirement, or normal memory-store writes.
    failed_put_retirement: Mutex<Option<bool>>,
    /// Keep a native PUT active until the test permits its return.
    put_gate: Option<Arc<Gate>>,
}

/// The L3 store behind one rank's executor (`Tiers::L3`): it holds every key
/// a query asks for, once `gate` lets the query through; a get lands its
/// leading `landed` keys (every key when `None`) and a put stores
/// everything. It counts the queries and gets it ran.
struct ScriptedStore {
    landed: Option<usize>,
    gate: Arc<Gate>,
    queries: Arc<Mutex<usize>>,
    gets: Arc<Mutex<usize>>,
    probe: Option<Arc<StorageProbe>>,
}

impl Store for ScriptedStore {
    fn failures_retire(&self) -> bool {
        true
    }

    fn batch_exists(&self, keys: &[String]) -> Result<Vec<bool>, StoreError> {
        *self.queries.lock().unwrap() += 1;
        self.gate.pass();
        if let Some(probe) = &self.probe {
            let exists = probe.memory.batch_exists(keys)?;
            probe
                .queries
                .lock()
                .unwrap()
                .push((keys.to_vec(), exists.clone()));
            return Ok(exists);
        }
        Ok(vec![true; keys.len()])
    }

    fn batch_get_into(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        *self.gets.lock().unwrap() += 1;
        if let Some(probe) = &self.probe {
            probe.get_keys.lock().unwrap().push(keys.to_vec());
            return probe.memory.batch_get_into(keys, host, ranges);
        }
        let landed = self.landed.unwrap_or(keys.len());
        Ok(IoResult {
            success: (0..keys.len()).map(|key| key < landed).collect(),
            retired: true,
            object_failures: vec![false; keys.len()],
        })
    }

    fn batch_put_from(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        if let Some(probe) = &self.probe {
            probe.puts.lock().unwrap().push(keys.to_vec());
            if let Some(gate) = &probe.put_gate {
                gate.pass();
            }
            if let Some(retired) = *probe.failed_put_retirement.lock().unwrap() {
                probe.put_results.lock().unwrap().push(retired);
                return Ok(IoResult {
                    success: vec![false; keys.len()],
                    retired,
                    object_failures: vec![false; keys.len()],
                });
            }
            let result = probe.memory.batch_put_from(keys, host, ranges)?;
            probe.put_results.lock().unwrap().push(result.retired);
            return Ok(result);
        }
        Ok(IoResult {
            success: vec![true; keys.len()],
            retired: true,
            object_failures: vec![false; keys.len()],
        })
    }

    fn remove_by_prefix(&self, prefix: &str) -> bool {
        if let Some(probe) = &self.probe {
            probe.removed.lock().unwrap().push(prefix.to_owned());
            return !probe.remove_fails.load(Ordering::SeqCst)
                && probe.memory.remove_by_prefix(prefix);
        }
        true
    }

    fn close(&self) {
        if let Some(probe) = &self.probe {
            probe.closed.store(true, Ordering::SeqCst);
        }
    }
}

/// `Tiers::L3`'s Host pool: the scheduler's 1024 Host pages, one 8-byte
/// block each, dealt among `shards` owners as the scheduler addresses them.
fn l3_layout(rank: usize, shards: usize, host_blocks: usize) -> HostLayout {
    HostLayout {
        groups: vec![GroupLayout {
            packing: 1,
            block_bytes: 8,
            shard_count: shards,
        }],
        lcm_block_bytes: 8,
        num_lcm_blocks: host_blocks / shards,
        owner_rank: rank % shards,
        tp_rank: rank,
    }
}

/// One rank's L3 executor over `store` and a pool of its own, which lives
/// for the process.
fn l3_executor(
    store: ScriptedStore,
    rank: usize,
    shards: usize,
    host_blocks: usize,
    clear_cache_drain_timeout: Duration,
) -> Executor {
    let layout = l3_layout(rank, shards, host_blocks);
    let pool: &'static mut [u8] = vec![0_u8; layout.bytes()].leak();
    Executor::start(
        Box::new(store),
        HostBuffer {
            base: pool.as_mut_ptr() as usize,
            len: pool.len(),
        },
        layout,
        Namespace {
            deployment_id: "serving".to_owned(),
            has_draft: false,
        },
        "v1",
        ExecutorConfig {
            max_operations: 8,
            max_keys_per_operation: 8,
            query_workers: 1,
            read_workers: 1,
            write_workers: 1,
            failure_threshold: 1,
            recovery_interval: Duration::from_secs(30),
            clear_cache_drain_timeout,
        },
        monotonic_clock(),
    )
}

fn storage_put(op_id: u64, hash: &str, host_block: i32) -> Operation {
    Operation::Put {
        op_id,
        keys: vec![StorageKey {
            group: 0,
            content_hash: hash.to_owned(),
            page_offset: 0,
        }],
        host_blocks: vec![host_block],
    }
}

fn wait_for_storage(executor: &Executor, count: usize) -> Vec<StorageCompletion> {
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut completions = Vec::new();
    while completions.len() < count {
        assert!(std::time::Instant::now() < deadline, "{completions:?}");
        completions.extend(executor.poll().completions);
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(completions.len(), count, "{completions:?}");
    completions
}

#[test]
fn put_cancellation_retires_queued_work_but_waits_for_running_native_io() {
    let gate = Gate::closed();
    // A failed assertion still releases the stand-in native call before
    // the executor closes; cancellation itself must never release it.
    struct Release(Arc<Gate>);
    impl Drop for Release {
        fn drop(&mut self) {
            self.0.open();
        }
    }
    let probe = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let mut executor = l3_executor(
        ScriptedStore {
            landed: None,
            gate: Gate::opened(),
            queries: Arc::default(),
            gets: Arc::default(),
            probe: Some(probe.clone()),
        },
        0,
        1,
        1024,
        Duration::from_millis(500),
    );
    let _release = Release(gate.clone());
    executor.submit(&[storage_put(1, "running", 1)]).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while probe.puts.lock().unwrap().is_empty() {
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    executor
        .submit(&[
            storage_put(2, "queued", 2),
            Operation::Cancel { op_id: 2 },
            Operation::Cancel { op_id: 1 },
        ])
        .unwrap();
    let queued = wait_for_storage(&executor, 1).remove(0);
    assert_eq!(queued.op_id, 2);
    assert_eq!(queued.success, [false]);
    assert!(queued.retired);
    assert_eq!(queued.object_failures, [false]);
    assert_eq!(probe.puts.lock().unwrap().len(), 1);
    assert!(executor.poll().completions.is_empty());
    assert!(!executor.is_idle());
    assert!(!executor.delete_namespace());
    assert!(executor.set_weight_version("v2").is_err());
    assert!(probe.memory.keys().is_empty());

    gate.open();
    let running = wait_for_storage(&executor, 1).remove(0);
    assert_eq!(running.op_id, 1);
    // Cancel cannot retract a native PUT's successful remote publication.
    // The scheduler must discard its own receipt when abandoning that PUT.
    assert_eq!(running.success, [true]);
    assert!(running.retired);
    assert_eq!(probe.memory.keys().len(), 1);
    assert_eq!(probe.puts.lock().unwrap().len(), 1);
    assert!(executor.is_idle());
    executor.set_weight_version("v2").unwrap();
    executor.close(Duration::from_secs(2)).unwrap();
}

#[test]
fn cancelling_a_running_put_does_not_turn_unknown_source_retirement_into_safety() {
    let gate = Gate::closed();
    let probe = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        failed_put_retirement: Mutex::new(Some(false)),
        ..StorageProbe::default()
    });
    let mut executor = l3_executor(
        ScriptedStore {
            landed: None,
            gate: Gate::opened(),
            queries: Arc::default(),
            gets: Arc::default(),
            probe: Some(probe.clone()),
        },
        0,
        1,
        1024,
        Duration::from_millis(500),
    );
    executor.submit(&[storage_put(1, "unknown", 1)]).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while probe.puts.lock().unwrap().is_empty() {
        if std::time::Instant::now() >= deadline {
            gate.open();
            panic!("the PUT never reached native I/O");
        }
        thread::sleep(Duration::from_millis(1));
    }
    executor.submit(&[Operation::Cancel { op_id: 1 }]).unwrap();
    assert!(executor.poll().completions.is_empty());
    gate.open();
    let completion = wait_for_storage(&executor, 1).remove(0);
    assert_eq!(completion.success, [false]);
    assert!(!completion.retired);
    assert!(executor.snapshot().unsafe_io);
    assert!(!executor.is_idle());
    assert!(!executor.delete_namespace());
    assert!(executor.set_weight_version("v2").is_err());
    assert!(executor.close(Duration::from_secs(2)).is_err());
}

/// What a test reads back from one rank.
struct Rank {
    thread: Option<thread::JoinHandle<()>>,
    scheduler: Arc<Mutex<Option<SharedScheduler>>>,
    health: Option<Arc<Health>>,
    release_gate: Option<Arc<Gate>>,
    launch_gate: Option<Arc<Gate>>,
    probe_admission_gate: Option<Arc<Gate>>,
    probe_admission_reached: Arc<AtomicBool>,
    replay_retirement_gate: Option<Arc<Gate>>,
    prefill_lengths: Arc<Mutex<Vec<(String, i32)>>>,
    released: Arc<Mutex<Vec<(String, i32)>>>,
    plans: Arc<Mutex<Vec<ExecutedPlan>>>,
    commits: Arc<Mutex<usize>>,
    forward_gate: Arc<Gate>,
    /// What the rank's cache acknowledgments wait on.
    ack_gate: Arc<Gate>,
    /// The rank's cache acknowledgments: poll, kind, op id.
    acknowledged: Arc<Mutex<Vec<(usize, CacheEventKind, u32)>>>,
    idle_forwards: Arc<Mutex<usize>>,
    idle_liveness_graphs: Arc<AtomicUsize>,
    idle_metadata_widths: Arc<Mutex<Option<[usize; 3]>>>,
    idle_synchronizations: Arc<AtomicUsize>,
    ngram: Arc<Mutex<Vec<NgramRow>>>,
    history: Arc<Mutex<Vec<HistorySeed>>>,
    /// L3: the queries and gets the rank's store ran.
    storage_queries: Arc<Mutex<usize>>,
    storage_gets: Arc<Mutex<usize>>,
    /// L3: what the rank's store queries wait on.
    storage_gate: Arc<Gate>,
    landed: Arc<Mutex<Vec<Landing>>>,
    device_ops: Arc<Mutex<Vec<String>>>,
    weight_load_versions: Arc<Mutex<Vec<Option<String>>>>,
    weight_commits: Arc<Mutex<Vec<bool>>>,
    weight_load_refused: Arc<AtomicBool>,
    weight_load_checks: Arc<AtomicUsize>,
    /// Every rank's own control results, including non-frontend mirrors.
    control_replies: Arc<Mutex<Vec<ControlOutput>>>,
    /// Recent receive wait arguments on this rank's frontend.
    frontend_waits: Arc<Mutex<VecDeque<Option<Duration>>>>,
    applied: Applied,
    epd_admitted: Arc<Mutex<Vec<String>>>,
    epd_log: Arc<Mutex<Vec<EpdCall>>>,
    epd_released: Arc<Mutex<Vec<usize>>>,
}

/// How the ranks split into schedulers.
#[derive(Debug, Clone, Copy)]
enum Layout {
    /// One rank.
    Single,
    /// One scheduler mirrored on this many attention-TP ranks.
    Tp(usize),
    /// One scheduler mirrored on this many attention-TP ranks (the first
    /// count), its KV cache split over this many shards (the second).
    TpKvp(usize, usize),
    /// This many attention-DP ranks, one scheduler and frontend each.
    Dp(usize),
    /// One scheduler and frontend per attention-DP replica, with its plan
    /// mirrored on each of the replica's attention-TP ranks.
    TpDp { tp: usize, dp: usize },
    /// One scheduler mirrored on this many pipeline stages; the last samples.
    Pp(usize),
}

struct Engine {
    client: EngineClient,
    stop: Arc<AtomicBool>,
    ranks: Vec<Rank>,
    replica_size: usize,
}

/// Observe each mirror's control result before its normal frontend decides
/// whether to send it to the client. The non-owner ranks have no transport.
struct ObservedFrontend<F> {
    inner: F,
    replies: Arc<Mutex<Vec<ControlOutput>>>,
    waits: Arc<Mutex<VecDeque<Option<Duration>>>>,
}

impl<F: Frontend> Frontend for ObservedFrontend<F> {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        {
            let mut waits = self.waits.lock().unwrap();
            if waits.len() == 16 {
                waits.pop_front();
            }
            waits.push_back(wait);
        }
        self.inner.receive(wait)
    }

    fn closed(&self) -> bool {
        self.inner.closed()
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, load: Load) {
        self.inner.send(outputs, load);
    }

    fn reply(&mut self, output: ControlOutput) {
        self.replies.lock().unwrap().push(output.clone());
        self.inner.reply(output);
    }
}

impl Engine {
    /// The queries rank 0's store ran.
    fn storage_queries(&self) -> usize {
        *self.ranks[0].storage_queries.lock().unwrap()
    }

    /// The gets rank 0's store ran.
    fn storage_gets(&self) -> usize {
        *self.ranks[0].storage_gets.lock().unwrap()
    }

    fn cache_ops(&self, kind: CacheOpKind) -> usize {
        self.ranks[0]
            .plans
            .lock()
            .unwrap()
            .iter()
            .flat_map(|(_, _, ops)| ops)
            .filter(|op| op.kind == kind)
            .count()
    }

    fn released(&self) -> Vec<(String, i32)> {
        self.released_on(0)
    }

    fn released_on(&self, rank: usize) -> Vec<(String, i32)> {
        let mut released = self.ranks[rank].released.lock().unwrap().clone();
        released.sort();
        released
    }

    fn idle_forwards(&self, rank: usize) -> usize {
        *self.ranks[rank].idle_forwards.lock().unwrap()
    }

    /// Wait until every rank of a mirrored replica (TP, PP) released the
    /// requests the frontend's rank did: they end each request in the same
    /// round, but their threads may get there after the client saw it end.
    async fn settle(&self) {
        let rids = |rank: usize| -> Vec<String> {
            self.released_on(rank)
                .into_iter()
                .map(|(rid, _)| rid)
                .collect()
        };
        for _ in 0..500 {
            if (0..self.ranks.len())
                .step_by(self.replica_size)
                .all(|first| {
                    let expected = rids(first);
                    (first + 1..first + self.replica_size).all(|rank| rids(rank) == expected)
                })
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("mirrored ranks did not release the same requests");
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // A store query still waiting would hold its executor's close.
        for rank in &self.ranks {
            rank.storage_gate.open();
            if let Some(gate) = &rank.release_gate {
                gate.open();
            }
            if let Some(gate) = &rank.launch_gate {
                gate.open();
            }
            if let Some(gate) = &rank.probe_admission_gate {
                gate.open();
            }
            if let Some(gate) = &rank.replay_retirement_gate {
                gate.open();
            }
            rank.forward_gate.open();
        }
        for rank in &mut self.ranks {
            if let Some(thread) = rank.thread.take() {
                thread.join().unwrap();
            }
        }
    }
}

async fn start_engine(in_flight_depth: usize) -> Engine {
    start_engine_with(in_flight_depth, Tiers::DeviceOnly).await
}

async fn start_engine_with(in_flight_depth: usize, tiers: Tiers) -> Engine {
    start_ranks(Layout::Single, in_flight_depth, tiers).await
}

async fn start_ranks(layout: Layout, in_flight_depth: usize, tiers: Tiers) -> Engine {
    start_ranks_with(layout, in_flight_depth, tiers, Setup::default()).await
}

/// The rebalance the EPLB tests run: two MoE layers of four experts on six
/// slots, a snapshot every few forwards, one layer moved per round.
fn eplb_config(ep_size: usize, ep_rank: usize) -> EplbConfig {
    EplbConfig {
        specs: EplbSpecs {
            num_layers: 2,
            num_logical_experts: 4,
            num_physical_experts: 6,
            ep_size,
            ep_rank,
            ep_rank_nodes: vec![0; ep_size],
            all_to_all_ep: true,
            num_groups: None,
            num_nodes: 1,
        },
        draft_specs: None,
        rebalance_num_iterations: 4,
        window_size: 4,
        layers_per_chunk: 1,
        algorithm: Algorithm::Deepseek,
        commit_delay_forwards: 3,
    }
}

/// A PD engine's half: its role and the wire to its peer engine.
#[derive(Clone)]
struct Pd {
    role: Role,
    wire: Arc<Mutex<Wire>>,
}

/// What an engine runs with beyond its layout, depth and cache tiers.
#[derive(Default, Clone)]
struct Setup {
    /// Independent replicas share a process mesh but have no DP round group.
    independent_dp: bool,
    probe_prefill_tokens: Option<usize>,
    max_scheduled_tokens: Option<usize>,
    health_timeout: Option<Duration>,
    small_cache_rank: Option<usize>,
    reject_probe_rank: Option<usize>,
    pending_abort: Option<(usize, String)>,
    owner_handshake_delay: Duration,
    held_forward_rank: Option<usize>,
    held_probe_admission_rank: Option<usize>,
    held_replay_retirement_rank: Option<usize>,
    eos_token_ids: Vec<i32>,
    health: Vec<Arc<Health>>,
    completion_gate: Option<Arc<Gate>>,
    completion_return_gate: Option<Arc<Gate>>,
    release_gate: Option<Arc<Gate>>,
    /// Complete the in-flight forward while Control is admitting this request.
    finish_forward_on_admit: Option<&'static str>,
    /// A separate metrics directory for each rank.
    metrics_dir: Option<PathBuf>,
    /// Keep test producers alive through post-run gauge assertions.
    metrics_exporters: Arc<Mutex<Vec<Arc<Exporter>>>>,
    /// Resident slots; decode can hold more requests than it forwards.
    resident_requests: Option<usize>,
    /// The fake device exposes the collective NCCL sleep region.
    nccl_suspendable: bool,
    /// Override the ingress context limit to exercise native capacity errors.
    context_limit: Option<i64>,
    /// Override the Device pool size for capacity-pressure scenarios.
    device_pages: Option<usize>,
    /// Batch prefill in windows, with pressure checks for fresh admissions.
    prefill_delay: Option<PrefillDelay>,
    /// PD, prefill: admit without waiting for the decode allocation.
    deferred_allocation: bool,
    /// Override periodic debug retraction when a test requires a snapshot.
    debug_force_retraction_interval: Option<i32>,
    /// Predecessors Engram reads per token.
    ngram_context_len: usize,
    /// PD: the engine's role and its peer's wire.
    pd: Option<Pd>,
    /// The expert rebalance's settings per (ranks, rank).
    eplb: Option<fn(usize, usize) -> EplbConfig>,
    /// Keep image admissions in flight until the test opens their SHM handles.
    image_queue: Option<Arc<Mutex<Vec<Admission>>>>,
    /// An EPD prefill node.
    epd_receive_enabled: bool,
    epd_admission: Option<(usize, Duration)>,
    epd_available_rows: Option<i64>,
    /// Real embedding receivers for native transfer lifecycle tests.
    epd_receivers: Option<Arc<Mutex<Vec<Option<ts_pd::epd::receiver::Receiver>>>>>,
    /// EPD (`epd_receive_enabled`): the fake receive pool's slots; eight
    /// when unset.
    epd_slots: Option<usize>,
    /// EPD (`epd_receive_enabled`): hold every request's polls until this
    /// many are staged, so a test's requests start together however the
    /// frontend batched them; one when unset.
    epd_hold_until_staged: Option<usize>,
    /// EPD (`epd_receive_enabled`): whether the fake prefill rank receives
    /// only its share of an item's rows, so a rebuild is needed; true when
    /// unset.
    epd_shards: Option<bool>,
    /// Grammar-constrained decoding over the toy vocabulary.
    grammar: bool,
    /// An alternative compiler for controlled asynchronous grammar completion.
    grammar_compiler: Option<Arc<dyn GrammarCompiler>>,
    /// A thinking budget enforced with the toy vocabulary's markers
    /// ([`THINK_OPEN`], [`THINK_CLOSE`]).
    thinking_budget: bool,
    /// Grammar (`Setup::grammar`): the compile timeouts each rank recorded
    /// for [`TIMED_OUT_GRAMMAR`] before serving.
    grammar_timeouts: Option<fn(usize) -> u32>,
    /// `--enable-output-logprobs`.
    logprobs: bool,
    /// The model reads request token history.
    request_token_history: bool,
    request_token_history_lookback: Option<usize>,
    /// L3 (`Tiers::L3`): the leading keys of a get that land on each rank;
    /// all of them when unset.
    l3_landed_keys: Option<fn(usize) -> usize>,
    /// L3: the stores' queries wait until the test opens their gates.
    l3_held_queries: bool,
    /// L3: real in-memory objects and controllable remote cache failures.
    l3_store: Option<Arc<StorageProbe>>,
    /// L3: distinct backend outcomes on individual owners of a replica.
    l3_stores: Vec<Arc<StorageProbe>>,
    /// L3: bound the Host cache for eviction-driven cold reads.
    l3_host_blocks: Option<usize>,
    /// L3: exercise production queue/age watermarks instead of broad test limits.
    l3_default_pressure: bool,
    /// L3: budget for healthy native work before clear isolates its buffers.
    l3_clear_cache_drain_timeout: Option<Duration>,
    /// L3: optional owner-specific budgets for agreement coverage.
    l3_clear_cache_drain_timeouts: Vec<Duration>,
    /// Non-L3 (Disk / peer Host) clear drain budget override for tests.
    local_clear_drain_timeout: Option<Duration>,
    /// The polls each rank's cache ops wait after the first before they are
    /// acknowledged; none when unset.
    cache_ack_polls: Option<fn(usize) -> usize>,
    /// The devices acknowledge no cache op until the test opens their gates.
    held_cache_acks: bool,
    /// Give only this rank a write-through Host cache to exercise a
    /// rank-local finish store with a real scheduler.
    host_l2_rank: Option<usize>,
    /// Polls each rank waits to complete recurrent State retirement.
    replay_ack_polls: Option<fn(usize) -> usize>,
    /// A rank whose device refuses a weight load.
    weight_update_failure_rank: Option<usize>,
    /// Fail the forward completion check on just this rank.
    completion_failure_rank: Option<usize>,
    /// A test-only callback for real host failures after the device load.
    weight_update_hook: Option<fn(&ControlRequest)>,
    /// The ranks whose load prerequisites refuse until the test clears them.
    weight_load_refused: Option<fn(usize) -> bool>,
    /// A rank with discard-policy preflight requirements.
    discard_memory_rank: Option<usize>,
    /// Agree memory transitions across ranks that share device work.
    replica_memory_transitions: bool,
    /// Advertise the Ascend graph region beside the shared KV arena.
    ascend_graph: bool,
    backup_device_kv: bool,
    release_host_cache_on_sleep: bool,
    release_snapshot_on_sleep: bool,
    /// A rank that fails after memory release begins.
    memory_release_failure_rank: Option<usize>,
    /// A rank that fails after memory resume begins.
    memory_resume_failure_rank: Option<usize>,
    /// The requests each engine serves itself before its frontend attaches,
    /// [`STARTUP_OUTPUT_TOKENS`] each.
    startup: Vec<startup::Phase>,
    /// A shared L2 pool (`Tiers::SharedL2`): what the rank's client talks
    /// to.
    pool: Option<Arc<Mutex<FakePool>>>,
    /// Receives the scheduler the loop runs over, as a peer servicer holds
    /// it.
    scheduler: Option<Arc<Mutex<Option<SharedScheduler>>>>,
    /// When set, enable KV event recording, draining, and ZMQ publishing on
    /// each replica leader only (leaving TP/PP followers disabled).
    kv_events_endpoint: Option<String>,
    /// Optional ROUTER replay endpoint paired with `kv_events_endpoint`.
    kv_events_replay_endpoint: Option<String>,
    /// Derived per-rank `SchedulerConfig.enable_kv_cache_events` toggle.
    enable_kv_cache_events: bool,
}

type SharedScheduler = Arc<parking_lot::Mutex<Scheduler>>;

const STARTUP_OUTPUT_TOKENS: usize = 3;

impl Layout {
    /// Ranks, attention-TP ranks per replica, and engines.
    fn sizes(self) -> (usize, usize, usize) {
        match self {
            Layout::Single => (1, 1, 1),
            Layout::Tp(size) | Layout::TpKvp(size, _) | Layout::Pp(size) => (size, size, 1),
            Layout::Dp(size) => (size, 1, size),
            Layout::TpDp { tp, dp } => (tp * dp, tp, dp),
        }
    }
}

/// The loop's settings for `setup`.
fn loop_config(in_flight_depth: usize, pipeline: bool, setup: &Setup) -> LoopConfig {
    let pd = setup.pd.as_ref();
    let kv_total_pages = setup.device_pages.map_or(512, |pages| pages as i64 - 1);
    let mut memory_regions = vec!["kv_cache".to_owned(), "weights".to_owned()];
    if setup.nccl_suspendable {
        memory_regions.push("nccl".to_owned());
    }
    if setup.ascend_graph {
        memory_regions.push("acl_graph".to_owned());
    }
    LoopConfig {
        in_flight_depth,
        limits: IngressLimits {
            probe_prefill_tokens: setup.probe_prefill_tokens.unwrap_or(1),
            vocab_size: 100_000,
            eos_token_ids: setup.eos_token_ids.clone(),
            top_k_exclusive_max: Some(ts_control::sampling::TOP_K_FUSED_MAX),
            max_model_len: setup.context_limit.unwrap_or(4096),
            max_req_input_len: 4000,
            enable_output_logprobs: setup.logprobs,
            requires_bootstrap: pd.is_some(),
            multimodal: setup.image_queue.is_some()
                || setup.epd_receive_enabled
                || setup.epd_admission.is_some(),
            grammar: setup.grammar,
            reasoning: None,
            reasoning_usage: setup.thinking_budget.then(thinking_markers),
            logprobs: LogprobServability {
                full_vocab_top_k: 0,
                supports_prompt_logprobs: true,
                logprob_order: "torch".to_owned(),
                blockwise_logprob_order: false,
                pipeline_parallel: pipeline,
                disaggregated: pd.is_some(),
                computes_prompt_logprobs: pd.is_none_or(|pd| pd.role != Role::Decode),
            },
        },
        kv_total_pages,
        kv_token_capacity: kv_total_pages * 16,
        ngram_context_len: setup.ngram_context_len,
        request_token_history: setup.request_token_history,
        request_token_history_lookback: setup.request_token_history_lookback,
        controls: ControlConfig {
            backup_device_kv: setup.backup_device_kv,
            release_host_cache_on_sleep: setup.release_host_cache_on_sleep,
            release_snapshot_on_sleep: setup.release_snapshot_on_sleep,
            memory_saver: true,
            replica_memory_transitions: setup.replica_memory_transitions,
            memory_regions,
            shared_weight_version: (setup.l3_store.is_some() || !setup.l3_stores.is_empty())
                .then(|| "v1".to_owned()),
            allow_reload_forward: true,
        },
        batch_log: BatchLogConfig {
            enabled: true,
            decode_log_interval: 40,
            num_total_pages: kv_total_pages,
            spec_num_steps: 0,
            dp_rank: 0,
            disaggregated: pd.is_some(),
            cache_state_group_ids: Vec::new(),
            log_spec_accept_lengths: false,
        },
        kv_events: false,
        epd_receive_enabled: setup.epd_receive_enabled,
        epd_admission: setup.epd_admission,
        // The fake device fills bitmasks from the committed matcher state,
        // as the eager path does.
        eager_grammar: setup.grammar,
        prefill_delay: setup.prefill_delay,
    }
}

/// What one rank's loop is built from besides its device, store and
/// frontend.
struct RankSpec {
    rank: usize,
    layout: Layout,
    tiers: Tiers,
    config: LoopConfig,
    setup: Setup,
    mesh_listener: Listener,
    addresses: Vec<String>,
    scheduler_observer: Option<Arc<Mutex<Option<SharedScheduler>>>>,
    kv_events_progress: Option<Arc<Mutex<Option<KvEventProgress>>>>,
}

/// Connect `spec`'s rank to the others, build its loop over `device`,
/// `store` and the frontend `frontend` makes, and run it until the ranks
/// stop.
// A real cleaning ticket whose backend broke (quarantined) or stalled (disabled).
fn seed_disk_write(scheduler: &mut Scheduler, quarantine: bool) {
    let tick = StorageRound {
        tick: Some(StorageTickView {
            now_us: 0,
            allow_forward: true,
            allow_storage: true,
            queued_operations: 0,
            queued_bytes: 0,
            oldest_operation_us: 0,
        }),
        ..StorageRound::default()
    };
    scheduler.advance_head(&tick, &[]).unwrap();
    for (id, tokens) in [
        ("seed", (1..=48).collect()),
        ("pressure", (101..101 + 95).collect()),
    ] {
        scheduler
            .submit_requests(&[RequestSpec {
                request_id: id.into(),
                admission_id: 0,
                tokens,
                max_new_tokens: 1,
                max_cached_prefix_tokens: i32::MAX,
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: Vec::new(),
                peer_holder: String::new(),
            }])
            .unwrap();
        let plan = scheduler.next_execution_plan(true, false);
        assert!(plan
            .forward_batches()
            .iter()
            .any(|batch| batch.request_ids == [id]));
        for (kind, tokens) in [
            (ForwardEventKind::ExtendResult, vec![999]),
            (ForwardEventKind::Finish, Vec::new()),
        ] {
            scheduler
                .advance(&[ForwardEvent {
                    kind,
                    tokens,
                    request_id: id.into(),
                    spec_candidate_ids: Vec::new(),
                    reserve_num_tokens: 0,
                    bootstrap_token: -1,
                }])
                .unwrap();
        }
        let acks: Vec<_> = plan
            .cache_ops()
            .iter()
            .map(|op| {
                assert_eq!(op.kind, CacheOpKind::WriteBack);
                CacheEvent {
                    kind: CacheEventKind::WriteBackDone,
                    op_id: op.op_id,
                }
            })
            .collect();
        scheduler.advance_head(&tick, &acks).unwrap();
    }
    let plan = scheduler.next_execution_plan(true, false);
    let ops = plan.disk_ops();
    assert_eq!(ops.len(), 1);
    scheduler
        .advance_head(
            &StorageRound {
                disk_degraded: true,
                disk_quarantined: if quarantine {
                    vec![ops[0].op_id]
                } else {
                    Vec::new()
                },
                ..StorageRound::default()
            },
            &[],
        )
        .unwrap();
    assert!(scheduler.storage_pending());
    assert_eq!(scheduler.storage_progress_pending(), !quarantine);
}

fn run_rank<F: Frontend>(
    spec: RankSpec,
    device: FakeDevice,
    store: Option<ScriptedStore>,
    frontend: impl FnOnce() -> F,
    stop: &AtomicBool,
) -> Result<(), LoopError> {
    let RankSpec {
        rank,
        layout,
        tiers,
        mut config,
        mut setup,
        mesh_listener,
        addresses,
        scheduler_observer,
        kv_events_progress,
    } = spec;
    let (world, tp_size, num_engines) = layout.sizes();
    let mut mesh = Mesh::connect(rank, mesh_listener, &addresses, Duration::from_secs(20)).unwrap();
    if !setup.owner_handshake_delay.is_zero()
        || setup.reject_probe_rank.is_some()
        || setup.small_cache_rank.is_some()
    {
        mesh.set_operation_timeout(Some(Duration::from_millis(500)))
            .unwrap();
    }
    if setup.reject_probe_rank == Some(rank) {
        config.limits.vocab_size = 0;
    }
    let tp_first = rank / tp_size * tp_size;
    let kv_events_active = setup.kv_events_endpoint.is_some() && rank == tp_first;
    config.kv_events = kv_events_active;
    setup.enable_kv_cache_events = kv_events_active;
    let replica = Group::new(1, (tp_first..tp_first + tp_size).collect(), rank).unwrap();
    let dp = (num_engines > 1 && !setup.independent_dp)
        .then(|| Group::new(0, (0..world).collect(), rank).unwrap());
    let role = setup.pd.as_ref().map_or(Role::Plain, |pd| pd.role);
    let kv_shard_count = match layout {
        Layout::TpKvp(_, shards) => shards,
        _ => 1,
    };
    let tiers = if setup.host_l2_rank == Some(rank) {
        Tiers::HostL2
    } else {
        tiers
    };
    if setup.small_cache_rank == Some(rank) {
        setup.device_pages = Some(5);
    }
    let mut scheduler = new_scheduler(tiers, role, kv_shard_count, &setup);
    match tiers {
        Tiers::DiskQuarantined => seed_disk_write(&mut scheduler, true),
        Tiers::DiskStalledDisabled => seed_disk_write(&mut scheduler, false),
        _ => {}
    }
    let scheduler = Arc::new(parking_lot::Mutex::new(scheduler));
    let Setup {
        metrics_dir,
        pd,
        eplb,
        grammar,
        grammar_compiler,
        grammar_timeouts,
        epd_receive_enabled,
        epd_receivers,
        epd_slots,
        epd_hold_until_staged,
        epd_shards,
        startup,
        pool,
        scheduler: scheduler_handle,
        deferred_allocation,
        kv_events_endpoint,
        kv_events_replay_endpoint,
        ..
    } = setup;
    let kv_events = kv_events_active.then(|| {
        let endpoint = kv_events_endpoint.as_ref().unwrap();
        KvEventPublisher::start(
            &KvEventsConfig {
                endpoint: endpoint.clone(),
                replay_endpoint: kv_events_replay_endpoint.clone(),
                buffer_steps: 100,
                max_queue_size: 64,
                topic: "kv-events".to_owned(),
            },
            (rank / tp_size) as i64,
        )
        .unwrap()
    });
    if let (Some(observer), Some(publisher)) = (&kv_events_progress, &kv_events) {
        *observer.lock().unwrap() = Some(publisher.progress());
    }
    let pool = pool.map(|pool| {
        Box::new(FakePoolClient {
            pool,
            plans: device.plans.clone(),
            commits: device.commits.clone(),
        }) as Box<dyn PoolClient + Send>
    });
    let mut outputs = OutputProcessor::new(
        None,
        1,
        None,
        role,
        false,
        RequestLogConfig {
            is_reporting_rank: true,
            include_finish_stats: true,
        },
        metrics_dir.is_some(),
        None,
    );
    if let Some((target, rid)) = &setup.pending_abort {
        if *target == rank {
            outputs.mark_abort(rid, false);
        }
    }
    let transfer = pd.map(|pd| {
        Box::new(FakePeer {
            role: pd.role,
            rank,
            wire: pd.wire,
            deferred: deferred_allocation,
            tracked: Vec::new(),
        }) as Box<dyn TransferPeer + Send>
    });
    let pp =
        matches!(layout, Layout::Pp(_)).then(|| Group::new(2, (0..world).collect(), rank).unwrap());
    // Expert parallelism over every rank.
    let ep = eplb
        .filter(|_| world > 1)
        .map(|_| Group::new(3, (0..world).collect(), rank).unwrap());
    let ranks = Ranks {
        mesh,
        replica,
        pp,
        dp,
        ep,
    };
    // Attached once the startup requests ran, as the host does.
    if let Some(handle) = scheduler_handle {
        *handle.lock().unwrap() = Some(scheduler.clone());
    }
    if let Some(handle) = scheduler_observer {
        *handle.lock().unwrap() = Some(scheduler.clone());
    }
    let mut event_loop = EventLoop::new(
        scheduler,
        device,
        None,
        outputs,
        config,
        ranks,
        Subsystems {
            transfer,
            // Only an EPD prefill node's first pipeline stage receives; a
            // later stage holds the same requests but agrees with the first's
            // decision and owns no publisher. A lifecycle test may hand in
            // real receivers instead of the fake.
            embeddings: (epd_receive_enabled && (!matches!(layout, Layout::Pp(_)) || rank == 0))
                .then(|| {
                    if let Some(receivers) = &epd_receivers {
                        return Box::new(receivers.lock().unwrap()[rank].take().unwrap())
                            as Box<dyn EmbeddingReceiver + Send>;
                    }
                    Box::new(FakeReceiver {
                        rank,
                        staged: Vec::new(),
                        free: (0..epd_slots.unwrap_or(8)).collect(),
                        awaiting: Vec::new(),
                        hold_until_staged: epd_hold_until_staged.unwrap_or(1),
                        started: false,
                        shards: epd_shards.unwrap_or(true),
                    }) as Box<dyn EmbeddingReceiver + Send>
                }),
            metrics: metrics_dir.map(|directory| {
                let directory = directory.join(rank.to_string());
                std::fs::create_dir_all(&directory).unwrap();
                let exporter = Exporter::new(&MetricsConfig {
                    prometheus_dir: Some(directory),
                    relay_endpoint: None,
                })
                .unwrap();
                setup
                    .metrics_exporters
                    .lock()
                    .unwrap()
                    .push(exporter.clone());
                EngineMetrics::new(
                    &exporter,
                    &EngineLabels {
                        model_name: "metrics-test".into(),
                        app_key: String::new(),
                        dp_rank: rank as i64,
                    },
                )
            }),
            kv_events,
            eplb: eplb.map(|config| Controller::new(config(world, rank)).unwrap()),
            grammars: grammar.then(|| {
                let mut grammars = match grammar_compiler {
                    Some(compiler) => {
                        Grammars::with_compiler(toy_grammar_config(), compiler).unwrap()
                    }
                    None => toy_grammars(),
                };
                let key = GrammarKey {
                    kind: "regex",
                    source: TIMED_OUT_GRAMMAR.to_owned(),
                };
                for _ in 0..grammar_timeouts.map_or(0, |timeouts| timeouts(rank)) {
                    grammars.record_timeout(&key, "timed out");
                }
                grammars
            }),
            l3_metrics: None,
            l3: store.map(|store| {
                l3_executor(
                    store,
                    rank % tp_size,
                    kv_shard_count,
                    setup.l3_host_blocks.unwrap_or(1024),
                    setup
                        .l3_clear_cache_drain_timeouts
                        .get(rank)
                        .copied()
                        .or(setup.l3_clear_cache_drain_timeout)
                        .unwrap_or(Duration::from_millis(500)),
                )
            }),
            disk: None,
            disk_metrics: None,
            shared_l2: pool,
            peer: None,
        },
    );
    let health = setup.health.get(rank);
    if let Some(health) = health {
        event_loop.attach_health(health.clone());
    }

    if let Some(timeout) = setup.local_clear_drain_timeout {
        event_loop.set_local_clear_drain_timeout(timeout);
    }
    if event_loop.warm_up(startup::requests(&startup, STARTUP_OUTPUT_TOKENS), stop)? {
        return Ok(());
    }
    if rank == 0 && !setup.owner_handshake_delay.is_zero() {
        thread::sleep(setup.owner_handshake_delay);
    }
    *event_loop.frontend_mut() = Some(frontend());
    if health.is_some() && !event_loop.start_serving_health(stop)? {
        return Ok(());
    }
    event_loop.run(stop)
}

/// A rank's device as the tests start it.
fn fake_device(layout: Layout, rank: usize, setup: &Setup) -> FakeDevice {
    let (world, _, _) = layout.sizes();
    FakeDevice {
        completion_gate: setup.completion_gate.clone(),
        completion_return_gate: setup.completion_return_gate.clone(),
        release_gate: setup.release_gate.clone(),
        replay_retirement_gate: (setup.held_replay_retirement_rank == Some(rank))
            .then(Gate::closed),
        launch_gate: (setup.held_forward_rank == Some(rank)).then(Gate::closed),
        probe_admission_gate: (setup.held_probe_admission_rank == Some(rank)).then(Gate::closed),
        epd_available_rows: setup.epd_available_rows,
        metrics_dir: setup
            .metrics_dir
            .as_ref()
            .map(|dir| dir.join(rank.to_string())),
        image_queue: setup.image_queue.clone(),
        last_admission: 0,
        forward_gate: Gate::opened(),
        finish_forward_on_admit: setup.finish_forward_on_admit,
        ack_polls: setup.cache_ack_polls.map_or(0, |polls| polls(rank)),
        replay_ack_polls: setup.replay_ack_polls.map(|polls| polls(rank)),
        ack_gate: if setup.held_cache_acks {
            Gate::closed()
        } else {
            Gate::opened()
        },
        placeholder_stage: matches!(layout, Layout::Pp(_)) && rank + 1 < world,
        wire: setup.pd.as_ref().map(|pd| pd.wire.clone()),
        ep_rank: rank,
        fail_weight_update: setup.weight_update_failure_rank == Some(rank),
        fail_completion: setup.completion_failure_rank == Some(rank),
        weight_update_hook: setup.weight_update_hook,
        weight_load_refused: Arc::new(AtomicBool::new(
            setup
                .weight_load_refused
                .is_some_and(|refused| refused(rank)),
        )),
        discard_memory: setup.discard_memory_rank == Some(rank),
        fail_memory_release: setup.memory_release_failure_rank == Some(rank),
        fail_memory_resume: setup.memory_resume_failure_rank == Some(rank),
        // The trivial initial placement: slot p holds expert p % 4.
        placement: Arc::new(Mutex::new(vec![vec![0, 1, 2, 3, 0, 1]; 2])),
        ..Default::default()
    }
}

/// Listeners for `world` ranks' mesh and the addresses they dial.
fn mesh_listeners(world: usize) -> (Vec<Listener>, Vec<String>) {
    let listeners: Vec<Listener> = (0..world)
        .map(|_| Listener::bind("127.0.0.1").unwrap())
        .collect();
    let addresses = listeners
        .iter()
        .map(|listener| format!("127.0.0.1:{}", listener.port().unwrap()))
        .collect();
    (listeners, addresses)
}

async fn start_ranks_with(
    layout: Layout,
    in_flight_depth: usize,
    tiers: Tiers,
    mut setup: Setup,
) -> Engine {
    let (world, tp_size, num_engines) = layout.sizes();
    if setup.health.is_empty() {
        if let Some(timeout) = setup.health_timeout {
            setup.health = (0..world)
                .map(|_| Arc::new(Health::new(timeout, Instant::now())))
                .collect();
        }
    }
    let pipeline = matches!(layout, Layout::Pp(_));
    let config = loop_config(in_flight_depth, pipeline, &setup);
    let listener = ClientListener::bind(ClientConfig {
        handshake_address: ipc("handshake"),
        input_address: ipc("input"),
        output_address: ipc("output"),
        first_engine_index: 0,
        num_engines: num_engines as u16,
        routing: Routing::Aggregated(LoadBalance::RoundRobin),
        handshake_timeout: Duration::from_secs(20),
        send_timeout: Duration::from_secs(5),
    })
    .await
    .unwrap();
    let handshake = listener.handshake_address().to_owned();
    let stop = Arc::new(AtomicBool::new(false));
    let (mesh_listeners, addresses) = mesh_listeners(world);
    let ranks = mesh_listeners
        .into_iter()
        .enumerate()
        .map(|(rank, mesh_listener)| {
            let device = fake_device(layout, rank, &setup);
            let storage_gate = if setup.l3_held_queries {
                Gate::closed()
            } else {
                Gate::opened()
            };
            let store = matches!(tiers, Tiers::L3).then(|| ScriptedStore {
                landed: setup.l3_landed_keys.map(|landed| landed(rank)),
                gate: storage_gate.clone(),
                queries: Arc::new(Mutex::new(0)),
                gets: Arc::new(Mutex::new(0)),
                probe: setup
                    .l3_stores
                    .get(rank)
                    .cloned()
                    .or_else(|| setup.l3_store.clone()),
            });
            let handle = Rank {
                thread: None,
                scheduler: Arc::default(),
                health: setup.health.get(rank).cloned(),
                release_gate: device.release_gate.clone(),
                launch_gate: device.launch_gate.clone(),
                probe_admission_gate: device.probe_admission_gate.clone(),
                probe_admission_reached: device.probe_admission_reached.clone(),
                replay_retirement_gate: device.replay_retirement_gate.clone(),
                prefill_lengths: device.prefill_lengths.clone(),
                released: device.released.clone(),
                plans: device.plans.clone(),
                commits: device.commits.clone(),
                forward_gate: device.forward_gate.clone(),
                ack_gate: device.ack_gate.clone(),
                acknowledged: device.acknowledged.clone(),
                idle_forwards: device.idle_forwards.clone(),
                idle_liveness_graphs: device.idle_liveness_graphs.clone(),
                idle_metadata_widths: device.idle_metadata_widths.clone(),
                idle_synchronizations: device.idle_synchronizations.clone(),
                ngram: device.ngram.clone(),
                history: device.history.clone(),
                storage_queries: store
                    .as_ref()
                    .map_or_else(Default::default, |store| store.queries.clone()),
                storage_gets: store
                    .as_ref()
                    .map_or_else(Default::default, |store| store.gets.clone()),
                storage_gate,
                landed: device.landed.clone(),
                device_ops: device.device_ops.clone(),
                weight_load_versions: device.weight_load_versions.clone(),
                weight_commits: device.weight_commits.clone(),
                weight_load_refused: device.weight_load_refused.clone(),
                weight_load_checks: device.weight_load_checks.clone(),
                control_replies: Arc::default(),
                frontend_waits: Arc::default(),
                applied: device.applied.clone(),
                epd_admitted: device.epd_admitted.clone(),
                epd_log: device.epd_log.clone(),
                epd_released: device.epd_released.clone(),
            };
            let control_replies = handle.control_replies.clone();
            let frontend_waits = handle.frontend_waits.clone();
            let spec = RankSpec {
                rank,
                layout,
                tiers,
                config: config.clone(),
                setup: setup.clone(),
                mesh_listener,
                addresses: addresses.clone(),
                scheduler_observer: Some(handle.scheduler.clone()),
                kv_events_progress: None,
            };
            let health = setup.health.get(rank).cloned();
            let (handshake, stop) = (handshake.clone(), stop.clone());
            let thread = thread::spawn(move || {
                // The TP group's first member owns the frontend; each
                // attention-DP rank is its own engine.
                let frontend = || ObservedFrontend {
                    replies: control_replies,
                    waits: frontend_waits,
                    inner: (rank % tp_size == 0).then(|| {
                        let engine_index = (rank / tp_size) as u16;
                        let mut ready = EngineCoreReadyResponse {
                            max_model_len: 4096,
                            data_parallel_size: num_engines as i64,
                            data_parallel_rank: i64::from(engine_index),
                            ..Default::default()
                        };
                        // As `ts-host` registers a scheduler.
                        ready.declare_scheduler();
                        if let Some(health) = health {
                            return EngineTransport::connect_with_health(
                                &handshake,
                                engine_index,
                                ready,
                                Duration::from_secs(20),
                                health,
                            )
                            .unwrap();
                        }
                        EngineTransport::connect(
                            &handshake,
                            engine_index,
                            ready,
                            Duration::from_secs(20),
                        )
                        .unwrap()
                    }),
                };
                run_rank(spec, device, store, frontend, &stop).unwrap();
            });
            Rank {
                thread: Some(thread),
                ..handle
            }
        })
        .collect();
    let engine = Engine {
        client: listener.accept().await.unwrap(),
        stop,
        ranks,
        replica_size: tp_size,
    };
    if engine.ranks.iter().any(|rank| rank.health.is_some()) {
        // Health bypasses the loop, so registration alone is not Serving.
        admission_on_every_rank(&engine).await;
    }
    engine
}

/// What a scripted frontend hands its engine: one batch of messages per
/// round.
type Script = Vec<Vec<EngineRequest>>;

type LiveInput = std::sync::mpsc::Receiver<(Vec<EngineRequest>, std::sync::mpsc::Sender<()>)>;

/// One engine's frontend in a scripted run: each round it hands the engine
/// the next batch of its script, after the messages `react` made of the
/// previous round's outputs. Once its script ran out it is gone, so the
/// engine stops.
struct ScriptedFrontend {
    /// Live ingress keeps the same rank harness open while a test drives it.
    input: Option<LiveInput>,
    script: VecDeque<Vec<EngineRequest>>,
    react: fn(&[StreamedOutput]) -> Vec<EngineRequest>,
    reacted: Vec<EngineRequest>,
    replies: Arc<Mutex<Vec<ControlOutput>>>,
    /// The requests that finished, with their reasons.
    finished: Arc<Mutex<Vec<(String, String)>>>,
    outputs: Arc<Mutex<Vec<StreamedOutput>>>,
}

impl Frontend for ScriptedFrontend {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        if let Some(input) = &self.input {
            return match input.recv_timeout(wait.unwrap_or(Duration::ZERO)) {
                Ok((messages, delivered)) => {
                    delivered.send(()).unwrap();
                    messages
                }
                Err(_) => Vec::new(),
            };
        }
        let mut messages = std::mem::take(&mut self.reacted);
        messages.extend(self.script.pop_front().unwrap_or_default());
        messages
    }

    fn closed(&self) -> bool {
        self.input.is_none() && self.script.is_empty() && self.reacted.is_empty()
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, _load: Load) {
        self.reacted.extend((self.react)(&outputs));
        self.outputs.lock().unwrap().extend(outputs.iter().cloned());
        self.finished
            .lock()
            .unwrap()
            .extend(outputs.iter().filter_map(|output| {
                output
                    .finish_reason
                    .map(|reason| (output.rid.clone(), reason.to_owned()))
            }));
    }

    fn reply(&mut self, output: ControlOutput) {
        self.replies.lock().unwrap().push(output);
    }
}

/// What a scripted run reads back from one rank.
struct ScriptedRank {
    outcome: Result<(), String>,
    _metrics_exporters: Arc<Mutex<Vec<Arc<Exporter>>>>,
    /// Its engine's control replies, on the engine's first rank.
    replies: Vec<ControlOutput>,
    finished: Vec<(String, String)>,
    outputs: Vec<StreamedOutput>,
    released: Vec<(String, i32)>,
    cache_ops: Vec<CacheOpKind>,
    prefill_prefixes: Vec<(String, i32)>,
    idle_forwards: usize,
    forwards: usize,
    /// Each prefill row the rank ran.
    prefixes: Vec<PrefillRow>,
    /// The device operations the rank ran (weight updates, reloads, ...).
    device_ops: Vec<String>,
    weight_load_versions: Vec<Option<String>>,
    weight_commits: Vec<bool>,
    kv_events_progress: Option<KvEventProgress>,
    remaining_kv_events: usize,
    profile_marker: String,
}

/// Run `layout`'s ranks, one script per engine (its first rank's frontend
/// plays it, reacting to outputs with `react`), until a script runs out and
/// the ranks stop by themselves.
fn run_scripted(
    layout: Layout,
    in_flight_depth: usize,
    tiers: Tiers,
    setup: Setup,
    scripts: Vec<Script>,
    react: fn(&[StreamedOutput]) -> Vec<EngineRequest>,
) -> Vec<ScriptedRank> {
    run_scripted_live(
        layout,
        in_flight_depth,
        tiers,
        setup,
        scripts,
        react,
        LiveRun {
            inputs: Vec::new(),
            drive: |_: &[LiveObservation], _: &AtomicBool| {},
        },
    )
}

struct LiveObservation {
    replies: Arc<Mutex<Vec<ControlOutput>>>,
    outputs: Arc<Mutex<Vec<StreamedOutput>>>,
    device_ops: Arc<Mutex<Vec<String>>>,
    released: Arc<Mutex<Vec<(String, i32)>>>,
    kv_events_progress: Arc<Mutex<Option<KvEventProgress>>>,
}

struct LiveRun<F> {
    inputs: Vec<LiveInput>,
    drive: F,
}

fn run_scripted_live(
    layout: Layout,
    in_flight_depth: usize,
    tiers: Tiers,
    setup: Setup,
    scripts: Vec<Script>,
    react: fn(&[StreamedOutput]) -> Vec<EngineRequest>,
    live: LiveRun<impl FnOnce(&[LiveObservation], &AtomicBool)>,
) -> Vec<ScriptedRank> {
    let LiveRun { inputs, drive } = live;
    struct StopOnDrop(Arc<AtomicBool>);
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let (world, tp_size, num_engines) = layout.sizes();
    assert_eq!(scripts.len(), num_engines);
    let config = loop_config(in_flight_depth, matches!(layout, Layout::Pp(_)), &setup);
    let stop = Arc::new(AtomicBool::new(false));
    let _stop_on_drop = StopOnDrop(stop.clone());
    let mut inputs = inputs.into_iter();
    let mut observed = Vec::new();
    let (mesh_listeners, addresses) = mesh_listeners(world);
    let mut scripts = scripts.into_iter();
    let (done, outcomes) = std::sync::mpsc::channel();
    static PROFILE_RUN: AtomicU64 = AtomicU64::new(0);
    let profile_run = PROFILE_RUN.fetch_add(1, Ordering::Relaxed);
    let ranks: Vec<_> = mesh_listeners
        .into_iter()
        .enumerate()
        .map(|(rank, mesh_listener)| {
            let device = fake_device(layout, rank, &setup);
            let (plans, idle_forwards) = (device.plans.clone(), device.idle_forwards.clone());
            let prefill_prefixes = device.prefill_prefixes.clone();
            let (device_ops, prefixes) = (device.device_ops.clone(), device.prefixes.clone());
            let weight_load_versions = device.weight_load_versions.clone();
            let weight_commits = device.weight_commits.clone();
            let replies = Arc::new(Mutex::new(Vec::new()));
            let finished = Arc::new(Mutex::new(Vec::new()));
            let outputs = Arc::new(Mutex::new(Vec::new()));
            let released = device.released.clone();
            let kv_events_progress = Arc::new(Mutex::new(None));
            observed.push(LiveObservation {
                replies: replies.clone(),
                outputs: outputs.clone(),
                device_ops: device_ops.clone(),
                released: released.clone(),
                kv_events_progress: kv_events_progress.clone(),
            });
            let store = matches!(tiers, Tiers::L3).then(|| ScriptedStore {
                landed: setup.l3_landed_keys.map(|landed| landed(rank)),
                gate: Gate::opened(),
                queries: Arc::default(),
                gets: Arc::default(),
                probe: setup
                    .l3_stores
                    .get(rank)
                    .cloned()
                    .or_else(|| setup.l3_store.clone()),
            });
            let frontend = (rank % tp_size == 0).then(|| ScriptedFrontend {
                input: inputs.next(),
                script: scripts.next().unwrap().into(),
                react,
                reacted: Vec::new(),
                replies: replies.clone(),
                finished: finished.clone(),
                outputs: outputs.clone(),
            });
            let scheduler_observer = Arc::new(Mutex::new(None));
            let profile_marker = format!("scripted-rank:{profile_run}:{rank}");
            let spec = RankSpec {
                rank,
                layout,
                tiers,
                config: config.clone(),
                setup: setup.clone(),
                mesh_listener,
                addresses: addresses.clone(),
                scheduler_observer: Some(scheduler_observer.clone()),
                kv_events_progress: Some(kv_events_progress.clone()),
            };
            let (stop, done) = (stop.clone(), done.clone());
            let marker = profile_marker.clone();
            let thread = thread::spawn(move || {
                let now = profile::now_ns();
                profile::record(profile::HOST, Cow::Owned(marker), now, now);
                let outcome = run_rank(spec, device, store, || frontend, &stop)
                    .map_err(|error| error.to_string());
                done.send(rank).unwrap();
                outcome
            });
            (
                thread,
                replies,
                finished,
                outputs,
                released,
                plans,
                prefill_prefixes,
                idle_forwards,
                device_ops,
                prefixes,
                weight_load_versions,
                weight_commits,
                scheduler_observer,
                kv_events_progress,
                profile_marker,
            )
        })
        .collect();
    drive(&observed, &stop);
    for _ in 0..world {
        if outcomes.recv_timeout(Duration::from_secs(60)).is_err() {
            stop.store(true, Ordering::Relaxed);
            panic!("the scripted ranks did not stop by themselves");
        }
    }
    ranks
        .into_iter()
        .map(
            |(
                thread,
                replies,
                finished,
                outputs,
                released,
                plans,
                prefill_prefixes,
                idle_forwards,
                device_ops,
                prefixes,
                weight_load_versions,
                weight_commits,
                scheduler_observer,
                kv_events_progress,
                profile_marker,
            )| {
                let outcome = thread.join().unwrap();
                let remaining_kv_events = scheduler_observer
                    .lock()
                    .unwrap()
                    .take()
                    .map_or(0, |scheduler| scheduler.lock().drain_kv_events().len());
                let kv_events_progress = kv_events_progress.lock().unwrap().take();
                let plans = plans.lock().unwrap();
                ScriptedRank {
                    outcome,
                    _metrics_exporters: setup.metrics_exporters.clone(),
                    replies: replies.lock().unwrap().clone(),
                    finished: finished.lock().unwrap().clone(),
                    outputs: outputs.lock().unwrap().clone(),
                    released: released.lock().unwrap().clone(),
                    cache_ops: plans
                        .iter()
                        .flat_map(|(_, _, ops)| ops.iter().map(|op| op.kind))
                        .collect(),
                    prefill_prefixes: prefill_prefixes.lock().unwrap().clone(),
                    idle_forwards: *idle_forwards.lock().unwrap(),
                    forwards: plans.iter().filter(|(_, rids, _)| !rids.is_empty()).count(),
                    prefixes: prefixes.lock().unwrap().clone(),
                    device_ops: device_ops.lock().unwrap().clone(),
                    weight_load_versions: weight_load_versions.lock().unwrap().clone(),
                    weight_commits: weight_commits.lock().unwrap().clone(),
                    kv_events_progress,
                    remaining_kv_events,
                    profile_marker,
                }
            },
        )
        .collect()
}

/// A scripted frontend that does not react to outputs.
fn no_reaction(_: &[StreamedOutput]) -> Vec<EngineRequest> {
    Vec::new()
}

fn request(rid: &str, prompt_len: usize, params: SamplingParams) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        input_ids: Some((1..=prompt_len as i32).collect()),
        stream: true,
        ..TokenizedGenerateReqInput::new(rid, params)
    }
}

fn budget(max_new_tokens: i64) -> SamplingParams {
    SamplingParams {
        max_new_tokens: Some(max_new_tokens),
        ..Default::default()
    }
}

fn assert_scripted_tokens(rank: &ScriptedRank, rid: &str, count: i32) {
    assert_eq!(rank.outcome, Ok(()));
    let outputs: Vec<_> = rank
        .outputs
        .iter()
        .filter(|output| output.rid == rid)
        .collect();
    let tokens: Vec<_> = outputs
        .iter()
        .flat_map(|output| output.output_ids.iter().copied())
        .collect();
    assert_eq!(tokens, (1000..1000 + count).collect::<Vec<_>>());
    assert_eq!(
        outputs
            .iter()
            .filter(|output| output.finish_reason.is_some())
            .count(),
        1
    );
    assert_eq!(outputs.last().unwrap().finish_reason, Some("length"));
    assert_eq!(outputs.last().unwrap().completion_tokens, i64::from(count));
}

#[test]
fn quarantined_disk_tickets_refuse_flush_and_settle_startup_without_draining() {
    let setup = Setup {
        device_pages: Some(9),
        l3_host_blocks: Some(64),
        ..Setup::default()
    };
    let request =
        EngineRequest::Control(Box::new(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })));
    let started = Instant::now();
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::DiskQuarantined,
        setup.clone(),
        vec![vec![vec![request], Vec::new()]],
        no_reaction,
    );
    assert_eq!(ranks[0].outcome, Ok(()));
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [("FlushCacheReqOutput", false)]
    );
    assert!(started.elapsed() < Duration::from_secs(5));

    let started = Instant::now();
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::DiskQuarantined,
        Setup {
            startup: vec![startup::Phase {
                batch: 1,
                prompt_len: 16,
            }],
            ..setup
        },
        vec![Vec::new()],
        no_reaction,
    );
    assert!(ranks[0]
        .outcome
        .as_ref()
        .unwrap_err()
        .contains("unretired Disk I/O"));
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn stalled_disabled_disk_write_fails_warm_up_after_drain_timeout() {
    let started = Instant::now();
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::DiskStalledDisabled,
        Setup {
            device_pages: Some(9),
            l3_host_blocks: Some(64),
            local_clear_drain_timeout: Some(Duration::from_millis(50)),
            startup: vec![startup::Phase {
                batch: 1,
                prompt_len: 16,
            }],
            ..Setup::default()
        },
        vec![Vec::new()],
        no_reaction,
    );
    let err = ranks[0]
        .outcome
        .as_ref()
        .expect_err("stalled disabled Disk write must fail warm-up instead of looping forever");
    assert!(err.contains("timed out"), "unexpected error: {err}");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn quarantined_disk_tickets_refuse_reload_and_weight_update_and_keep_serving() {
    // The rank starts with the retirement state reported after an executor
    // breakdown. Both control requests must finish within this script.
    let mut script: Script = vec![Vec::new(); 12];
    script[0] = vec![EngineRequest::Control(Box::new(waiting_reload(
        "quarantined-disk",
        None,
    )))];
    script[4] = vec![EngineRequest::Control(Box::new(disk_load()))];
    script[8] = vec![add("after-refusals", 1, 32, 2)];
    let started = Instant::now();
    let rank = run_scripted(
        Layout::Single,
        0,
        Tiers::DiskQuarantined,
        Setup {
            device_pages: Some(9),
            l3_host_blocks: Some(64),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    )
    .remove(0);
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(rank.outcome, Ok(()));
    assert_eq!(
        outcome(rank.replies.clone()),
        [
            ("ReloadForwardReqOutput", false),
            ("UpdateWeightFromDiskReqOutput", false),
        ]
    );
    for reply in &rank.replies {
        let message = match reply {
            ControlOutput::ReloadForward(reply) => &reply.message,
            ControlOutput::UpdateWeightFromDisk(reply) => &reply.message,
            other => panic!("unexpected {}", other.tag()),
        };
        assert!(message.contains("quarantined Disk or Host"), "{message}");
    }
    assert!(rank.device_ops.is_empty());
    assert_scripted_tokens(&rank, "after-refusals", 2);
}

#[test]
fn startup_requests_run_on_every_rank_and_leave_nothing_behind() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Dp(2)] {
        let (_, _, num_engines) = layout.sizes();
        // The client's prompt is the first startup prompt of each phase.
        let prompt = |rid| {
            EngineRequest::Add(Box::new(TokenizedGenerateReqInput {
                input_ids: Some(vec![1; 48]),
                ..request(rid, 0, budget(3))
            }))
        };
        let mut script: Script = vec![Vec::new(); 30];
        script[0].push(prompt("client"));
        script[15].push(prompt("again"));
        let setup = Setup {
            startup: vec![
                startup::Phase {
                    batch: 1,
                    prompt_len: 48,
                },
                startup::Phase {
                    batch: 2,
                    prompt_len: 48,
                },
            ],
            ..Setup::default()
        };
        let ranks = run_scripted(
            layout,
            1,
            Tiers::DeviceOnly,
            setup,
            vec![script; num_engines],
            no_reaction,
        );
        for rank in &ranks {
            assert_eq!(rank.outcome, Ok(()), "{layout:?}");
            let started: Vec<_> = rank
                .released
                .iter()
                .filter(|(rid, _)| rid.starts_with(startup::RID_PREFIX))
                .collect();
            assert_eq!(started.len(), 3, "{layout:?}");
            assert!(rank
                .outputs
                .iter()
                .all(|output| !output.rid.starts_with(startup::RID_PREFIX)));
        }
        for engine in ranks.iter().filter(|rank| !rank.outputs.is_empty()) {
            let cached = |rid: &str| {
                engine
                    .outputs
                    .iter()
                    .rfind(|output| output.rid == rid)
                    .unwrap()
                    .cached_tokens
            };
            // Startup dropped its prefixes; serving still caches.
            assert_eq!(cached("client"), 0, "{layout:?}");
            assert!(cached("again") > 0, "{layout:?}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn shared_images_survive_relay_and_admission_only_for_their_own_request() {
    use std::{fs, os::unix::fs::MetadataExt};
    use ts_wire::{multimodal::IMAGE_SHM_PREFIX, ShmTensorHandle};

    let publish = |data: &[u8]| {
        let file = tempfile::Builder::new()
            .prefix(IMAGE_SHM_PREFIX)
            .rand_bytes(32)
            .tempfile_in("/dev/shm")
            .unwrap();
        fs::write(file.path(), data).unwrap();
        file.into_temp_path()
    };
    let image = |rid: &str, source: &Path| {
        let mut req = epd_request(rid);
        let item = &mut req.multimodal_inputs.as_mut().unwrap().mm_items[0];
        item.encode_handshake = None;
        item.feature_shm = Some(ShmTensorHandle {
            shm_name: source.file_name().unwrap().to_str().unwrap().to_owned(),
            shape: vec![1],
            dtype: "bfloat16".into(),
        });
        EngineRequest::Add(Box::new(req))
    };

    for layout in [Layout::Tp(2), Layout::Pp(2)] {
        let malformed = publish(&[0]);
        let original = publish(&[0x80, 0x3f]);
        let duplicate = publish(&[0, 0]);
        let queue = Arc::new(Mutex::new(Vec::new()));
        let mut script: Script = vec![Vec::new(); 30];
        // Message positions include the refusal and the text request.
        script[0] = vec![
            image("bad", &malformed),
            EngineRequest::Add(Box::new(request("text", 8, budget(3)))),
            image("image", &original),
            image("image", &duplicate),
        ];
        let ranks = run_scripted(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                image_queue: Some(queue.clone()),
                ..Setup::default()
            },
            vec![script],
            no_reaction,
        );
        assert!(ranks.iter().all(|rank| rank.outcome.is_ok()));
        assert_scripted_tokens(&ranks[0], "text", 3);
        let refusal = |rid: &str, reason: &str| {
            let output = ranks[0].outputs.iter().find(|o| o.rid == rid).unwrap();
            assert_eq!(output.finish_reason, Some("abort"));
            let details = output.finish_details.as_ref().unwrap();
            assert_eq!(
                details.get(&"status_code".to_owned()),
                Some(&Value::from(400i64))
            );
            assert!(matches!(details.get(&"message".to_owned()),
                Some(Value::Str(message)) if message.contains(reason)));
        };
        assert_eq!(malformed.metadata().unwrap().nlink(), 1);
        assert_eq!(duplicate.metadata().unwrap().nlink(), 1);
        let admissions = Arc::try_unwrap(queue).unwrap().into_inner().unwrap();
        if matches!(layout, Layout::Pp(_)) {
            refusal("image", "image SHM handoff is disabled");
            assert!(admissions.is_empty());
            assert_eq!(original.metadata().unwrap().nlink(), 1);
            continue;
        }

        refusal("bad", "invalid image segment size");
        assert_scripted_tokens(&ranks[0], "image", 3);
        original.close().unwrap();
        assert_eq!(admissions.len(), 2);
        let paths = admissions
            .iter()
            .map(|admission| {
                let frames = admission.multimodal.as_ref().unwrap();
                let EngineRequest::Add(req) = EngineRequest::from_frames(frames).unwrap() else {
                    panic!()
                };
                let items = req.multimodal_inputs.unwrap().mm_items;
                Path::new("/dev/shm").join(&items[0].feature_shm.as_ref().unwrap().shm_name)
            })
            .collect::<Vec<_>>();
        assert_eq!(paths[0], paths[1]);
        assert_eq!(fs::read(&paths[0]).unwrap(), [0x80, 0x3f]);
        // Discarding the forward queue before attach releases the last claim.
        drop(admissions);
        assert!(!paths[0].exists());
    }
}

#[test]
fn duplicate_submissions_preserve_the_original_stream_on_every_rank() {
    for layout in [Layout::Single, Layout::Tp(2)] {
        for depth in 0..=2 {
            let mut script: Script = vec![Vec::new(); 30];
            script[0] = vec![
                EngineRequest::Add(Box::new(request("original", 16, budget(8)))),
                EngineRequest::Add(Box::new(request("original", 20, budget(2)))),
                EngineRequest::Add(Box::new(request("healthy", 16, budget(3)))),
            ];
            // Ingress would normally send this malformed request a final error.
            script[1].push(EngineRequest::Add(Box::new(request(
                "original",
                0,
                budget(2),
            ))));
            script[2].push(EngineRequest::Add(Box::new(request(
                "original",
                20,
                budget(2),
            ))));
            let ranks = run_scripted(
                layout,
                depth,
                Tiers::DeviceOnly,
                Setup::default(),
                vec![script],
                no_reaction,
            );
            assert_scripted_tokens(&ranks[0], "original", 8);
            assert_scripted_tokens(&ranks[0], "healthy", 3);
            assert!(ranks[0]
                .outputs
                .iter()
                .filter(|output| output.rid == "original")
                .all(|output| output.prompt_tokens == 16));
            for rank in ranks {
                assert_eq!(rank.outcome, Ok(()));
                assert_eq!(
                    rank.released
                        .iter()
                        .filter(|(rid, _)| rid == "original")
                        .count(),
                    1
                );
            }
        }
    }
}

#[test]
fn duplicate_submissions_cannot_replace_a_request_being_aborted() {
    for depth in 0..=2 {
        let mut script: Script = vec![Vec::new(); 30];
        script[0].push(EngineRequest::Add(Box::new(request(
            "aborted",
            16,
            budget(20),
        ))));
        script[1] = vec![
            EngineRequest::Abort(vec!["aborted".to_owned()]),
            EngineRequest::Add(Box::new(request("aborted", 20, budget(2)))),
            EngineRequest::Add(Box::new(request("healthy", 16, budget(3)))),
        ];
        let ranks = run_scripted(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![script],
            no_reaction,
        );
        assert_scripted_tokens(&ranks[0], "healthy", 3);
        assert_eq!(
            ranks[0]
                .released
                .iter()
                .filter(|(rid, _)| rid == "aborted")
                .count(),
            1
        );
        assert!(!ranks[0].finished.iter().any(|(rid, _)| rid == "aborted"));
    }
}

#[test]
fn duplicate_submissions_after_final_output_refuse_a_retiring_id() {
    fn retry(outputs: &[StreamedOutput]) -> Vec<EngineRequest> {
        if outputs
            .iter()
            .any(|output| output.rid == "retiring" && output.finish_reason == Some("length"))
        {
            vec![
                EngineRequest::Add(Box::new(request("retiring", 20, budget(3)))),
                EngineRequest::Add(Box::new(request("healthy", 16, budget(3)))),
            ]
        } else {
            Vec::new()
        }
    }
    for depth in 0..=2 {
        let mut script: Script = vec![Vec::new(); 30];
        script[0].push(EngineRequest::Add(Box::new(request(
            "retiring",
            16,
            budget(2),
        ))));
        let ranks = run_scripted(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![script],
            retry,
        );
        assert_scripted_tokens(&ranks[0], "healthy", 3);
        let finals: Vec<_> = ranks[0]
            .outputs
            .iter()
            .filter(|output| output.rid == "retiring" && output.finish_reason.is_some())
            .collect();
        assert_eq!(finals.len(), 2);
        assert_eq!(finals[0].finish_reason, Some("length"));
        assert_eq!(finals[1].finish_reason, Some("abort"));
        assert_eq!(finals[1].completion_tokens, 0);
        assert_eq!(
            finals[1]
                .finish_details
                .as_ref()
                .unwrap()
                .get(&"status_code".to_owned()),
            Some(&Value::from(409i64)),
        );
        // The refused request was never admitted or released on the data plane.
        assert_eq!(
            ranks[0]
                .released
                .iter()
                .filter(|(rid, _)| rid == "retiring")
                .count(),
            1
        );
    }
}

#[test]
fn duplicate_submissions_while_paused_keep_the_first_admission() {
    let mut script: Script = vec![Vec::new(); 30];
    script[0] = vec![
        EngineRequest::Control(Box::new(pause("freeze"))),
        EngineRequest::Add(Box::new(request("withheld", 16, budget(5)))),
        EngineRequest::Control(Box::new(pause("freeze"))),
        EngineRequest::Add(Box::new(request("withheld", 20, budget(2)))),
    ];
    script[1].push(EngineRequest::Add(Box::new(request(
        "withheld",
        20,
        budget(2),
    ))));
    script[3].push(EngineRequest::Control(Box::new(resume())));
    let ranks = run_scripted(
        Layout::Tp(2),
        1,
        Tiers::DeviceOnly,
        Setup::default(),
        vec![script],
        no_reaction,
    );
    assert_scripted_tokens(&ranks[0], "withheld", 5);
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.released.len(), 1);
    }
}

#[test]
fn duplicate_submissions_can_reuse_an_id_after_scheduler_retirement() {
    for depth in 0..=2 {
        let mut script: Script = vec![Vec::new(); 40];
        script[0].push(EngineRequest::Add(Box::new(request(
            "reused",
            16,
            budget(2),
        ))));
        script[20].push(EngineRequest::Add(Box::new(request(
            "reused",
            20,
            budget(3),
        ))));
        let ranks = run_scripted(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![script],
            no_reaction,
        );
        assert_eq!(ranks[0].outcome, Ok(()));
        let finals: Vec<_> = ranks[0]
            .outputs
            .iter()
            .filter(|output| output.finish_reason.is_some())
            .collect();
        assert_eq!(finals.len(), 2);
        assert_eq!(
            (finals[0].prompt_tokens, finals[0].completion_tokens),
            (16, 2)
        );
        assert_eq!(
            (finals[1].prompt_tokens, finals[1].completion_tokens),
            (20, 3)
        );
        assert!(finals
            .iter()
            .all(|output| output.finish_reason == Some("length")));
    }
}

#[test]
fn scheduler_submission_errors_release_the_rejected_batch_and_keep_serving() {
    for depth in 0..=2 {
        let mut script: Script = vec![Vec::new(); 30];
        script[0] = vec![
            EngineRequest::Add(Box::new(request("batch-peer", 16, budget(2)))),
            EngineRequest::Add(Box::new(request("oversized", 16, budget(10000)))),
        ];
        script[1].push(EngineRequest::Add(Box::new(request(
            "healthy",
            16,
            budget(3),
        ))));
        let ranks = run_scripted(
            Layout::Tp(2),
            depth,
            Tiers::DeviceOnly,
            Setup {
                context_limit: Some(16384),
                ..Setup::default()
            },
            vec![script],
            no_reaction,
        );
        assert_scripted_tokens(&ranks[0], "healthy", 3);
        for rid in ["batch-peer", "oversized"] {
            let refused: Vec<_> = ranks[0]
                .outputs
                .iter()
                .filter(|output| output.rid == rid)
                .collect();
            assert_eq!(refused.len(), 1);
            assert_eq!(refused[0].finish_reason, Some("abort"));
            assert!(refused[0].output_ids.is_empty());
            let message = refused[0]
                .finish_details
                .as_ref()
                .unwrap()
                .get(&"message".to_owned());
            assert!(
                matches!(message, Some(Value::Str(message)) if message.contains("exceeds cache capacity"))
            );
        }
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(rank.released.len(), 3);
            assert!(rank
                .released
                .iter()
                .filter(|(rid, _)| rid != "healthy")
                .all(|(_, generated)| *generated == 0));
        }
    }
}

async fn collect(mut stream: RequestStream) -> Vec<OutputChunk> {
    let mut chunks = Vec::new();
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(10), stream.next())
        .await
        .unwrap()
    {
        chunks.push(chunk.unwrap());
    }
    chunks
}

async fn run(client: &EngineClient, request: TokenizedGenerateReqInput) -> Vec<OutputChunk> {
    collect(client.generate(request).await.unwrap()).await
}

fn tokens(chunks: &[OutputChunk]) -> Vec<i32> {
    chunks.iter().flat_map(|c| c.output_ids.clone()).collect()
}

async fn check_health(engine: &Engine) -> Vec<bool> {
    let request = ControlRequest::CheckHealth(ts_wire::control::CheckHealthReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    tokio::time::timeout(Duration::from_secs(5), engine.client.control(request))
        .await
        .expect("health query blocked on the control loop")
        .unwrap()
        .into_iter()
        .map(|reply| match reply {
            ControlOutput::CheckHealth(reply) => reply.success,
            reply => panic!("unexpected reply {reply:?}"),
        })
        .collect()
}

fn health_setup() -> Setup {
    Setup {
        health_timeout: Some(Duration::from_secs(2)),
        ..Setup::default()
    }
}

#[test]
fn read_ahead_stop_never_reopens_serving_on_the_owner() {
    for depth in 0..=2 {
        let health: Vec<_> = (0..2)
            .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
            .collect();
        // Fill the pipeline with distinct prompts. The first commit reads the
        // closing input while another `depth` forwards remain in flight.
        let mut script: Script = (0..=depth)
            .map(|i| vec![add(&format!("closing-{i}"), 1 + 100 * i as i32, 32, 5)])
            .collect();
        script.push(Vec::new());
        let completion = Gate::closed();
        let mut closing_epoch = None;
        let ranks = run_scripted_live(
            Layout::Tp(2),
            depth,
            Tiers::DeviceOnly,
            Setup {
                health: health.clone(),
                completion_gate: Some(completion.clone()),
                ..Setup::default()
            },
            vec![script],
            no_reaction,
            LiveRun {
                inputs: Vec::new(),
                drive: |_: &[LiveObservation], _: &AtomicBool| {
                    let _release = ReleaseStoreGate(completion.clone());
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !completion.entered.load(Ordering::Acquire) {
                        assert!(Instant::now() < deadline, "no commit at depth {depth}");
                        thread::sleep(Duration::from_millis(1));
                    }
                    let owner = health[0].snapshot();
                    assert_eq!(
                        owner.lifecycle,
                        HealthLifecycle::Maintenance,
                        "depth {depth}"
                    );
                    closing_epoch = Some(owner.epoch);
                },
            },
        );
        for (rank, member) in ranks.iter().zip(&health) {
            assert!(rank.outcome.is_ok(), "depth {depth}: {:?}", rank.outcome);
            assert!(rank.forwards > depth, "depth {depth}");
            let state = member.snapshot();
            assert_eq!(
                state.lifecycle,
                HealthLifecycle::Maintenance,
                "depth {depth}"
            );
            // Reopening and stopping again would leave the same lifecycle
            // but advance the epoch twice more.
            assert_eq!(Some(state.epoch), closing_epoch, "depth {depth}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_probes_each_role_without_pd_rooms_or_transfers() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let wire = Arc::new(Mutex::new(Wire::default()));
        let engine = start_ranks_with(
            Layout::Single,
            0,
            Tiers::DeviceOnly,
            Setup {
                pd: (role != Role::Plain).then(|| Pd {
                    role,
                    wire: wire.clone(),
                }),
                ..health_setup()
            },
        )
        .await;
        assert_eq!(check_health(&engine).await, [true], "{role:?}");
        let released = engine.released();
        if role == Role::Decode {
            assert!(released.is_empty());
            assert_eq!(engine.idle_forwards(0), 1);
            assert_eq!(
                engine.ranks[0]
                    .idle_synchronizations
                    .load(Ordering::Relaxed),
                1
            );
        } else {
            assert_eq!(released.len(), 1, "{role:?}");
            assert_eq!(released[0].1, if role == Role::Plain { 2 } else { 1 });
        }
        assert!(wire.lock().unwrap().rooms.is_empty(), "{role:?}");
        assert!(
            engine.ranks[0].landed.lock().unwrap().is_empty(),
            "{role:?}"
        );
        let admission = admission_on_every_rank(&engine).await;
        assert_eq!(
            admission[0].free_slots, admission[0].total_slots,
            "{role:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_reuses_business_commits_but_probes_do_not_renew_them() {
    let engine = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    let chunks = run(&engine.client, request("business", 300, budget(3))).await;
    assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
    flush_until_idle(&engine).await;
    let plans = engine.ranks[0].plans.lock().unwrap().len();
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.ranks[0].plans.lock().unwrap().len(), plans);
    assert_eq!(engine.released(), [("business".to_owned(), 5)]);

    let idle = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    for expected in 1..=2 {
        assert_eq!(check_health(&idle).await, [true]);
        assert_eq!(idle.released().len(), expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_requires_every_tensor_and_pipeline_rank() {
    for layout in [Layout::Tp(2), Layout::Pp(2), Layout::TpDp { tp: 2, dp: 2 }] {
        let engine = start_ranks_with(layout, 2, Tiers::DeviceOnly, health_setup()).await;
        assert!(
            check_health(&engine).await.into_iter().all(|ready| ready),
            "{layout:?}"
        );
        engine.settle().await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            let released = member.released.lock().unwrap();
            assert_eq!(released.len(), 1, "{layout:?}, rank {rank}");
            if !matches!(layout, Layout::Pp(_)) || rank == 1 {
                assert_eq!(released[0].1, 4, "{layout:?}, rank {rank}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_pause_and_memory_release_invalidate_recent_business() {
    let engine = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    run(&engine.client, request("before-maintenance", 8, budget(2))).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(
        control(&engine, pause("wait")).await,
        [("PauseSchedulerReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released().len(), 2, "resume needs new evidence");
    assert_eq!(
        control(&engine, memory_request(true, None, None)).await,
        [("ReleaseMemoryOccupationReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(
        control(&engine, memory_request(false, None, None)).await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(
        engine.released().len(),
        3,
        "memory restoration needs new evidence"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn follower_local_stop_keeps_idle_probe_collectives_aligned() {
    let layout = Layout::Tp(2);
    let setup = health_setup();
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
        .collect();
    let (listeners, addresses) = mesh_listeners(2);
    let (ready, ready_ranks) = std::sync::mpsc::channel();
    let (reports, outcomes) = std::sync::mpsc::channel();
    let mut commands = Vec::new();
    let mut released = Vec::new();
    let mut threads = Vec::new();
    for (rank, listener) in listeners.into_iter().enumerate() {
        let device = fake_device(layout, rank, &setup);
        released.push(device.released.clone());
        let (send, receive) = std::sync::mpsc::channel();
        commands.push(send);
        let (ready, reports) = (ready.clone(), reports.clone());
        let (setup, health, addresses) = (setup.clone(), health[rank].clone(), addresses.clone());
        threads.push(thread::spawn(move || {
            let mesh = Mesh::connect(rank, listener, &addresses, Duration::from_secs(5)).unwrap();
            let replica = Group::new(1, vec![0, 1], rank).unwrap();
            let scheduler = Arc::new(parking_lot::Mutex::new(new_scheduler(
                Tiers::DeviceOnly,
                Role::Plain,
                1,
                &setup,
            )));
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
            let mut event_loop = EventLoop::new(
                scheduler,
                device,
                None::<ScriptedFrontend>,
                outputs,
                loop_config(0, false, &setup),
                Ranks {
                    mesh,
                    replica,
                    pp: None,
                    dp: None,
                    ep: None,
                },
                Subsystems::default(),
            );
            event_loop.attach_health(health.clone());
            health.mark_serving(Instant::now());
            ready.send(rank).unwrap();
            while let Ok(stop) = receive.recv() {
                let outcome = event_loop.round(stop).map_err(|error| error.to_string());
                let finished = outcome != Ok(false);
                reports.send((rank, outcome.clone())).unwrap();
                if finished {
                    return outcome.map(|_| ());
                }
            }
            Ok(())
        }));
    }
    for _ in 0..2 {
        ready_ranks.recv_timeout(Duration::from_secs(10)).unwrap();
    }
    for member in &health {
        assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Serving);
    }
    let mut check = Box::pin(health[0].check_forward());
    tokio::select! {
        biased;
        result = &mut check => panic!("idle check bypassed its probe: {result}"),
        () = std::future::ready(()) => {}
    }
    let round = |stops: [bool; 2]| {
        for (send, stop) in commands.iter().zip(stops) {
            send.send(stop).unwrap();
        }
        let mut results: Vec<_> = (0..2)
            .map(|_| {
                outcomes
                    .recv_timeout(Duration::from_secs(10))
                    .expect("replica rounds must not hang on a follower's local stop")
            })
            .collect();
        results.sort_by_key(|(rank, _)| *rank);
        results
    };
    let mut result = None;
    for _ in 0..16 {
        // The owner starts the pending probe in this exact round. A local
        // follower signal must not change only its admission or collectives.
        assert_eq!(round([false, true]), [(0, Ok(false)), (1, Ok(false))]);
        for member in &health {
            assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Serving);
        }
        tokio::select! {
            biased;
            healthy = &mut check => { result = Some(healthy); break; },
            () = std::future::ready(()) => {}
        }
    }
    assert_eq!(result, Some(true), "the probe must compute and retire");
    let owner_release = released[0].lock().unwrap().clone();
    assert_eq!(owner_release.len(), 1);
    assert_eq!(*released[1].lock().unwrap(), owner_release);
    assert_eq!(round([true, false]), [(0, Ok(true)), (1, Ok(true))]);
    for member in &health {
        assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Maintenance);
    }
    for thread in threads {
        assert_eq!(thread.join().unwrap(), Ok(()));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_does_not_use_startup_requests_as_business_evidence() {
    let engine = start_ranks_with(
        Layout::Single,
        2,
        Tiers::DeviceOnly,
        Setup {
            startup: vec![startup::Phase {
                prompt_len: 32,
                batch: 1,
            }],
            ..health_setup()
        },
    )
    .await;
    let startup_released = engine.released().len();
    assert_eq!(startup_released, 1);
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released().len(), startup_released + 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_checks_preserve_overlapping_business_and_request_capacity() {
    for depth in [0, 2] {
        let engine =
            start_ranks_with(Layout::Tp(2), depth, Tiers::DeviceOnly, health_setup()).await;
        let stream = engine
            .client
            .generate(request("overlapping-business", 32, budget(30)))
            .await
            .unwrap();
        let (healthy, chunks) = tokio::join!(check_health(&engine), collect(stream));
        assert_eq!(healthy, [true]);
        assert_eq!(tokens(&chunks), (1000..1030).collect::<Vec<_>>());
        engine.settle().await;
        let admission = admission_on_every_rank(&engine).await;
        for (rank, capacity) in admission.into_iter().enumerate() {
            assert_eq!(
                capacity.free_slots, capacity.total_slots,
                "depth {depth}, rank {rank}"
            );
            assert_eq!(
                engine.released_on(rank),
                [("overlapping-business".to_owned(), 30 + depth as i32)]
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_stalled_rank_times_out_and_keeps_probe_until_retirement() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Pp(2)] {
        let stalled_rank = layout.sizes().0 - 1;
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_forward_rank: Some(stalled_rank),
                ..Setup::default()
            },
        )
        .await;
        let began = Instant::now();
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(began.elapsed() < Duration::from_secs(2), "{layout:?}");
        assert!(
            !engine.ranks[stalled_rank].plans.lock().unwrap().is_empty(),
            "{layout:?}"
        );
        assert!(engine.released_on(stalled_rank).is_empty(), "{layout:?}");
        // The existing timed-out GPU work still owns this check's slot.
        let began = Instant::now();
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(began.elapsed() < Duration::from_millis(120), "{layout:?}");
        engine.ranks[stalled_rank]
            .launch_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while engine
                .ranks
                .iter()
                .any(|rank| rank.released.lock().unwrap().is_empty())
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("late completion must still retire the old probe");
        // GetAdmission crosses a normal round after local release/fence work.
        let capacity = admission_on_every_rank(&engine).await;
        for rank in capacity {
            assert_eq!(rank.free_slots, rank.total_slots, "{layout:?}");
        }
        assert_eq!(check_health(&engine).await, [true], "{layout:?}");
        engine.settle().await;
        assert_eq!(engine.released().len(), 2, "{layout:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hundred_health_callers_share_one_synchronized_decode_idle_round() {
    for hold_until_timeout in [false, true] {
        let budget = Duration::from_secs(2);
        let engine = start_ranks_with(
            Layout::Tp(2),
            0,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(budget),
                held_forward_rank: Some(1),
                pd: Some(Pd {
                    role: Role::Decode,
                    wire: Arc::default(),
                }),
                ..Setup::default()
            },
        )
        .await;
        // Socket registration can finish before the rank enters Serving.
        // Cross one normal control round before measuring a shared probe.
        admission_on_every_rank(&engine).await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            let snapshot = member.health.as_ref().unwrap().snapshot();
            assert_eq!(
                snapshot.lifecycle,
                HealthLifecycle::Serving,
                "rank {rank} must enter Serving before the probe budget starts: {snapshot:?}"
            );
        }
        // Use the native entry each transport RPC awaits. The typed test
        // client's control() serializes operations with the same reply tag.
        let health = engine.ranks[0].health.as_ref().unwrap();
        let started = tokio::time::Instant::now();
        let mut callers = Vec::with_capacity(100);
        for index in 0..100 {
            if index == 50 && hold_until_timeout {
                tokio::time::sleep_until(started + budget / 2).await;
            }
            let mut caller = Box::pin(health.check_forward());
            // Poll each caller through registration before registering the
            // next. The blocked follower synchronization keeps all 100 checks in flight.
            tokio::select! {
                biased;
                result = &mut caller => {
                    let snapshot = health.snapshot();
                    panic!("caller {index} bypassed the held synchronization: {result}; hold_until_timeout={hold_until_timeout}; lifecycle={:?}; loop_age={:?}; snapshot={snapshot:?}",
                        snapshot.lifecycle, Instant::now().saturating_duration_since(snapshot.last_loop_progress));
                },
                () = std::future::ready(()) => {}
            }
            callers.push(caller);
        }
        // Include the creator among the callers that stop waiting.
        drop(callers.drain(..25));
        let sync = engine.ranks[1].launch_gate.as_ref().unwrap();
        tokio::time::timeout_at(started + budget, async {
            while !sync.entered.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the follower must reach the held execution stream synchronization");
        if !hold_until_timeout {
            sync.open();
        }
        // This bound falls between the original deadline and the deadline
        // a late caller would have received if joining renewed the budget.
        tokio::time::timeout_at(started + budget + budget / 4, async {
            for caller in callers {
                assert_eq!(caller.await, !hold_until_timeout);
            }
        })
        .await
        .expect("late callers or cancellation renewed the deadline");
        if hold_until_timeout {
            assert!(tokio::time::Instant::now() >= started + budget);
            assert_eq!(check_health(&engine).await, [false]);
        }
        sync.open();
        admission_on_every_rank(&engine).await;
        if hold_until_timeout {
            assert_eq!(check_health(&engine).await, [false]);
        }
        for (rank, member) in engine.ranks.iter().enumerate() {
            assert_eq!(engine.idle_forwards(rank), 1);
            assert_eq!(member.idle_synchronizations.load(Ordering::Relaxed), 1);
            assert!(engine.released_on(rank).is_empty());
            assert!(member
                .plans
                .lock()
                .unwrap()
                .iter()
                .all(|(_, rows, _)| rows.is_empty()));
        }
        for capacity in admission_on_every_rank(&engine).await {
            assert_eq!(capacity.free_slots, capacity.total_slots);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_fused_probe_ignores_stop_tokens() {
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            eos_token_ids: vec![1000],
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released()[0].1, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_data_parallel_business_cannot_mask_a_stalled_replica() {
    let engine = start_ranks_with(
        Layout::Dp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            health_timeout: Some(Duration::from_millis(180)),
            held_forward_rank: Some(1),
            ..Setup::default()
        },
    )
    .await;
    let mut business = request("healthy-replica-business", 16, budget(2));
    business.data_parallel_rank = Some(0);
    assert_eq!(tokens(&run(&engine.client, business).await), [1000, 1001]);
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.ranks[0]
            .health
            .as_ref()
            .unwrap()
            .snapshot()
            .last_business_success
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the healthy replica must publish its own business completion");
    assert!(engine.ranks[1]
        .health
        .as_ref()
        .unwrap()
        .snapshot()
        .last_business_success
        .is_none());
    let mut ready = check_health(&engine).await;
    ready.sort_unstable();
    assert_eq!(ready, [false, true]);
    assert!(engine.released_on(1).is_empty());
    engine.ranks[1].launch_gate.as_ref().unwrap().open();
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_expired_admission_never_dispatches_the_old_probe() {
    for (layout, held_rank) in [(Layout::Single, 0), (Layout::Tp(2), 0), (Layout::Tp(2), 1)] {
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_probe_admission_rank: Some(held_rank),
                ..Setup::default()
            },
        )
        .await;
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(
            engine.ranks[held_rank]
                .probe_admission_reached
                .load(Ordering::Acquire),
            "{layout:?}"
        );
        engine.ranks[held_rank]
            .probe_admission_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while engine.released_on(0).is_empty() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("expired preparation must retire its registered device state");
        let old_rid = engine.released_on(0)[0].0.clone();
        let capacity = admission_on_every_rank(&engine).await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            assert!(
                member
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|(_, rids, _)| !rids.contains(&old_rid)),
                "{layout:?}, rank {rank}"
            );
            assert_eq!(
                capacity[rank].free_slots, capacity[rank].total_slots,
                "{layout:?}, rank {rank}"
            );
        }
        tokio::time::timeout(Duration::from_secs(3), async {
            while check_health(&engine).await != [true] {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("a new check must execute after expired preparation retired");
        engine.settle().await;
        assert_eq!(engine.released().len(), 2, "{layout:?}");
    }
}

struct FirstCheckFrontend {
    inner: ScriptedFrontend,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
}

/// Submit the native check on this exact round, without yielding the loop
/// to another thread or waiting for a timer to establish ordering.
async fn start_idle_check(health: Arc<Health>) -> impl std::future::Future<Output = bool> {
    let mut check = Box::pin(async move { health.check_forward().await });
    tokio::select! {
        biased;
        result = &mut check => panic!("idle check bypassed its probe: {result}"),
        () = std::future::ready(()) => check,
    }
}

fn first_check(
    mut first: Option<(Arc<Health>, tokio::runtime::Handle)>,
) -> Box<dyn FnMut() + Send> {
    Box::new(move || {
        if let Some((health, runtime)) = first.take() {
            // Cancel only the caller, leaving the original timer alive.
            drop(runtime.block_on(start_idle_check(health)));
        }
    })
}

impl Frontend for FirstCheckFrontend {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        if self.skip_receives > 0 {
            self.skip_receives -= 1;
            return self.inner.receive(wait);
        }
        (self.on_receive)();
        self.inner.receive(wait)
    }

    fn closed(&self) -> bool {
        self.inner.closed()
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, load: Load) {
        self.inner.send(outputs, load);
    }

    fn reply(&mut self, output: ControlOutput) {
        self.inner.reply(output);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_expired_probe_propagates_expert_recording_failure() {
    fn windowed(size: usize, rank: usize) -> EplbConfig {
        EplbConfig {
            window_size: 1,
            rebalance_num_iterations: 100,
            ..eplb_config(size, rank)
        }
    }

    let timeout = Duration::from_millis(250);
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(timeout, Instant::now())))
        .collect();
    let setup = Setup {
        health: health.clone(),
        eplb: Some(windowed),
        held_probe_admission_rank: Some(0),
        ..Setup::default()
    };
    let layout = Layout::Dp(2);
    let (listeners, addresses) = mesh_listeners(2);
    let runtime = tokio::runtime::Handle::current();
    let mut admission_gate = None;
    let mut observations = Vec::new();
    let threads: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, mesh_listener)| {
            let mut device = fake_device(layout, rank, &setup);
            // Both ranks fail at the same real recording edge. The peer exits
            // too, so the old swallowed-error path cannot hang in its next DP
            // collective and masquerade as the expected data-plane failure.
            device.fail_expert_recording = true;
            if rank == 0 {
                admission_gate = device.probe_admission_gate.clone();
            }
            observations.push((device.plans.clone(), device.idle_forwards.clone()));
            let mut script = vec![Vec::new(); 4];
            if rank == 1 {
                script[0].push(EngineRequest::Add(Box::new(request(
                    "peer-business-during-probe-cancel",
                    8,
                    budget(3),
                ))));
            }
            let frontend = FirstCheckFrontend {
                inner: ScriptedFrontend {
                    input: None,
                    script: script.into(),
                    react: no_reaction,
                    reacted: Vec::new(),
                    replies: Arc::default(),
                    finished: Arc::default(),
                    outputs: Arc::default(),
                },
                skip_receives: 0,
                on_receive: first_check((rank == 0).then(|| (health[0].clone(), runtime.clone()))),
            };
            let spec = RankSpec {
                rank,
                layout,
                tiers: Tiers::DeviceOnly,
                config: loop_config(0, false, &setup),
                setup: setup.clone(),
                mesh_listener,
                addresses: addresses.clone(),
                scheduler_observer: None,
                kv_events_progress: None,
            };
            thread::spawn(move || {
                let outcome = run_rank(spec, device, None, || frontend, &AtomicBool::new(false));
                let recording_error = matches!(
                    &outcome,
                    Err(LoopError::DataPlane(DataPlaneError(message)))
                        if message == "injected expert recording failure"
                );
                (outcome.map_err(|error| error.to_string()), recording_error)
            })
        })
        .collect();
    let admission_gate = admission_gate.unwrap();
    let reached = tokio::time::timeout(Duration::from_secs(3), async {
        while !admission_gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    if reached.is_ok() {
        tokio::time::sleep(timeout + Duration::from_millis(30)).await;
    }
    admission_gate.open();
    reached.expect("the first round must admit the probe before its deadline");
    let outcomes = tokio::time::timeout(
        Duration::from_secs(30),
        tokio::task::spawn_blocking(move || {
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        }),
    )
    .await
    .expect("both ranks must exit after the recording failure")
    .unwrap();
    assert!(
        outcomes[0].1,
        "probe cancellation lost its data-plane error: {:?}",
        outcomes[0].0
    );
    assert_eq!(health[0].snapshot().lifecycle, HealthLifecycle::Fatal);
    assert_eq!(*observations[0].1.lock().unwrap(), 1);
    assert!(observations[0]
        .0
        .lock()
        .unwrap()
        .iter()
        .all(|(_, rids, _)| rids.is_empty()));
    assert!(observations[1]
        .0
        .lock()
        .unwrap()
        .iter()
        .any(|(_, rids, _)| rids
            .iter()
            .any(|rid| rid == "peer-business-during-probe-cancel")));
}

#[tokio::test(flavor = "multi_thread")]
async fn one_scheduler_rejects_after_probe_preflight() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            small_cache_rank: Some(1),
            probe_prefill_tokens: Some(128),
            max_scheduled_tokens: Some(128),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
    for rank in &engine.ranks {
        assert!(rank.plans.lock().unwrap().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_rejects_probe_on_one_member_without_splitting_tp() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            reject_probe_rank: Some(1),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    assert!(engine.released().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_probe_recomputes_its_full_query_geometry() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            probe_prefill_tokens: Some(32),
            max_scheduled_tokens: Some(32),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    // Identical token IDs deliberately leave a reusable cached prefix after
    // the first probe; readiness must compute its own full query span again.
    for expected in 1..=2 {
        assert_eq!(check_health(&engine).await, [true]);
        assert_eq!(engine.released().len(), expected);
    }
    engine.settle().await;
    for member in &engine.ranks {
        let lengths: Vec<i32> = member
            .prefill_lengths
            .lock()
            .unwrap()
            .iter()
            .map(|(_, len)| *len)
            .collect();
        assert_eq!(lengths, [32, 32]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_probe_refuses_a_chunk_below_its_query_geometry() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            probe_prefill_tokens: Some(32),
            max_scheduled_tokens: Some(16),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    let capacity = admission_on_every_rank(&engine).await;
    for (rank, member) in engine.ranks.iter().enumerate() {
        assert_eq!(capacity[rank].free_slots, capacity[rank].total_slots);
        assert!(member
            .prefill_lengths
            .lock()
            .unwrap()
            .iter()
            .all(|(_, len)| *len < 32));
        assert!(member
            .health
            .as_ref()
            .unwrap()
            .snapshot()
            .last_business_success
            .is_none());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_private_request_id_stays_reserved_until_replica_retirement() {
    for (layout, held_rank) in [(Layout::Single, 0), (Layout::Tp(2), 1)] {
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_replay_retirement_rank: Some(held_rank),
                ..Setup::default()
            },
        )
        .await;
        let pending_check = check_health(&engine);
        tokio::pin!(pending_check);
        tokio::select! {
            result = &mut pending_check => panic!("probe answered before its held retirement: {result:?}"),
            () = async {
                tokio::time::timeout(Duration::from_secs(2), async {
                    while engine.released_on(0).is_empty() {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                }).await.expect("probe must reach its device release");
            } => {}
        }
        let private_rid = engine.released_on(0)[0].0.clone();
        let collision = tokio::time::timeout(
            Duration::from_secs(2),
            run(&engine.client, request(&private_rid, 3, budget(2))),
        )
        .await
        .expect("a private ID collision must answer with a refusal");
        assert!(tokens(&collision).is_empty());
        let last = collision
            .last()
            .expect("the private ID collision must answer");
        assert_eq!(last.finish_reason.as_deref(), Some("abort"));
        let details = &last.finish_details.as_ref().unwrap().0;
        assert!(details
            .iter()
            .any(|(key, value)| key == "status_code" && value == &Value::from(409i64)));
        assert_eq!(
            engine.released().len(),
            1,
            "collision must not create a new device admission"
        );
        assert_eq!(pending_check.await, [false]);
        engine.ranks[held_rank]
            .replay_retirement_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while check_health(&engine).await != [true] {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("old probe must retire before a new check succeeds");
        let after = run(&engine.client, request(&private_rid, 3, budget(2))).await;
        assert_eq!(tokens(&after), [1000, 1001]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_queue_drain_requires_a_new_probe_before_recovery() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::L3,
        Setup {
            health: vec![health.clone()],
            l3_held_queries: true,
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("drained-after-timeout", 65, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("business must be queued on the held storage query");
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    assert!(engine.client.abort("drained-after-timeout").await.unwrap());
    drop(business);
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.released().is_empty() || health.snapshot().no_progress_since.is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the aborted business request must actually drain without computation");
    assert_eq!(engine.released(), [("drained-after-timeout".to_owned(), 0)]);
    assert!(health.snapshot().last_business_success.is_none());
    assert!(
        !health.check(Instant::now()),
        "queue drain and a fresh heartbeat are not recovery"
    );
    let pending = check_health(&engine);
    tokio::pin!(pending);
    tokio::select! {
        result = &mut pending => panic!("queue drain bypassed the recovery probe: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("recovery must admit a real probe");
        } => {}
    }
    engine.ranks[0].storage_gate.open();
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    assert_eq!(pending.await, [true]);
    engine.settle().await;
    let released = engine.released();
    assert_eq!(released.len(), 2);
    assert!(released
        .iter()
        .any(|(rid, tokens)| rid != "drained-after-timeout" && *tokens == 2));
    assert!(
        health.snapshot().last_business_success.is_none(),
        "recovery probe is not business evidence"
    );
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_delayed_business_publication_is_not_recovery() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let release = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            release_gate: Some(release.clone()),
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("computed-before-release-stall", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !release.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("valid business commit must reach the held release");
    let completed_before_release = Instant::now();
    assert!(
        health.snapshot().last_business_success.is_none(),
        "the round has not published its commit yet"
    );
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    release.open();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the valid business commit must be recorded");
    assert!(
        published <= completed_before_release,
        "business evidence must retain commit time, not late publication time"
    );
    assert!(
        !health.check(Instant::now()),
        "a pre-fault commit cannot prove recovery when finally published"
    );

    let recovery = check_health(&engine);
    tokio::pin!(recovery);
    tokio::select! {
        result = &mut recovery => panic!("late publication bypassed the new recovery forward: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("idle recovery must reach real probe admission");
        } => {}
    }
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    assert_eq!(recovery.await, [true]);
    engine.settle().await;
    assert_eq!(health.snapshot().last_business_success, Some(published));
    let released = engine.released();
    assert_eq!(released.len(), 2);
    assert!(released
        .iter()
        .any(|(rid, count)| rid == "computed-before-release-stall" && *count == 1));
    assert!(released
        .iter()
        .any(|(rid, count)| rid != "computed-before-release-stall" && *count == 2));
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_completed_result_delivery_delay_is_not_new_business_progress() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let delivery = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_return_gate: Some(delivery.clone()),
            held_forward_rank: Some(0),
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let _release_delivery = ReleaseStoreGate(delivery.clone());
    let forward = engine.ranks[0].launch_gate.as_ref().unwrap().clone();
    forward.open();
    let business = engine
        .client
        .generate(request("computed-before-result-delivery", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !delivery.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the device must complete before result delivery is held");
    let computed_before_delivery = Instant::now();
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);

    // Only the old result may advance; any new recovery computation waits.
    *forward.open.lock().unwrap() = false;
    forward.entered.store(false, Ordering::Release);
    delivery.open();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the delayed business result must retain its compute evidence");
    assert!(
        published <= computed_before_delivery,
        "result delivery must preserve the actual device completion time"
    );
    assert!(
        !health.check(Instant::now()),
        "the old computation cannot clear a fault observed during delivery"
    );
    let recovery = check_health(&engine);
    tokio::pin!(recovery);
    tokio::select! {
        result = &mut recovery => panic!("old result bypassed a new recovery probe: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("recovery must reach a new local probe admission");
        } => {}
    }
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    tokio::select! {
        result = &mut recovery => panic!("recovery answered before new computation: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !forward.entered.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("the new probe must reach ordinary local execution");
        } => {}
    }
    assert_eq!(health.snapshot().last_business_success, Some(published));
    forward.open();
    assert_eq!(recovery.await, [true]);
    admission_on_every_rank(&engine).await;
    assert_eq!(health.snapshot().last_business_success, Some(published));
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_scheduler_relock_delay_is_not_new_business_progress() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let completion = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_gate: Some(completion.clone()),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("computed-before-scheduler-relock", 4, budget(1)))
        .await
        .unwrap();
    let entered = tokio::time::timeout(Duration::from_secs(3), async {
        while !completion.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    if entered.is_err() {
        completion.open();
    }
    entered.expect("business must enter completion with the scheduler unlocked");

    let scheduler = engine.ranks[0].scheduler.lock().unwrap().clone().unwrap();
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel();
    let (unlock_tx, unlock_rx) = std::sync::mpsc::channel::<()>();
    let holder = thread::spawn(move || {
        let _scheduler = scheduler.lock();
        let _ = locked_tx.send(());
        // A dropped sender also releases the lock if a test assertion fails.
        let _ = unlock_rx.recv();
    });
    let locked = tokio::time::timeout(Duration::from_secs(3), locked_rx).await;
    if !matches!(locked, Ok(Ok(()))) {
        completion.open();
    }
    locked
        .expect("the concurrent scheduler holder must acquire its lock")
        .expect("the concurrent scheduler holder must remain alive");
    completion.open();
    tokio::time::timeout(Duration::from_secs(3), async {
        while *engine.ranks[0].commits.lock().unwrap() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the data plane must finish while the scheduler lock remains held");
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    let fault_observed_before_relock = Instant::now();

    unlock_tx.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the valid business commit must be recorded");
    assert!(
        published <= fault_observed_before_relock,
        "scheduler lock reacquisition must preserve the earlier completion time"
    );
    assert!(
        !health.check(Instant::now()),
        "a pre-fault completion cannot recover health after scheduler lock delay"
    );
    assert_eq!(
        engine.released(),
        [("computed-before-scheduler-relock".to_owned(), 1)]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_health_on_each_role_executes_a_local_forward() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let health = Arc::new(Health::new(Duration::from_secs(5), Instant::now()));
        let setup = Setup {
            health: vec![health.clone()],
            pd: (role != Role::Plain).then(|| Pd {
                role,
                wire: Default::default(),
            }),
            ..Default::default()
        };
        let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
        admission_on_every_rank(&engine).await;
        assert_eq!(check_health(&engine).await, [true]);
        assert!(health.snapshot().last_business_success.is_none());
        assert!(
            !engine.ranks[0].plans.lock().unwrap().is_empty(),
            "idle health must prove local {role:?} computation"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_frontend_wakes_before_a_short_health_deadline() {
    let health = Arc::new(Health::new(Duration::from_millis(4), Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health],
            ..Default::default()
        },
    )
    .await;
    admission_on_every_rank(&engine).await;
    let waits = engine.ranks[0].frontend_waits.lock().unwrap();
    assert!(waits
        .iter()
        .flatten()
        .any(|wait| *wait == Duration::from_millis(2)));
    assert!(waits
        .iter()
        .flatten()
        .all(|wait| *wait <= Duration::from_millis(2)));
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_transfer_waits_do_not_require_a_local_business_commit() {
    check_remote_waits(Layout::Single).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_transfer_waits_use_owner_load_and_follower_local_counts() {
    check_remote_waits(Layout::Tp(2)).await;
}

async fn check_remote_waits(layout: Layout) {
    for role in [Role::Prefill, Role::Decode] {
        let timeout = Duration::from_millis(100);
        let (mut setup, wire) = remote_wait_setup(role, timeout);
        wire.lock().unwrap().prefill_ranks = layout.sizes().1;
        setup.health = (0..layout.sizes().0)
            .map(|_| Arc::new(Health::new(timeout, Instant::now())))
            .collect();
        let members = setup.health.clone();
        let health = &members[0];
        let engine = start_ranks_with(layout, 1, Tiers::DeviceOnly, setup).await;
        let stream = engine
            .client
            .generate(disaggregated("waiting-for-peer", 1, 6, 4))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let waiting = match role {
                    Role::Prefill => health.snapshot().last_business_success.is_some(),
                    Role::Decode => wire
                        .lock()
                        .unwrap()
                        .rooms
                        .get(&1)
                        .is_some_and(|room| room.preallocated.is_some()),
                    Role::Plain => unreachable!(),
                };
                if waiting {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        tokio::time::sleep(timeout).await;
        admission_on_every_rank(&engine).await;
        for member in &members {
            assert!(member.snapshot().no_progress_since.is_none());
        }
        let before = health.snapshot().last_business_success;
        let plans = engine.ranks[0].plans.lock().unwrap().len();
        assert_eq!(check_health(&engine).await, [true]);
        assert!(
            engine.ranks[0].plans.lock().unwrap().len() > plans,
            "remote-only wait must still permit a local probe"
        );
        assert_eq!(health.snapshot().last_business_success, before);
        assert_eq!(
            wire.lock().unwrap().rooms.len(),
            1,
            "local health must not create another PD room"
        );
        drop(stream);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn grammar_compilation_wait_permits_real_health_probes_in_each_role() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let timeout = Duration::from_millis(300);
        let health = Arc::new(Health::new(timeout, Instant::now()));
        let compiling = Gate::closed();
        let compiler = Arc::new(HeldGrammarCompiler::new(compiling.clone()));
        let wire = Arc::new(Mutex::new(Wire {
            prefill_ranks: 1,
            ..Default::default()
        }));
        let engine = start_ranks_with(
            Layout::Single,
            1,
            Tiers::DeviceOnly,
            Setup {
                grammar: true,
                grammar_compiler: Some(compiler),
                health: vec![health.clone()],
                pd: (role != Role::Plain).then(|| Pd {
                    role,
                    wire: wire.clone(),
                }),
                deferred_allocation: role == Role::Prefill,
                ..Default::default()
            },
        )
        .await;
        let _release_compiler = ReleaseStoreGate(compiling.clone());
        let mut constrained = if role == Role::Plain {
            request("still-compiling", 4, budget(6))
        } else {
            disaggregated("still-compiling", 1, 4, 6)
        };
        constrained.sampling_params.regex = Some("a(b|x)".to_owned());
        let stream = engine.client.generate(constrained).await.unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !compiling.entered.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the business request must reach asynchronous compilation");
        tokio::time::sleep(timeout + Duration::from_millis(20)).await;
        admission_on_every_rank(&engine).await;
        for _ in 0..2 {
            let plans = engine.ranks[0].plans.lock().unwrap().len();
            assert_eq!(check_health(&engine).await, [true], "{role:?}");
            assert!(
                engine.ranks[0].plans.lock().unwrap().len() > plans,
                "{role:?}: compilation must permit a real local GPU probe"
            );
            assert!(!*compiling.open.lock().unwrap());
            let snapshot = health.snapshot();
            assert!(snapshot.no_progress_since.is_none(), "{role:?}");
            assert!(snapshot.last_business_success.is_none(), "{role:?}");
        }
        assert!(engine
            .released()
            .iter()
            .all(|(rid, _)| rid != "still-compiling"));
        drop(stream);
        compiling.open();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_ready_grammar_starts_a_new_local_business_budget() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let compiling = Gate::closed();
    let compiler = Arc::new(HeldGrammarCompiler::new(compiling.clone()));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            grammar: true,
            grammar_compiler: Some(compiler),
            health: vec![health.clone()],
            l3_held_queries: true,
            ..Default::default()
        },
    )
    .await;
    let _release_compiler = ReleaseStoreGate(compiling.clone());
    let mut constrained = request("ready-after-compilation", 65, budget(6));
    constrained.sampling_params.regex = Some("a(b|x)".to_owned());
    let stream = engine.client.generate(constrained).await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !compiling.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the business request must reach asynchronous compilation");
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    admission_on_every_rank(&engine).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert!(health.snapshot().last_business_success.is_none());
    let ready_at = Instant::now();
    compiling.open();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the compiled request must reach ordinary local cache admission");
    admission_on_every_rank(&engine).await;
    let since = health.snapshot().no_progress_since.unwrap();
    assert!(
        since >= ready_at,
        "compilation wait must not consume the local budget"
    );
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.ranks[0].storage_gate.open();
    assert_eq!(tokens(&collect(stream).await), [0, 1, 8]);
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn health_queries_finish_while_a_popped_forward_is_blocked() {
    let timeout = Duration::from_millis(100);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let gate = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_gate: Some(gate.clone()),
            ..Default::default()
        },
    )
    .await;
    let _release_on_panic = ReleaseStoreGate(gate.clone());
    let stream = engine
        .client
        .generate(request("blocked", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert!(health.snapshot().no_progress_since.is_some());
    tokio::time::sleep(timeout).await;
    assert_eq!(check_health(&engine).await, [false]);
    // A result tagged before this lifecycle transition cannot renew
    // the new generation, even though the same request still exists.
    health.begin_maintenance();
    health.mark_serving(Instant::now());
    gate.open();
    assert_eq!(tokens(&collect(stream).await), [1000]);
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_none());
    assert_eq!(
        tokens(&run(&engine.client, request("recovered", 3, budget(1))).await),
        [1000]
    );
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn queued_health_expires_despite_new_arrivals_and_live_rounds() {
    let timeout = Duration::from_millis(100);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            health: vec![health.clone()],
            l3_held_queries: true,
            ..Default::default()
        },
    )
    .await;
    let first = engine
        .client
        .generate(request("waiting", 65, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    let since = health.snapshot().no_progress_since.unwrap();
    let second = engine
        .client
        .generate(request("also-waiting", 65, budget(1)))
        .await
        .unwrap();
    admission_on_every_rank(&engine).await;
    tokio::time::sleep(timeout).await;
    admission_on_every_rank(&engine).await;
    let snapshot = health.snapshot();
    assert_eq!(snapshot.no_progress_since, Some(since));
    assert!(snapshot.last_loop_progress >= since + timeout);
    assert!(snapshot.last_business_success.is_none());
    assert_eq!(check_health(&engine).await, [false]);
    engine.ranks[0].storage_gate.open();
    assert_eq!(tokens(&collect(first).await), [1000]);
    assert_eq!(tokens(&collect(second).await), [1000]);
}

#[tokio::test(flavor = "multi_thread")]
async fn health_management_noops_preserve_the_original_busy_deadline() {
    let timeout = Duration::from_secs(1);
    for layout in [Layout::Single, Layout::Tp(2)] {
        for coordinated in [false, true] {
            let engine = start_ranks_with(
                layout,
                1,
                Tiers::L3,
                Setup {
                    health_timeout: Some(timeout),
                    l3_held_queries: true,
                    replica_memory_transitions: coordinated,
                    discard_memory_rank: Some(layout.sizes().0 - 1),
                    weight_load_refused: Some(|_| true),
                    ..Default::default()
                },
            )
            .await;
            let business = engine
                .client
                .generate(request("held-during-management", 65, budget(1)))
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(3), async {
                while engine.storage_queries() == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("business must wait on the held storage query");
            admission_on_every_rank(&engine).await;
            let before: Vec<_> = engine
                .ranks
                .iter()
                .map(|rank| rank.health.as_ref().unwrap().snapshot())
                .collect();
            let deadline = before
                .iter()
                .map(|snapshot| snapshot.no_progress_since.unwrap() + timeout)
                .max()
                .unwrap();
            let mut cases = vec![
                (
                    "already resumed",
                    resume(),
                    ("ResumeSchedulerReqOutput", true),
                ),
                (
                    "invalid pause",
                    pause("invalid"),
                    ("PauseSchedulerReqOutput", false),
                ),
                (
                    "reload without an id",
                    ControlRequest::ReloadForward(ReloadForwardReqInput {
                        rid: None,
                        http_worker_ipc: None,
                        mode: "wait".to_owned(),
                        modules: None,
                        id: None,
                        timeout_s: None,
                    }),
                    ("ReloadForwardReqOutput", false),
                ),
                (
                    "empty release",
                    memory_request(true, Some(&[]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ),
                (
                    "empty resume",
                    memory_request(false, None, None),
                    ("ResumeMemoryOccupationReqOutput", true),
                ),
                (
                    "resume unreleased weights",
                    memory_request(false, Some(&["weights"]), None),
                    ("ResumeMemoryOccupationReqOutput", false),
                ),
                (
                    "unknown memory region",
                    memory_request(true, Some(&["invalid"]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ),
                (
                    "refused weight preflight",
                    disk_load(),
                    ("UpdateWeightFromDiskReqOutput", false),
                ),
            ];
            if coordinated {
                cases.push((
                    "refused memory preflight",
                    memory_request(true, Some(&["weights"]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ));
            }
            for expired in [false, true] {
                if expired {
                    tokio::time::sleep_until((deadline + Duration::from_millis(20)).into()).await;
                    assert_eq!(check_health(&engine).await, [false]);
                }
                for (case, request, expected) in &cases {
                    assert_eq!(
                        control(&engine, request.clone()).await,
                        [*expected],
                        "{layout:?}, coordinated={coordinated}, {case}, expired={expired}"
                    );
                    admission_on_every_rank(&engine).await;
                    for (rank, (member, original)) in engine.ranks.iter().zip(&before).enumerate() {
                        let current = member.health.as_ref().unwrap().snapshot();
                        assert_eq!(
                            current.epoch, original.epoch,
                            "{layout:?}, coordinated={coordinated}, {case}, expired={expired}, rank={rank}: no transition occurred"
                        );
                        assert_eq!(
                            current.no_progress_since, original.no_progress_since,
                            "{layout:?}, coordinated={coordinated}, {case}, expired={expired}, rank={rank}: management cannot renew busy work"
                        );
                        assert!(current.last_business_success.is_none());
                        assert!(member.device_ops.lock().unwrap().is_empty());
                    }
                    if expired {
                        assert_eq!(check_health(&engine).await, [false]);
                    }
                }
            }
            for rank in &engine.ranks {
                rank.storage_gate.open();
            }
            assert_eq!(tokens(&collect(business).await), [1000]);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn health_progress_belongs_to_the_dp_rank_that_served_the_request() {
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
        .collect();
    let engine = start_ranks_with(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            health: health.clone(),
            ..Default::default()
        },
    )
    .await;
    let chunks = run(&engine.client, routed_prompt("local", &[3, 4], Some(0))).await;
    assert!(!tokens(&chunks).is_empty());
    admission_on_every_rank(&engine).await;
    assert!(health[0].snapshot().last_business_success.is_some());
    assert!(health[1].snapshot().last_business_success.is_none());
    assert!(engine.idle_forwards(1) > 0);
    control(&engine, pause("keep")).await;
    assert_eq!(check_health(&engine).await, [false; 2]);
    control(&engine, resume()).await;
    admission_on_every_rank(&engine).await;
    for h in &health {
        let state = h.snapshot();
        assert_eq!(state.lifecycle, HealthLifecycle::Serving);
        assert!(state.last_business_success.is_none());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_load_reports_preserve_resident_cache_capacity() {
    let engine = start_engine(0).await;
    let snapshots = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let snapshots = engine.client.fresh_loads(Duration::from_secs(3));
            if !snapshots.is_empty() {
                break snapshots;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].0, 0);
    assert_eq!(snapshots[0].1.kv_total_pages, 512);
    assert_eq!(snapshots[0].1.kv_used_pages, 0);

    run(&engine.client, request("cached", 32, budget(1))).await;
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let snapshots = engine.client.fresh_loads(Duration::from_millis(500));
    assert_eq!(snapshots.len(), 1, "idle reports keep capacity fresh");
    let load = snapshots[0].1;
    assert_eq!((load.num_running, load.num_waiting), (0, 0));
    assert_eq!(load.kv_active_pages, 0);
    assert_eq!(load.num_resident_tokens, Some(0));
    assert_eq!(load.num_waiting_uncached_tokens, Some(0));
    assert!(load.kv_used_pages > 0, "reclaimable prefixes stay resident");
    assert_eq!(load.kv_total_pages, 512);
}

async fn assert_pending_work_reported_before_forward_completion(
    engine: Engine,
    expected_pending_tokens: i64,
) {
    *engine.ranks[0].forward_gate.open.lock().unwrap() = false;
    let stream = engine
        .client
        .generate(request("cached-work", 33, budget(1)))
        .await
        .unwrap();
    let mut observed = Vec::new();
    let reported = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let snapshots = engine.client.fresh_loads(Duration::from_secs(3));
            let values: Vec<_> = snapshots
                .iter()
                .map(|(_, load)| {
                    (
                        load.num_running,
                        load.num_waiting,
                        load.num_waiting_uncached_tokens,
                    )
                })
                .collect();
            if observed.last() != Some(&values) {
                observed.push(values);
            }
            if let Some((_, load)) = snapshots
                .iter()
                .find(|(_, load)| load.num_waiting_uncached_tokens == Some(expected_pending_tokens))
            {
                break *load;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    engine.ranks[0].ack_gate.open();
    engine.ranks[0].forward_gate.open();
    assert_eq!(tokens(&collect(stream).await), [1000]);
    assert!(
        reported.is_ok(),
        "cached work was hidden until forward completion: {observed:?}"
    );
    let load = reported.unwrap();
    assert_eq!(
        (load.num_running, load.num_waiting),
        (0, 1),
        "running and waiting requests must be disjoint"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn device_cached_work_reaches_frontend_before_forward_completion() {
    let engine = start_engine(0).await;
    run(&engine.client, request("warm", 32, budget(1))).await;
    assert_pending_work_reported_before_forward_completion(engine, 1).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn shared_l2_cached_work_reaches_frontend_before_forward_completion() {
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::SharedL2,
        Setup {
            pool: Some(Arc::new(Mutex::new(FakePool {
                held: HashMap::from([("cached-work".to_owned(), 2)]),
                ..FakePool::default()
            }))),
            // Let the test observe the waiting request before the cache
            // acknowledgment triggers a report that shows it running.
            held_cache_acks: true,
            ..Setup::default()
        },
    )
    .await;
    assert_pending_work_reported_before_forward_completion(engine, 1).await;
}

// The enclosing test sets a deadline and opens its gates on timeout.
async fn wait_until(ready: impl Fn() -> bool) {
    while !ready() {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Hold the device at the first commit so new prompts arrive during the wait.
async fn start_shared_l2_forward(
    depth: usize,
    mut setup: Setup,
    first: TokenizedGenerateReqInput,
) -> (Engine, Arc<Mutex<FakePool>>, RequestStream) {
    let pool = setup.pool.get_or_insert_default().clone();
    let engine = start_ranks_with(Layout::Single, depth, Tiers::SharedL2, setup).await;
    let rank = &engine.ranks[0];
    *rank.forward_gate.open.lock().unwrap() = false;
    let stream = engine.client.generate(first).await.unwrap();
    tokio::time::timeout(
        Duration::from_secs(5),
        wait_until(|| rank.plans.lock().unwrap().len() > depth),
    )
    .await
    .expect("the device did not reach the first commit");
    (engine, pool, stream)
}

/// Submit a prompt and wait for the pool to pin its hit and hold the reply.
async fn submit_with_held_reply(
    engine: &Engine,
    pool: &Arc<Mutex<FakePool>>,
    gate: &Arc<Gate>,
    request: TokenizedGenerateReqInput,
    pages: usize,
) -> RequestStream {
    let Some(StrOrList::One(rid)) = &request.rid else {
        panic!("a single prompt must have an id");
    };
    {
        let mut pool = pool.lock().unwrap();
        pool.held.insert(rid.clone(), pages);
        pool.hold_next_reply = Some(gate.clone());
    }
    let stream = engine.client.generate(request).await.unwrap();
    wait_until(|| pool.lock().unwrap().hold_next_reply.is_none()).await;
    stream
}

fn reports_waiting_load(engine: &Engine, waiting_requests: i64, uncached_tokens: i64) -> bool {
    engine
        .client
        .fresh_loads(Duration::from_secs(3))
        .iter()
        .any(|(_, load)| {
            load.num_waiting == waiting_requests
                && load.num_waiting_uncached_tokens == Some(uncached_tokens)
        })
}

#[tokio::test(flavor = "multi_thread")]
async fn reports_waiting_tokens_when_grammar_or_embeddings_become_ready() {
    let mut constrained = request("grammar", 8, budget(6));
    constrained.sampling_params.regex = Some("a(b|x)".to_owned());
    let image = epd_request("img-0");
    for (tiers, next, expected) in [
        (Tiers::DeviceOnly, constrained.clone(), [0, 1, 8]),
        (Tiers::DeviceOnly, image.clone(), [1000, 1001, 1002]),
        (Tiers::SharedL2, constrained, [0, 1, 8]),
        (Tiers::SharedL2, image, [1000, 1001, 1002]),
    ] {
        let Some(StrOrList::One(rid)) = next.rid.clone() else {
            panic!("expected a single request")
        };
        let pool =
            matches!(tiers, Tiers::SharedL2).then(|| Arc::new(Mutex::new(FakePool::default())));
        let engine = start_ranks_with(
            Layout::Single,
            0,
            tiers,
            Setup {
                pool: pool.clone(),
                grammar: true,
                epd_receive_enabled: true,
                ..Setup::default()
            },
        )
        .await;
        let rank = &engine.ranks[0];
        *rank.forward_gate.open.lock().unwrap() = false;
        let mut first = request("first", 32, budget(1));
        first.input_ids = Some(vec![77; 32]);
        let first = engine.client.generate(first).await.unwrap();
        let observed = tokio::time::timeout(Duration::from_secs(5), async {
            wait_until(|| !rank.plans.lock().unwrap().is_empty()).await;
            let next = engine.client.generate(next).await.unwrap();
            // Measure the reporting delay from the moment the scheduler
            // queues the request, after grammar compilation or embedding transfer.
            let scheduler = rank.scheduler.lock().unwrap().clone().unwrap();
            wait_until(|| scheduler.lock().sizes().waiting != 0).await;
            let report = tokio::time::timeout(Duration::from_millis(500), async {
                wait_until(|| reports_waiting_load(&engine, 1, 8)).await;
                if let Some(pool) = &pool {
                    wait_until(|| {
                        pool.lock()
                            .unwrap()
                            .lookup_batches()
                            .flatten()
                            .any(|id| id == &rid)
                    })
                    .await;
                }
            })
            .await;
            (next, report)
        })
        .await;
        rank.forward_gate.open();
        let (next, report) = observed.expect("the next request never reached the scheduler");
        report.expect("waiting tokens were missing from the load report after 500 ms");
        assert_eq!(tokens(&collect(first).await), [1000]);
        assert_eq!(tokens(&collect(next).await), expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_forward_finishing_during_admission_skips_the_provisional_lookup() {
    let setup = Setup {
        finish_forward_on_admit: Some("next"),
        ..Setup::default()
    };
    let mut first = request("first", 32, budget(1));
    first.input_ids = Some(vec![77; 32]);
    let (engine, pool, first) = start_shared_l2_forward(0, setup, first).await;
    // Admitting next completes the forward before its lookup can be sent.
    let next = engine
        .client
        .generate(request("next", 49, budget(1)))
        .await
        .unwrap();
    assert_eq!(tokens(&collect(first).await), [1000]);
    assert_eq!(tokens(&collect(next).await), [1000]);
    flush_until_idle(&engine).await;
    let lookups = pool
        .lock()
        .unwrap()
        .lookup_batches()
        .filter(|rids| *rids == ["next"])
        .count();
    assert_eq!(lookups, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_provisional_hit_corrects_load_and_frees_the_slot_during_the_same_forward() {
    // Fill both in-flight positions without sharing a Device prefix with hit.
    let mut first = request("first", 1, budget(2));
    first.input_ids = Some(vec![99]);
    let (engine, pool, first) = start_shared_l2_forward(1, Setup::default(), first).await;
    let rank = &engine.ranks[0];
    let gate = Gate::closed();
    let observed = tokio::time::timeout(Duration::from_secs(5), async {
        let hit =
            submit_with_held_reply(&engine, &pool, &gate, request("hit", 49, budget(1)), 2).await;
        let mut cold = request("cold", 17, budget(1));
        cold.input_ids = Some(vec![77; 17]);
        let cold = engine.client.generate(cold).await.unwrap();
        let asked_about_cold = || {
            pool.lock()
                .unwrap()
                .lookup_batches()
                .any(|rids| rids == ["cold"])
        };
        wait_until(|| reports_waiting_load(&engine, 2, 49 + 17)).await;
        let occupied = !asked_about_cold();
        gate.open();
        wait_until(|| reports_waiting_load(&engine, 2, 49 - 32 + 17) && asked_about_cold()).await;
        (
            hit,
            cold,
            occupied,
            rank.plans.lock().unwrap().len(),
            *rank.commits.lock().unwrap(),
        )
    })
    .await;
    let log = pool.lock().unwrap().log.clone();
    let loads = engine.client.fresh_loads(Duration::from_secs(3));
    gate.open();
    rank.forward_gate.open();
    let (hit, cold, occupied, plans, commits) = observed
        .unwrap_or_else(|_| panic!("no load correction before completion: {log:?}, {loads:?}"));
    assert!(occupied);
    assert_eq!((plans, commits), (2, 0));
    assert_eq!(tokens(&collect(first).await), [1000, 1001]);
    for stream in [hit, cold] {
        assert_eq!(tokens(&collect(stream).await), [1000]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn retiring_a_late_provisional_reply_reports_a_device_hit_before_the_heartbeat() {
    let (engine, pool, warm) =
        start_shared_l2_forward(0, Setup::default(), request("warm", 32, budget(1))).await;
    let rank = &engine.ranks[0];
    let provisional = Gate::closed();
    let admission = Gate::closed();
    let observed = tokio::time::timeout(Duration::from_secs(5), async {
        let mut old = request("old", 17, budget(1));
        old.input_ids = Some(vec![77; 17]);
        let old = submit_with_held_reply(&engine, &pool, &provisional, old, 1).await;

        // Let warm populate Device. Pause old at admission so we can hold
        // its forward while its superseded lookup still occupies the slot.
        pool.lock().unwrap().hold_next_reply = Some(admission.clone());
        rank.forward_gate.open();
        wait_until(|| pool.lock().unwrap().hold_next_reply.is_none()).await;
        *rank.forward_gate.open.lock().unwrap() = false;
        admission.open();
        wait_until(|| rank.plans.lock().unwrap().len() >= 2).await;
        let next = engine
            .client
            .generate(request("next", 33, budget(1)))
            .await
            .unwrap();
        wait_until(|| reports_waiting_load(&engine, 1, 33)).await;
        // Freeing the slot lets next discover all 32 reusable tokens on
        // Device. No RPC or further input will trigger a load report.
        provisional.open();
        let corrected = tokio::time::timeout(
            Duration::from_millis(500),
            wait_until(|| reports_waiting_load(&engine, 1, 1)),
        )
        .await;
        (old, next, corrected)
    })
    .await;
    provisional.open();
    admission.open();
    rank.forward_gate.open();
    let (old, next, corrected) = observed.expect("no initial load while the lookup slot was busy");
    corrected.expect("the Device hit was not reported before the one-second heartbeat");
    for stream in [warm, old, next] {
        assert_eq!(tokens(&collect(stream).await), [1000]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_while_waiting_for_the_lookup_slot_skips_the_cancelled_prompt() {
    // A one-token prompt has no reusable prefix. In that case the only
    // candidate for the next lookup is the cancelled request.
    for next_len in [33, 1] {
        let mut first = request("first", 1, budget(1));
        first.input_ids = Some(vec![99]);
        let (engine, pool, first) = start_shared_l2_forward(0, Setup::default(), first).await;
        let rank = &engine.ranks[0];
        let gate = Gate::closed();
        let observed = tokio::time::timeout(Duration::from_secs(5), async {
            let held =
                submit_with_held_reply(&engine, &pool, &gate, request("held", 49, budget(1)), 1)
                    .await;
            let cancelled = engine
                .client
                .generate(request("cancelled", 17, budget(1)))
                .await
                .unwrap();
            assert!(engine.client.abort("cancelled").await.unwrap());
            let next = engine
                .client
                .generate(request("next", next_len, budget(1)))
                .await
                .unwrap();
            let waiting = 49 + 17 + next_len as i64;
            wait_until(|| reports_waiting_load(&engine, 3, waiting)).await;
            gate.open();
            wait_until(|| reports_waiting_load(&engine, 3, waiting - 16)).await;
            // Once the following lookup reaches the pool, every earlier
            // batch is observable, including an erroneous empty RPC.
            let probe = engine
                .client
                .generate(request("probe", 65, budget(1)))
                .await
                .unwrap();
            wait_until(|| {
                pool.lock()
                    .unwrap()
                    .lookup_batches()
                    .flatten()
                    .any(|rid| rid == "probe")
            })
            .await;
            let batches: Vec<_> = pool
                .lock()
                .unwrap()
                .lookup_batches()
                .map(<[_]>::to_vec)
                .collect();
            (held, cancelled, next, probe, batches)
        })
        .await;
        gate.open();
        rank.forward_gate.open();
        let (held, cancelled, next, probe, batches) = observed.expect("no subsequent lookup");
        if next_len == 1 {
            assert_eq!(batches, [["held"], ["probe"]]);
        } else {
            assert_eq!(batches, [["held"], ["next"], ["probe"]]);
        }
        assert_eq!(
            collect(cancelled)
                .await
                .last()
                .unwrap()
                .finish_reason
                .as_deref(),
            Some("abort")
        );
        for stream in [first, held, next, probe] {
            assert_eq!(tokens(&collect(stream).await), [1000]);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_abort_releases_a_provisional_hit_before_request_removal() {
    let mut first = request("first", 1, budget(1));
    first.input_ids = Some(vec![99]);
    let (engine, pool, first) = start_shared_l2_forward(0, Setup::default(), first).await;
    let rank = &engine.ranks[0];
    let gate = Gate::closed();
    let observed = tokio::time::timeout(Duration::from_secs(5), async {
        let cancelled = submit_with_held_reply(
            &engine,
            &pool,
            &gate,
            request("cancelled", 49, budget(1)),
            1,
        )
        .await;
        assert!(engine.client.abort("cancelled").await.unwrap());
        // The following request's load report shows that Control saw the
        // preceding abort while the cancelled request was still registered.
        let next = engine
            .client
            .generate(request("next", 17, budget(1)))
            .await
            .unwrap();
        wait_until(|| reports_waiting_load(&engine, 2, 49 + 17)).await;
        gate.open();
        wait_until(|| pool.lock().unwrap().log.contains(&PoolEvent::Released(1))).await;
        (cancelled, next, *rank.commits.lock().unwrap())
    })
    .await;
    gate.open();
    rank.forward_gate.open();
    let (cancelled, next, commits) = observed.expect("the cancelled lookup kept its ticket");
    assert_eq!(commits, 0);
    assert_eq!(
        collect(cancelled)
            .await
            .last()
            .unwrap()
            .finish_reason
            .as_deref(),
        Some("abort")
    );
    assert_eq!(tokens(&collect(first).await), [1000]);
    assert_eq!(tokens(&collect(next).await), [1000]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_provisional_hit_is_released_on_pd_failure_while_the_forward_still_runs() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    wire.lock()
        .unwrap()
        .rooms
        .entry(7)
        .or_default()
        .preallocated = Some(1);
    let setup = Setup {
        pd: Some(Pd {
            role: Role::Prefill,
            wire: wire.clone(),
        }),
        deferred_allocation: true,
        ..Setup::default()
    };
    let mut first = disaggregated("first", 7, 1, 1);
    first.input_ids = Some(vec![99]);
    let (engine, pool, first) = start_shared_l2_forward(0, setup, first).await;
    let rank = &engine.ranks[0];
    let gate = Gate::closed();
    let progress = tokio::time::timeout(Duration::from_secs(5), async {
        let old =
            submit_with_held_reply(&engine, &pool, &gate, disaggregated("failed", 8, 49, 1), 1)
                .await;
        wire.lock().unwrap().rooms.entry(8).or_default().fails = true;
        let aborted = collect(old).await;
        assert_eq!(
            aborted.last().unwrap().finish_reason.as_deref(),
            Some("abort")
        );
        gate.open();
        wait_until(|| pool.lock().unwrap().log.contains(&PoolEvent::Released(1))).await;
        assert_eq!(*rank.commits.lock().unwrap(), 0);
    })
    .await;
    gate.open();
    rank.forward_gate.open();
    progress.expect("a failed transfer's provisional hit must be retired");
    assert!(!pool.lock().unwrap().log.contains(&PoolEvent::Mapped(1)));
    let chunks = collect(first).await;
    assert_ne!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_provisional_lookup_cannot_delay_commit_or_replace_the_admission_hit() {
    let mut first = request("first", 32, budget(1));
    first.input_ids = Some(vec![77; 32]);
    let (engine, pool, first) = start_shared_l2_forward(0, Setup::default(), first).await;
    let rank = &engine.ranks[0];
    let gate = Gate::closed();
    let completed = tokio::time::timeout(Duration::from_secs(5), async {
        let next =
            submit_with_held_reply(&engine, &pool, &gate, request("next", 49, budget(1)), 1).await;
        // The first reply already pins one page. While it is on the wire
        // another rank publishes a second page. Let only admission see it.
        pool.lock().unwrap().held.insert("next".to_owned(), 2);
        rank.forward_gate.open();
        let outputs = (collect(first).await, collect(next).await);
        wait_until(|| {
            pool.lock().unwrap().log.iter().any(|event| {
                matches!(
                    event,
                    PoolEvent::Wrote {
                        blocks: 2,
                        commits: 1,
                        ..
                    }
                )
            })
        })
        .await;
        // Let local transfers drain, keeping the lookup reply on the wire.
        // The owner still holds its ticket when the local flush succeeds.
        flush_until_idle(&engine).await;
        assert!(!pool.lock().unwrap().log.contains(&PoolEvent::Released(1)));
        outputs
    })
    .await;
    rank.forward_gate.open();
    gate.open();
    let (first, next) = completed.expect("a provisional reply blocked commit or local cache flush");
    assert_eq!(tokens(&first), [1000]);
    assert_eq!(tokens(&next), [1000]);
    tokio::time::timeout(
        Duration::from_secs(5),
        wait_until(|| pool.lock().unwrap().log.contains(&PoolEvent::Released(1))),
    )
    .await
    .expect("late hit not released while idle");
    let pool = pool.lock().unwrap();
    assert!(pool.log.contains(&PoolEvent::Mapped(2)), "{:?}", pool.log);
    assert!(!pool.log.contains(&PoolEvent::Mapped(1)), "{:?}", pool.log);
    assert_eq!(
        pool.log
            .iter()
            .filter(|e| **e == PoolEvent::Released(1))
            .count(),
        1
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn uncached_work_reaches_frontend_before_forward_completion() {
    assert_pending_work_reported_before_forward_completion(start_engine(0).await, 33).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn reports_a_new_request_during_a_forward_without_dispatching_it() {
    // The owner keeps serving inputs even if its peers are ready.
    for layout in [Layout::Single, Layout::Tp(2)] {
        let engine = start_ranks(layout, 0, Tiers::DeviceOnly).await;
        *engine.ranks[0].forward_gate.open.lock().unwrap() = false;
        let first = engine
            .client
            .generate(request("in-flight", 33, budget(1)))
            .await
            .unwrap();
        let reports = |running, tokens| {
            engine
                .client
                .fresh_loads(Duration::from_secs(3))
                .iter()
                .any(|(_, load)| {
                    load.num_running == running
                        && load.num_waiting == 1
                        && load.num_waiting_uncached_tokens == Some(tokens)
                })
        };
        tokio::time::timeout(
            Duration::from_secs(2),
            wait_until(|| {
                reports(0, 33)
                    && engine
                        .ranks
                        .iter()
                        .all(|rank| !rank.plans.lock().unwrap().is_empty())
            }),
        )
        .await
        .expect("first forward or initial load report missing");
        let second = engine
            .client
            .generate(request("arrived-mid-forward", 17, budget(1)))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), wait_until(|| reports(1, 17)))
            .await
            .unwrap_or_else(|_| panic!("missing load while waiting for {layout:?}"));
        for rank in &engine.ranks {
            assert_eq!(rank.plans.lock().unwrap().len(), 1);
            assert_eq!(*rank.commits.lock().unwrap(), 0);
        }
        engine.ranks[0].forward_gate.open();
        assert_eq!(tokens(&collect(first).await), [1000]);
        assert_eq!(tokens(&collect(second).await), [1000]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_follower_completes_locally_in_order() {
    for layout in [Layout::Tp(2), Layout::Pp(2)] {
        let engine = start_ranks(layout, 0, Tiers::DeviceOnly).await;
        *engine.ranks[1].forward_gate.open.lock().unwrap() = false;
        let first = engine
            .client
            .generate(request("first", 33, budget(1)))
            .await
            .unwrap();
        // In PP the first stage can complete locally but still needs the
        // second stage's sampled tokens before publishing anything.
        tokio::time::timeout(
            Duration::from_secs(2),
            wait_until(|| {
                *engine.ranks[0].commits.lock().unwrap() > 0
                    && !engine.ranks[1].plans.lock().unwrap().is_empty()
            }),
        )
        .await
        .expect("owner waited on the follower before local completion");
        assert_eq!(*engine.ranks[1].commits.lock().unwrap(), 0);
        let second = engine
            .client
            .generate(request("second", 17, budget(2)))
            .await
            .unwrap();
        engine.ranks[1].forward_gate.open();
        assert_eq!(tokens(&collect(first).await), [1000]);
        assert_eq!(tokens(&collect(second).await), [1000, 1001]);
        engine.settle().await;
        for rank in &engine.ranks {
            let released: Vec<_> = rank
                .released
                .lock()
                .unwrap()
                .iter()
                .map(|(rid, _)| rid.clone())
                .collect();
            assert_eq!(released, ["first", "second"]);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_sent_after_pause_during_a_forward_waits_for_resume() {
    let engine = start_ranks(Layout::Tp(2), 0, Tiers::DeviceOnly).await;
    *engine.ranks[0].forward_gate.open.lock().unwrap() = false;
    let first = engine
        .client
        .generate(request("in-flight", 33, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if engine.ranks[0].plans.lock().unwrap().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("first forward was never dispatched");

    // Send the pause first. The next request must wait behind it even
    // if the frontend delivers the two messages in separate batches.
    let (pause_outcome, mut second) =
        tokio::join!(async { control(&engine, pause("keep")).await }, async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let second = engine
                .client
                .generate(request("after-pause", 17, budget(1)))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(30)).await;
            // The scheduler should still see only the first request.
            assert_eq!(engine.ranks[0].plans.lock().unwrap().len(), 1);
            assert!(
                engine
                    .client
                    .fresh_loads(Duration::from_secs(3))
                    .into_iter()
                    .all(|(_, load)| load.num_waiting_uncached_tokens != Some(17)),
                "the request after pause entered the waiting queue too early"
            );
            engine.ranks[0].forward_gate.open();
            second
        });
    assert_eq!(tokens(&collect(first).await), [1000]);
    assert_eq!(pause_outcome, [("PauseSchedulerReqOutput", true)]);

    assert!(
        tokio::time::timeout(Duration::from_millis(80), second.next())
            .await
            .is_err(),
        "request after pause must not run before resume"
    );
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    assert_eq!(tokens(&collect(second).await), [1000]);
}

#[test]
fn empty_batches_and_intermediate_commits_do_not_skip_rounds() {
    for (layout, depth) in [(Layout::Tp(2), 0), (Layout::Pp(2), 2)] {
        // The first result lands in round depth. The next round is empty
        // and drains both remaining pipeline forwards. Only the last one
        // may read "second". Its final token needs every remaining round.
        let mut script = vec![Vec::new(); 2 * (depth + 2)];
        script[0].push(add("first", 1, 33, 1));
        script[depth + 2].push(add("second", 100, 17, 2));
        let ranks = run_scripted(
            layout,
            depth,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![script],
            no_reaction,
        );
        assert_scripted_tokens(&ranks[0], "first", 1);
        assert_scripted_tokens(&ranks[0], "second", 2);
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(rank.released.len(), 2);
            assert_eq!(rank.released[0].0, "first");
            assert_eq!(rank.released[1].0, "second");
        }
    }
}

#[test]
fn a_failed_completion_surfaces_locally_and_does_not_strand_peers() {
    for layout in [Layout::Tp(2), Layout::Pp(2)] {
        for failed in [0, 1] {
            let setup = Setup {
                completion_failure_rank: Some(failed),
                ..Setup::default()
            };
            let script = vec![vec![add("request", 1, 33, 2)], vec![]];
            let ranks = run_scripted(
                layout,
                0,
                Tiers::DeviceOnly,
                setup,
                vec![script],
                no_reaction,
            );
            // run_scripted bounds every rank's exit. A peer may already
            // have committed before the failure closes the mesh.
            let error = ranks[failed].outcome.as_ref().unwrap_err();
            assert!(
                error.contains("injected completion failure"),
                "{layout:?} rank {failed}: {error}"
            );
            assert!(ranks[failed].outputs.is_empty());
            assert!(ranks[failed].released.is_empty());
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn eager_grammar_waits_for_prefill_before_reading_new_requests() {
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            grammar: true,
            ..Setup::default()
        },
    )
    .await;
    // Cache the grammar so compilation cannot delay the next request.
    let mut warmup_req = request("g-warmup", 8, budget(1));
    warmup_req.sampling_params.regex = Some("a(b|x)".to_owned());
    let warmup = engine.client.generate(warmup_req).await.unwrap();
    assert_eq!(tokens(&collect(warmup).await), [0]);
    let plans_before = engine.ranks[0].plans.lock().unwrap().len();
    let commits_before = *engine.ranks[0].commits.lock().unwrap();

    // With depth 1 the loop can plan decode while prefill is running.
    // Eager grammar needs the prefill result before decode can start.
    *engine.ranks[0].forward_gate.open.lock().unwrap() = false;

    let mut constrained_req = request("g-mid-plan", 8, budget(4));
    constrained_req.sampling_params.regex = Some("a(b|x)".to_owned());
    let constrained = engine.client.generate(constrained_req).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while engine.ranks[0].plans.lock().unwrap().len() == plans_before {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("constrained prefill never dispatched");
    // Give the next round time to start waiting for the prefill result.
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Reading the new request here would add 19 waiting tokens to the load
    // report before the loop has dispatched the decode it already planned.
    let probe = engine
        .client
        .generate(request("probe-mid-plan", 19, budget(3)))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    let probe_in_queue = engine
        .client
        .fresh_loads(Duration::from_secs(3))
        .into_iter()
        .any(|(_, load)| load.num_waiting_uncached_tokens == Some(19) || load.num_waiting >= 1);
    assert!(
        !probe_in_queue,
        "the scheduler queued a new request while waiting for the prefill result"
    );
    assert_eq!(
        engine.ranks[0].plans.lock().unwrap().len(),
        plans_before + 1,
        "decode started before the prefill result was ready"
    );
    assert_eq!(
        *engine.ranks[0].commits.lock().unwrap(),
        commits_before,
        "prefill committed before the gate opened"
    );

    engine.ranks[0].forward_gate.open();
    assert_eq!(tokens(&collect(constrained).await), [0, 1, 8]);
    assert_eq!(tokens(&collect(probe).await), [1000, 1001, 1002]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_generates_its_budget() {
    for depth in [0, 1] {
        let engine = start_engine(depth).await;
        let chunks = run(&engine.client, request("r1", 5, budget(3))).await;
        assert_eq!(tokens(&chunks), [1000, 1001, 1002], "depth {depth}");
        let last = chunks.last().unwrap();
        assert_eq!(last.finish_reason.as_deref(), Some("length"));
        assert_eq!((last.prompt_tokens, last.completion_tokens), (5, 3));
        // Release precedes the final output. The overlap schedule ran one
        // more decode before the finish committed.
        assert_eq!(
            engine.released(),
            [("r1".to_owned(), 3 + depth as i32)],
            "depth {depth}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_token_ends_a_request() {
    let engine = start_engine(1).await;
    let params = SamplingParams {
        stop_token_ids: Some(vec![1002]),
        ..budget(10)
    };
    let chunks = run(&engine.client, request("r1", 3, params)).await;
    assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("stop")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_prompt_is_prefilled_in_chunks() {
    let engine = start_engine(1).await;
    let chunks = run(
        &engine.client,
        request("long", MAX_SCHEDULED_TOKENS * 2 + 10, budget(2)),
    )
    .await;
    // The garbage tokens of the incomplete chunks never reach the client.
    assert_eq!(tokens(&chunks), [1000, 1001]);
}

#[tokio::test(flavor = "multi_thread")]
async fn delayed_long_prefill_completes_above_the_watermark() {
    for (layout, single_round) in [
        (Layout::Single, false),
        (Layout::Dp(2), false),
        (Layout::Dp(2), true),
    ] {
        for depth in [0, 1] {
            let engine = start_ranks_with(
                layout,
                depth,
                Tiers::DeviceOnly,
                Setup {
                    device_pages: Some(49),
                    prefill_delay: Some(PrefillDelay {
                        attempt_interval: 2,
                        any_interval: 4,
                        single_round,
                    }),
                    ..Setup::default()
                },
            )
            .await;
            // 720 prompt tokens + four output slots reserve 46 of 48 usable
            // pages on the first 256-token chunk. Later chunks must drain
            // through the actual local vote and (for DP) group collectives.
            let chunks = run(&engine.client, request("long", 720, budget(4))).await;
            assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003], "{chunks:?}");
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some("length")
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_requests_each_get_their_own_tokens() {
    let engine = start_engine(1).await;
    // Submit all before reading any, so they share forwards.
    let mut streams = Vec::new();
    for i in 0..8 {
        let request = request(&format!("r{i}"), 4 + i, budget(2 + i as i64));
        streams.push(engine.client.generate(request).await.unwrap());
    }
    for (i, stream) in streams.into_iter().enumerate() {
        let expected: Vec<i32> = (1000..1000 + 2 + i as i32).collect();
        assert_eq!(tokens(&collect(stream).await), expected, "r{i}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_invalid_request_finishes_with_an_abort() {
    let engine = start_engine(1).await;
    let params = SamplingParams {
        top_p: 0.0,
        ..budget(3)
    };
    let chunks = run(&engine.client, request("bad", 3, params)).await;
    assert!(tokens(&chunks).is_empty());
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_a_stream_aborts_the_request() {
    let engine = start_engine(1).await;
    let mut stream = engine
        .client
        .generate(request("r1", 3, budget(100_000)))
        .await
        .unwrap();
    let first = tokio::time::timeout(Duration::from_secs(10), stream.next())
        .await
        .unwrap();
    assert!(first.unwrap().is_ok());
    drop(stream);
    // The engine finishes the request at its next commit and releases it,
    // long before its budget runs out.
    for _ in 0..200 {
        if let [(rid, generated)] = engine.released().as_slice() {
            assert_eq!(rid, "r1");
            assert!(
                *generated < 100,
                "generated {generated} tokens after the abort"
            );
            // Cancellation produces no final output for the dropped stream,
            // but the frontend must still learn that the engine is idle.
            if engine.client.loads().iter().all(|load| {
                load.num_running == 0
                    && load.num_waiting == 0
                    && load.num_resident_tokens == Some(0)
                    && load.num_waiting_uncached_tokens == Some(0)
            }) {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the aborted request was not released and reported idle");
}

/// Submit every request, then read each stream to its end.
async fn run_all(
    client: &EngineClient,
    requests: Vec<TokenizedGenerateReqInput>,
) -> Vec<Vec<OutputChunk>> {
    let mut streams = Vec::new();
    for request in requests {
        streams.push(client.generate(request).await.unwrap());
    }
    let mut results = Vec::new();
    for stream in streams {
        results.push(collect(stream).await);
    }
    results
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_logprobs_and_alternatives_reach_the_frontend() {
    for (layout, depth) in [
        (Layout::Single, 0),
        (Layout::Single, 1),
        (Layout::Tp(2), 1),
        (Layout::Dp(2), 1),
    ] {
        let engine = start_ranks_with(
            layout,
            depth,
            Tiers::DeviceOnly,
            Setup {
                logprobs: true,
                ..Setup::default()
            },
        )
        .await;
        // A prompt over three chunks, scored from position 100 on, its one
        // sampled token with two alternatives.
        let prompt_len = MAX_SCHEDULED_TOKENS * 2 + 88;
        let scored = |rid: &str, top_logprobs_num: i64| TokenizedGenerateReqInput {
            return_logprob: true,
            logprob_start_len: 100,
            top_logprobs_num,
            ..request(rid, prompt_len, budget(1))
        };
        // The default start: the last position, no prompt rows to compute.
        let sampled = TokenizedGenerateReqInput {
            return_logprob: true,
            ..request("sampled", 5, budget(3))
        };
        let results = run_all(
            &engine.client,
            vec![scored("scored", 2), sampled, scored("again", 0)],
        )
        .await;

        let chunks = &results[0];
        let with_prompt: Vec<_> = chunks
            .iter()
            .filter(|chunk| chunk.input_token_logprobs.is_some())
            .collect();
        assert_eq!(
            with_prompt.len(),
            1,
            "{layout:?} depth {depth}: shipped once"
        );
        let (values, ids) = with_prompt[0].input_token_logprobs.clone().unwrap();
        let expected: Vec<Option<f64>> = std::iter::once(None)
            .chain((100..prompt_len as i64 - 1).map(|p| Some(fake_prompt_logprob(p))))
            .collect();
        assert_eq!(values, expected);
        assert_eq!(ids, (101..=prompt_len as i32).collect::<Vec<_>>());
        let (top_values, top_ids) = with_prompt[0].input_top_logprobs.clone().unwrap();
        assert_eq!((top_values[0].clone(), top_ids[0].clone()), (None, None));
        assert_eq!(
            (top_values[1].clone(), top_ids[1].clone()),
            (Some(vec![-10.1, -11.1]), Some(vec![102, 901]))
        );
        let last = chunks.last().unwrap();
        assert_eq!(last.output_ids, [1000]);
        assert_eq!(last.output_token_logprobs, [-1.0]);
        assert_eq!(
            last.output_top_logprobs,
            Some((vec![vec![-1.0, -2.0]], vec![vec![1000, 901]]))
        );
        let finish = last.finish_details.as_ref().unwrap();
        assert_eq!(finish.0[0], ("type".to_owned(), "length".into()));

        // The default start ships `(None, last token)` and computes nothing.
        let chunks = &results[1];
        assert_eq!(tokens(chunks), [1000, 1001, 1002]);
        let (values, ids) = chunks
            .iter()
            .find_map(|chunk| chunk.input_token_logprobs.clone())
            .unwrap();
        assert_eq!((values, ids), (vec![None], vec![5]));
        assert!(chunks
            .iter()
            .all(|chunk| chunk.output_top_logprobs.is_none()));
        let logprobs: Vec<f64> = chunks
            .iter()
            .flat_map(|chunk| chunk.output_token_logprobs.clone())
            .collect();
        assert_eq!(logprobs, [-1.0, -1.001, -1.002]);

        // The prefix cache serves at most the positions before the start.
        let again = &results[2];
        let (values, _) = again
            .iter()
            .find_map(|chunk| chunk.input_token_logprobs.clone())
            .unwrap();
        assert_eq!(values, expected);
        let cached = again.last().unwrap().cached_tokens;
        assert!(
            cached <= 100,
            "{layout:?} depth {depth}: {cached} cached tokens"
        );
        drop(engine);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_logprobs_reach_the_frontend_from_the_last_stage() {
    let engine = start_ranks_with(
        Layout::Pp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            logprobs: true,
            ..Setup::default()
        },
    )
    .await;
    // A prompt over three chunks, scored from position 100 on.
    let prompt_len = MAX_SCHEDULED_TOKENS * 2 + 88;
    let results = run_all(
        &engine.client,
        vec![TokenizedGenerateReqInput {
            return_logprob: true,
            logprob_start_len: 100,
            ..request("scored", prompt_len, budget(2))
        }],
    )
    .await;
    let chunks = &results[0];
    assert_eq!(tokens(chunks), [1000, 1001]);
    let (values, ids) = chunks
        .iter()
        .find_map(|chunk| chunk.input_token_logprobs.clone())
        .unwrap();
    let expected: Vec<Option<f64>> = std::iter::once(None)
        .chain((100..prompt_len as i64 - 1).map(|p| Some(fake_prompt_logprob(p))))
        .collect();
    assert_eq!(values, expected);
    assert_eq!(ids, (101..=prompt_len as i32).collect::<Vec<_>>());
}

#[tokio::test(flavor = "multi_thread")]
async fn token_histories_are_seeded_where_the_row_lost_them() {
    for lookback in [None, Some(0), Some(3)] {
        for depth in [0, 1] {
            let engine = start_ranks_with(
                Layout::Single,
                depth,
                Tiers::DeviceOnly,
                Setup {
                    request_token_history: true,
                    request_token_history_lookback: lookback,
                    ..Setup::default()
                },
            )
            .await;
            // A fresh request starts its row at position 0, and its decodes
            // keep extending it: nothing to seed.
            run(&engine.client, request("first", 40, budget(3))).await;
            assert!(engine.ranks[0].history.lock().unwrap().is_empty());
            // The same prompt again hits the prefix cache: its prefill starts
            // past position 0, so it seeds the cached prefix.
            run(&engine.client, request("second", 40, budget(3))).await;
            let seeds = engine.ranks[0].history.lock().unwrap().clone();
            assert_eq!(seeds.len(), 1, "depth {depth}: {seeds:?}");
            let start = lookback.map_or(0, |n| 32_usize.saturating_sub(n));
            assert_eq!(seeds[0].1, (start as i32 + 1..33).collect::<Vec<i32>>());
            drop(engine);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn retracted_requests_resume_where_they_stopped() {
    // Also on mirrored ranks, the second of which acknowledges every cache
    // op three polls after the first, and with a Host tier written back to.
    for tiers in [
        Tiers::ForcedRetraction,
        Tiers::HostL2WriteBackForcedRetraction,
    ] {
        let write_back = matches!(tiers, Tiers::HostL2WriteBackForcedRetraction);
        for layout in [Layout::Single, Layout::Tp(2), Layout::TpKvp(2, 2)] {
            for depth in [0, 1] {
                let engine = start_ranks_with(
                    layout,
                    depth,
                    tiers,
                    Setup {
                        cache_ack_polls: Some(|rank| 3 * rank),
                        ..Setup::default()
                    },
                )
                .await;
                let case = format!("{layout:?} at depth {depth}, write-back {write_back}");
                // Under write-back, finished prompts of 2 full pages and a
                // tail each first fill the Device's 64 blocks with cache (the
                // last one evicts the first), so the restores below evict
                // some of it.
                let warm_prompts = if write_back { 22 } else { 0 };
                let warm: Vec<_> = (1..=warm_prompts)
                    .map(|k| TokenizedGenerateReqInput {
                        input_ids: Some((1000 * k + 1..=1000 * k + 40).collect()),
                        ..request(&format!("w{k}"), 1, budget(1))
                    })
                    .collect();
                for prompt in &warm {
                    let chunks = run(&engine.client, prompt.clone()).await;
                    assert_eq!(tokens(&chunks), [1000], "{case}");
                }
                let requests = (0..4)
                    .map(|i| request(&format!("r{i}"), 20 + i, budget(12 + i as i64)))
                    .collect();
                let results = run_all(&engine.client, requests).await;
                for (i, chunks) in results.iter().enumerate() {
                    let expected: Vec<i32> = (1000..1012 + i as i32).collect();
                    assert_eq!(tokens(chunks), expected, "r{i} on {case}");
                }
                let stores = engine.cache_ops(CacheOpKind::SnapshotStore);
                assert!(stores > 0, "nothing was retracted on {case}");
                assert_eq!(
                    engine.cache_ops(CacheOpKind::SnapshotRestore),
                    stores,
                    "{case}"
                );
                if !write_back {
                    continue;
                }
                engine.settle().await;
                // Under write-back a plan's WriteBack ops are one per image it
                // stores to the Host and at most one for the cache it evicts:
                // more of them than SnapshotStore ops write back evicted
                // cache. Some plan restores and writes back what it evicted,
                // on every rank.
                for (rank, member) in engine.ranks.iter().enumerate() {
                    let plans = member.plans.lock().unwrap();
                    assert!(
                        plans.iter().any(|(_, _, ops)| {
                            let count = |kind| ops.iter().filter(|op| op.kind == kind).count();
                            count(CacheOpKind::SnapshotRestore) > 0
                                && count(CacheOpKind::WriteBack) > count(CacheOpKind::SnapshotStore)
                        }),
                        "rank {rank}, {case}: no restore wrote back what it evicted"
                    );
                }
                // What the restores evicted is on the Host: every warm prompt
                // sent again hits its 2 full pages, on the Device or loaded
                // back. Each one waits for the acknowledgments of the cache
                // ops before it, so nothing it hits is still in flight.
                let mut cached = Vec::new();
                for prompt in warm {
                    let dispatched = engine.ranks[0]
                        .plans
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|(_, _, ops)| ops.len())
                        .sum::<usize>();
                    for _ in 0..500 {
                        if engine
                            .ranks
                            .iter()
                            .all(|rank| rank.acknowledged.lock().unwrap().len() == dispatched)
                        {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    let chunks = run(&engine.client, prompt).await;
                    assert_eq!(tokens(&chunks), [1000], "{case}");
                    cached.push(chunks.last().unwrap().cached_tokens);
                }
                assert!(cached.iter().all(|&hit| hit == 32), "{case}: {cached:?}");
                assert!(engine.cache_ops(CacheOpKind::LoadBack) >= 1, "{case}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn written_back_prefixes_are_acknowledged() {
    // Also on KV-sharded attention-TP ranks, the second of which
    // acknowledges three polls after the first.
    for layout in [Layout::Single, Layout::TpKvp(2, 2)] {
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::HostL2,
            Setup {
                cache_ack_polls: Some(|rank| 3 * rank),
                ..Setup::default()
            },
        )
        .await;
        let shared: Vec<i32> = (1..=64).collect();
        let requests = (0..3)
            .map(|i| TokenizedGenerateReqInput {
                input_ids: Some(shared.iter().copied().chain([100 + i]).collect()),
                ..request(&format!("r{i}"), 1, budget(4))
            })
            .collect();
        for chunks in run_all(&engine.client, requests).await {
            assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003], "{layout:?}");
        }
        assert!(engine.cache_ops(CacheOpKind::WriteBack) > 0, "{layout:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fused_engine_writes_back_what_it_evicts_and_loads_it_back() {
    // The prefill engine's case on a fused engine, which decodes its prompts:
    // publishing a prompt's end at its first decode, a decode page once full
    // and the rest at the finish stores nothing to the Host; what an
    // admission evicts is written back in the round that evicts it. Also on
    // mirrored ranks, acknowledging at the next poll or the odd ones three
    // polls late.
    let odd_ranks_three_polls_late: fn(usize) -> usize = |rank| 3 * (rank % 2);
    for (layout, cache_ack_polls) in [
        (Layout::Single, None),
        (Layout::Tp(2), None),
        (Layout::Tp(2), Some(odd_ranks_three_polls_late)),
        (Layout::TpKvp(2, 2), None),
        (Layout::TpKvp(2, 2), Some(odd_ranks_three_polls_late)),
    ] {
        for depth in [0, 1] {
            let engine = start_ranks_with(
                layout,
                depth,
                Tiers::HostL2WriteBack,
                Setup {
                    cache_ack_polls,
                    ..Setup::default()
                },
            )
            .await;
            let case = format!(
                "{layout:?} at depth {depth}, delayed {}",
                cache_ack_polls.is_some()
            );
            // Three 3000-token prompts, 187 full pages and an 8-token tail
            // each, on 512 Device pages; each decodes 24 tokens, filling
            // its tail's page. The third one's admission evicts the first
            // one's last pages. Then the first one is sent again.
            let mut cached = Vec::new();
            for (rid, first) in [("a", 0), ("b", 10_000), ("c", 20_000), ("a-again", 0)] {
                if rid == "c" {
                    // Caching the first two stored nothing to the Host.
                    assert_eq!(engine.cache_ops(CacheOpKind::WriteBack), 0, "{case}");
                }
                let chunks = run(
                    &engine.client,
                    TokenizedGenerateReqInput {
                        input_ids: Some((first + 1..=first + 3000).collect()),
                        ..request(rid, 1, budget(24))
                    },
                )
                .await;
                assert_eq!(
                    tokens(&chunks),
                    (1000..1024).collect::<Vec<i32>>(),
                    "{rid} on {case}"
                );
                cached.push(chunks.last().unwrap().cached_tokens);
            }
            engine.settle().await;
            // Every rank ran the same plans and acknowledged each of their
            // cache ops once.
            let plans = engine.ranks[0].plans.lock().unwrap().clone();
            let mut dispatched: Vec<u32> = plans
                .iter()
                .flat_map(|(_, _, ops)| ops)
                .map(|op| op.op_id)
                .collect();
            dispatched.sort_unstable();
            for _ in 0..500 {
                if engine
                    .ranks
                    .iter()
                    .all(|rank| rank.acknowledged.lock().unwrap().len() == dispatched.len())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            for (rank, member) in engine.ranks.iter().enumerate() {
                assert_eq!(*member.plans.lock().unwrap(), plans, "rank {rank}, {case}");
                let mut op_ids: Vec<u32> = member
                    .acknowledged
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|&(_, _, op_id)| op_id)
                    .collect();
                op_ids.sort_unstable();
                assert_eq!(op_ids, dispatched, "rank {rank}, {case}");
            }
            // The eviction's write-backs were acknowledged: the first
            // prompt hits all its full pages again, loading the
            // written-back ones from the Host.
            assert!(engine.cache_ops(CacheOpKind::WriteBack) > 0, "{case}");
            assert_eq!(engine.cache_ops(CacheOpKind::LoadBack), 1, "{case}");
            assert_eq!(cached, [0, 0, 0, 187 * 16], "{case}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_while_a_write_back_or_restore_is_in_flight_ends_cleanly() {
    // The devices acknowledge nothing until the test opens their gates; then
    // the odd ranks of a mirrored replica acknowledge three polls late.
    let held = Setup {
        cache_ack_polls: Some(|rank| 3 * (rank % 2)),
        held_cache_acks: true,
        ..Setup::default()
    };
    for layout in [Layout::Single, Layout::Tp(2), Layout::TpKvp(2, 2)] {
        // A prompt aborted while the write-back of what its admission evicted
        // is in flight: the write-back still lands, and the evicted prompt
        // sent again loads it back.
        let engine = start_ranks_with(layout, 1, Tiers::HostL2WriteBack, held.clone()).await;
        let prompt = |rid: &str, first: i32, max_new_tokens: i64| TokenizedGenerateReqInput {
            input_ids: Some((first + 1..=first + 3000).collect()),
            ..request(rid, 1, budget(max_new_tokens))
        };
        for (rid, first) in [("a", 0), ("b", 10_000)] {
            let chunks = run(&engine.client, prompt(rid, first, 8)).await;
            assert_eq!(
                tokens(&chunks),
                (1000..1008).collect::<Vec<i32>>(),
                "{rid} on {layout:?}"
            );
        }
        // The third prompt's admission evicts the first one's last pages; it
        // decodes long enough to be aborted while it runs.
        let doomed = engine
            .client
            .generate(prompt("c", 20_000, 1000))
            .await
            .unwrap();
        for _ in 0..5000 {
            if engine.cache_ops(CacheOpKind::WriteBack) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(engine.cache_ops(CacheOpKind::WriteBack) > 0, "{layout:?}");
        // The engine streams nothing more for a client's own abort. Every
        // rank releases the prompt before its budget runs out, with its
        // write-back still unacknowledged.
        assert!(engine.client.abort("c").await.unwrap());
        drop(doomed);
        for _ in 0..500 {
            if (0..engine.ranks.len()).all(|rank| engine.released_on(rank).len() == 3) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        for (rank, member) in engine.ranks.iter().enumerate() {
            let released = engine.released_on(rank);
            assert_eq!(released.len(), 3, "rank {rank} on {layout:?}");
            let (rid, generated) = &released[2];
            assert_eq!(rid, "c", "rank {rank} on {layout:?}");
            assert!(
                *generated < 1000,
                "rank {rank} on {layout:?}: generated {generated} tokens after the abort"
            );
            assert!(member.acknowledged.lock().unwrap().is_empty(), "{layout:?}");
            member.ack_gate.open();
        }
        let written_back = engine.cache_ops(CacheOpKind::WriteBack);
        for _ in 0..500 {
            if engine
                .ranks
                .iter()
                .all(|rank| rank.acknowledged.lock().unwrap().len() == written_back)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let chunks = run(&engine.client, prompt("a-again", 0, 8)).await;
        assert_eq!(
            tokens(&chunks),
            (1000..1008).collect::<Vec<i32>>(),
            "{layout:?}"
        );
        assert!(engine.cache_ops(CacheOpKind::LoadBack) >= 1, "{layout:?}");
        assert_eq!(chunks.last().unwrap().cached_tokens, 187 * 16, "{layout:?}");
        engine.settle().await;
        assert_eq!(engine.released_on(0).len(), 4, "{layout:?}");
        for rank in 1..engine.ranks.len() {
            assert_eq!(
                engine.released_on(rank),
                engine.released_on(0),
                "{layout:?}"
            );
        }
        drop(engine);

        // A request retracted while its image is in flight, so its restore
        // cannot have run, is aborted. The engine ends a client's abort at the
        // request's next forward: once its image lands it is restored, ends
        // short of its budget and is released once, on every rank, and the
        // requests after it run to the end.
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::HostL2WriteBackForcedRetraction,
            Setup {
                // Leave decode rounds between forced images so the requests
                // after the abort can make forward progress too.
                debug_force_retraction_interval: Some(5),
                ..held.clone()
            },
        )
        .await;
        let doomed = engine
            .client
            .generate(request("r0", 20, budget(40)))
            .await
            .unwrap();
        for _ in 0..5000 {
            if engine.cache_ops(CacheOpKind::SnapshotStore) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(
            engine.cache_ops(CacheOpKind::SnapshotStore) > 0,
            "{layout:?}"
        );
        assert!(engine.client.abort("r0").await.unwrap());
        drop(doomed);
        // A control request acts after the messages that arrived before it:
        // its reply means the engine took the abort.
        let paused = ControlRequest::IsSchedulerPaused(IsSchedulerPausedReqInput {
            rid: None,
            http_worker_ipc: None,
        });
        assert_eq!(
            control(&engine, paused).await,
            [("IsSchedulerPausedReqOutput", false)],
            "{layout:?}"
        );
        for rank in &engine.ranks {
            assert!(rank.acknowledged.lock().unwrap().is_empty(), "{layout:?}");
            rank.ack_gate.open();
        }
        let requests = (1..3)
            .map(|i| request(&format!("r{i}"), 20 + i, budget(12)))
            .collect();
        for (i, chunks) in run_all(&engine.client, requests).await.iter().enumerate() {
            assert_eq!(
                tokens(chunks),
                (1000..1012).collect::<Vec<i32>>(),
                "r{} on {layout:?}",
                i + 1
            );
        }
        engine.settle().await;
        // Every rank ran the same plans and acknowledged each of their cache
        // ops once, the aborted request's image included.
        let plans = engine.ranks[0].plans.lock().unwrap().clone();
        let mut dispatched: Vec<u32> = plans
            .iter()
            .flat_map(|(_, _, ops)| ops)
            .map(|op| op.op_id)
            .collect();
        dispatched.sort_unstable();
        for _ in 0..500 {
            if engine
                .ranks
                .iter()
                .all(|rank| rank.acknowledged.lock().unwrap().len() == dispatched.len())
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        for (rank, member) in engine.ranks.iter().enumerate() {
            assert_eq!(
                *member.plans.lock().unwrap(),
                plans,
                "rank {rank} on {layout:?}"
            );
            let mut op_ids: Vec<u32> = member
                .acknowledged
                .lock()
                .unwrap()
                .iter()
                .map(|&(_, _, op_id)| op_id)
                .collect();
            op_ids.sort_unstable();
            assert_eq!(op_ids, dispatched, "rank {rank} on {layout:?}");
            let released = engine.released_on(rank);
            assert_eq!(
                released
                    .iter()
                    .map(|(rid, _)| rid.as_str())
                    .collect::<Vec<_>>(),
                ["r0", "r1", "r2"],
                "rank {rank} on {layout:?}"
            );
            let (_, generated) = &released[0];
            assert!(
                *generated < 40,
                "rank {rank} on {layout:?}: generated {generated} tokens after the abort"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_l3_get_admits_the_prefix_every_owner_landed() {
    // The store holds the whole 4-page prefix; rank 0 lands every page of
    // the get, rank 1 only the first 2: the owners agree on 2 pages, and
    // both load back the same rows.
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_landed_keys: Some(|rank| if rank == 0 { 4 } else { 2 }),
            ..Setup::default()
        },
    )
    .await;
    let prompt: Vec<i32> = (1..=65).collect();
    let chunks = run_all(
        &engine.client,
        vec![TokenizedGenerateReqInput {
            input_ids: Some(prompt),
            ..request("r0", 1, budget(4))
        }],
    )
    .await;
    assert_eq!(tokens(&chunks[0]), [1000, 1001, 1002, 1003]);
    assert_eq!(chunks[0].last().unwrap().cached_tokens, 32);
    assert_eq!(engine.storage_queries(), 1);
    assert_eq!(engine.storage_gets(), 1);
    assert!(engine.cache_ops(CacheOpKind::LoadBack) > 0);
    engine.settle().await;
    assert_eq!(engine.released_on(1), engine.released_on(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_while_storage_prepares_finishes_the_request() {
    // The store holds its queries; the client gives up while the request
    // still waits on its storage query. Every rank finishes it at the next
    // round's head and releases it without a forward.
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_held_queries: true,
            ..Setup::default()
        },
    )
    .await;
    let prompt: Vec<i32> = (1..=65).collect();
    let stream = engine
        .client
        .generate(TokenizedGenerateReqInput {
            input_ids: Some(prompt),
            ..request("r0", 1, budget(4))
        })
        .await
        .unwrap();
    // The query went out, so the request waits in storage preparation.
    while engine.storage_queries() == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The engine streams nothing more for a client's own abort.
    assert!(engine.client.abort("r0").await.unwrap());
    drop(stream);
    for _ in 0..500 {
        if engine.released_on(0).len() == 1 && engine.released_on(1).len() == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(engine.released_on(0), [("r0".to_owned(), 0)]);
    assert_eq!(engine.released_on(1), engine.released_on(0));
    assert_eq!(engine.storage_gets(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn tensor_parallel_ranks_mirror_one_scheduler() {
    // The follower acknowledges each cache op three polls after the first
    // member, so for a while the members hold different acknowledgments.
    // Also with the KV cache sharded over the members, and with a Host tier
    // the images are also written back to.
    for layout in [Layout::Tp(2), Layout::TpKvp(2, 2)] {
        for tiers in [
            Tiers::ForcedRetraction,
            Tiers::HostL2WriteBackForcedRetraction,
        ] {
            for depth in [0, 1] {
                let engine = start_ranks_with(
                    layout,
                    depth,
                    tiers,
                    Setup {
                        cache_ack_polls: Some(|rank| 3 * rank),
                        ..Setup::default()
                    },
                )
                .await;
                let case = format!(
                    "{layout:?} at depth {depth}, write-back {}",
                    matches!(tiers, Tiers::HostL2WriteBackForcedRetraction)
                );
                let requests = (0..4)
                    .map(|i| request(&format!("r{i}"), 20 + i, budget(8 + i as i64)))
                    .collect();
                let results = run_all(&engine.client, requests).await;
                for (i, chunks) in results.iter().enumerate() {
                    let expected: Vec<i32> = (1000..1008 + i as i32).collect();
                    assert_eq!(tokens(chunks), expected, "r{i} on {case}");
                }
                // The follower admitted, scheduled and released the same
                // requests, and agreed on every cache acknowledgment with the
                // first member.
                engine.settle().await;
                assert_eq!(engine.released_on(1), engine.released_on(0), "{case}");
                assert_eq!(engine.released_on(0).len(), 4, "{case}");
                let stores = engine.cache_ops(CacheOpKind::SnapshotStore);
                assert!(stores > 0, "{case}");
                assert_eq!(
                    engine.cache_ops(CacheOpKind::SnapshotRestore),
                    stores,
                    "{case}"
                );
                let plans = engine.ranks[0].plans.lock().unwrap().clone();
                assert_eq!(*engine.ranks[1].plans.lock().unwrap(), plans, "{case}");
                // Each member acknowledged every op once, the follower at
                // least three polls after the first member.
                let mut dispatched: Vec<u32> = plans
                    .iter()
                    .flat_map(|(_, _, ops)| ops)
                    .map(|op| op.op_id)
                    .collect();
                dispatched.sort_unstable();
                let [first, follower] = [0, 1].map(|rank| {
                    let mut acknowledged = engine.ranks[rank].acknowledged.lock().unwrap().clone();
                    acknowledged.sort_by_key(|&(_, _, op_id)| op_id);
                    acknowledged
                });
                let op_ids: Vec<u32> = first.iter().map(|&(_, _, op_id)| op_id).collect();
                assert_eq!(op_ids, dispatched, "{case}");
                assert_eq!(follower.len(), first.len(), "{case}");
                for (&(early, kind, op_id), &(late, follower_kind, follower_op_id)) in
                    first.iter().zip(&follower)
                {
                    assert_eq!((follower_kind, follower_op_id), (kind, op_id), "{case}");
                    assert!(
                        late >= early + 3,
                        "op {op_id} on {case}: polls {early} and {late}"
                    );
                }
                // A restored request forwards again only from the poll that
                // brought the follower a restore's acknowledgment: in order,
                // the k-th request to resume does so no earlier than the k-th
                // such poll. A forced retraction can take a restored request
                // back before it forwards, so fewer requests may resume than
                // were restored; at depth 1 that happens often, and the check
                // is looser there. A prefill runs alone outside mixed mode, so
                // a decoding request also sits out the plan that prefills a
                // later prompt: it resumes only where a plan decoded others
                // since its last forward. Every prompt here prefills in one
                // forward, so a plan that forwards a request again decodes.
                let mut restored: Vec<usize> = follower
                    .iter()
                    .filter(|(_, kind, _)| *kind == CacheEventKind::RestoreDone)
                    .map(|&(poll, _, _)| poll)
                    .collect();
                restored.sort_unstable();
                let mut last_forward: HashMap<&str, usize> = HashMap::new();
                let mut decoded = Vec::with_capacity(plans.len());
                let mut resumed = Vec::new();
                for (index, (polls, rids, _)) in plans.iter().enumerate() {
                    decoded.push(
                        rids.iter()
                            .any(|rid| last_forward.contains_key(rid.as_str())),
                    );
                    for rid in rids {
                        // A plan decoded others since the request's last
                        // forward.
                        let returned = last_forward
                            .insert(rid, index)
                            .is_some_and(|last| decoded[last + 1..index].contains(&true));
                        if returned {
                            resumed.push(*polls);
                        }
                    }
                }
                assert!(!resumed.is_empty(), "{case}");
                assert!(resumed.len() <= restored.len(), "{case}");
                for (resumed, restored) in resumed.iter().zip(&restored) {
                    assert!(
                        resumed >= restored,
                        "{case}: resumed at poll {resumed}, restored at poll {restored}"
                    );
                }
            }
        }
    }
}

/// A request whose image an encode worker embeds (EPD).
fn epd_request(rid: &str) -> TokenizedGenerateReqInput {
    epd_request_with_items(rid, 1)
}

/// An EPD request with `items` images, each with its own encode room and two
/// tokens of the prompt.
fn epd_request_with_items(rid: &str, items: usize) -> TokenizedGenerateReqInput {
    epd_request_with_rows(rid, items, 2)
}

fn epd_request_with_rows(
    rid: &str,
    items: usize,
    rows_per_item: usize,
) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        multimodal_inputs: Some(MultimodalInputs {
            mm_items: (0..items)
                .map(|index| MultimodalDataItem {
                    modality: Modality::Image,
                    hash: None,
                    pad_value: None,
                    offsets: Some(vec![(
                        (rows_per_item * index) as i64,
                        (rows_per_item * (index + 1) - 1) as i64,
                    )]),
                    feature: None,
                    feature_shm: None,
                    model_specific_data: Dict::default(),
                    encoded: None,
                    encoded_deepstack: None,
                    encode_handshake: Some(Dict(vec![
                        (Value::from("bootstrap_room"), Value::from(7 + index as i64)),
                        (Value::from("bootstrap_host"), Value::from("127.0.0.1")),
                        (Value::from("bootstrap_port"), Value::from(8998)),
                    ])),
                })
                .collect(),
            im_token_id: None,
            video_token_id: None,
            mrope_positions: None,
            mrope_position_delta: None,
            mrope_position_delta_scalar: None,
            mrope_position_delta_repeated_cache: None,
        }),
        ..request(rid, (items * rows_per_item).max(8), budget(3))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn constrained_requests_follow_their_grammars_on_every_rank() {
    for depth in [0, 1] {
        let engine = start_ranks_with(
            Layout::Tp(2),
            depth,
            Tiers::DeviceOnly,
            Setup {
                grammar: true,
                ..Setup::default()
            },
        )
        .await;
        let constrained = |rid: &str, regex: &str| {
            let mut request = request(rid, 8, budget(6));
            request.sampling_params.regex = Some(regex.to_owned());
            request
        };
        let outputs = run_all(
            &engine.client,
            vec![
                constrained("g-0", "a(b|x)"),
                constrained("bad-0", "([a-z"),
                // A cache hit, queued all the same: the ranks agree first.
                constrained("g-1", "a(b|x)"),
                request("plain-0", 8, budget(3)),
            ],
        )
        .await;
        // a, then the lower of b and x, then the stop token ends the grammar.
        assert_eq!(tokens(&outputs[0]), [0, 1, 8], "depth {depth}");
        assert_eq!(
            outputs[0].last().unwrap().finish_reason.as_deref(),
            Some("stop")
        );
        let bad = outputs[1].last().unwrap();
        assert_eq!(bad.finish_reason.as_deref(), Some("abort"));
        // The request's own error: the frontend answers it as a client one.
        let details = &bad.finish_details.as_ref().unwrap().0;
        let field = |key: &str| details.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        assert_eq!(field("status_code"), Some(&Value::from(400i64)));
        assert!(matches!(
            field("message"),
            Some(Value::Str(message)) if message.starts_with("Failed to compile regex grammar")
        ));
        assert_eq!(tokens(&outputs[2]), [0, 1, 8]);
        assert_eq!(tokens(&outputs[3]), [1000, 1001, 1002]);
        engine.settle().await;
        assert_eq!(engine.released_on(1), engine.released_on(0));
    }
}

/// A request whose prompt ends inside an open thinking block.
fn thinking_request(
    rid: &str,
    thinking_budget: Option<i64>,
    max_new_tokens: i64,
) -> TokenizedGenerateReqInput {
    let mut request = request(rid, 4, budget(max_new_tokens));
    request.input_ids = Some(vec![1, 2, 3, THINK_OPEN]);
    request.sampling_params.thinking_budget = thinking_budget;
    request
}

#[tokio::test(flavor = "multi_thread")]
async fn a_thinking_budget_closes_the_block_through_the_mask_on_every_rank() {
    for depth in [0, 1] {
        let engine = start_ranks_with(
            Layout::Tp(2),
            depth,
            Tiers::DeviceOnly,
            Setup {
                grammar: true,
                thinking_budget: true,
                ..Setup::default()
            },
        )
        .await;
        let closed = {
            let mut request = thinking_request("closed", Some(2), 6);
            // The template closed the block: nothing to bound.
            request.input_ids = Some(vec![1, 2, THINK_OPEN, THINK_CLOSE]);
            request
        };
        let outputs = run_all(
            &engine.client,
            vec![
                thinking_request("zero", Some(0), 4),
                thinking_request("three", Some(3), 8),
                thinking_request("free", None, 3),
                closed,
            ],
        )
        .await;
        assert_eq!(tokens(&outputs[0]), [THINK_CLOSE, 0, 0, 0], "depth {depth}");
        assert_eq!(
            tokens(&outputs[1]),
            [0, 0, 0, THINK_CLOSE, 0, 0, 0, 0],
            "depth {depth}"
        );
        // No matcher: the unconstrained device sequence.
        assert_eq!(tokens(&outputs[2]), [1000, 1001, 1002], "depth {depth}");
        assert_eq!(tokens(&outputs[3]), [1000, 1001, 1002, 1003, 1004, 1005]);
        engine.settle().await;
        assert_eq!(engine.released_on(1), engine.released_on(0));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_thinking_budget_the_engine_does_not_enforce_changes_nothing() {
    let engine = start_engine(0).await;
    let outputs = run_all(
        &engine.client,
        vec![
            thinking_request("a", Some(1), 3),
            thinking_request("b", None, 3),
        ],
    )
    .await;
    assert_eq!(tokens(&outputs[0]), tokens(&outputs[1]));
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grammar_unusable_on_one_rank_fails_alike_on_every_rank() {
    // The compiled grammar on one rank, a timeout marker on the other: an
    // expiring one (one timeout) or a given-up one (past the two retries).
    for (timeouts, status, gave_up) in [(1, None, false), (3, Some(400i64), true)] {
        for marked in [0, 1] {
            let per_rank: fn(usize) -> u32 = match (timeouts, marked) {
                (1, 0) => |rank| u32::from(rank == 0),
                (1, _) => |rank| u32::from(rank == 1),
                (_, 0) => |rank| if rank == 0 { 3 } else { 0 },
                _ => |rank| if rank == 1 { 3 } else { 0 },
            };
            let engine = start_ranks_with(
                Layout::Tp(2),
                0,
                Tiers::DeviceOnly,
                Setup {
                    grammar: true,
                    grammar_timeouts: Some(per_rank),
                    ..Setup::default()
                },
            )
            .await;
            let mut request = request("g-0", 8, budget(6));
            request.sampling_params.regex = Some(TIMED_OUT_GRAMMAR.to_owned());
            let chunks = run(&engine.client, request).await;
            let last = chunks.last().unwrap();
            assert_eq!(last.finish_reason.as_deref(), Some("abort"));
            let details = &last.finish_details.as_ref().unwrap().0;
            let field = |key: &str| details.iter().find(|(k, _)| k == key).map(|(_, v)| v);
            assert_eq!(
                field("status_code"),
                status.map(Value::from).as_ref(),
                "{timeouts} timeouts on rank {marked}"
            );
            let Some(Value::Str(message)) = field("message") else {
                panic!("no message: {details:?}");
            };
            assert!(message.contains("timed out"), "{message}");
            assert_eq!(message.contains("gave up"), gave_up, "{message}");
            // Both ranks ended it.
            engine.settle().await;
            assert_eq!(engine.released_on(1), engine.released_on(0));
            assert_eq!(engine.released_on(0).len(), 1);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn waiting_for_an_encoder_does_not_spin_the_control_loop() {
    // One request, held in receive forever: the only outstanding work is its
    // embeddings, so rounds must wait like idle ones instead of queueing an
    // empty publish as fast as the CPU allows.
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            epd_hold_until_staged: Some(2),
            ..Setup::default()
        },
    )
    .await;
    let mut output = Box::pin(run(&engine.client, epd_request("waiting")));
    let _ = tokio::time::timeout(Duration::from_millis(300), &mut output).await;
    let publishes = engine.ranks[0]
        .epd_log
        .lock()
        .unwrap()
        .iter()
        .filter(|call| matches!(call, EpdCall::PublishNothing))
        .count();
    // No rank landed anything, so no rank publishes: the empty-publish vote
    // is replica-consistent.
    assert_eq!(
        publishes, 0,
        "an empty publish was queued while nothing landed"
    );
    // The round still waits like an idle one instead of spinning through
    // empty rounds (and their collectives).
    assert_frontend_can_wait(&engine).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn epd_requests_wait_for_their_embeddings_on_every_rank() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            ..Setup::default()
        },
    )
    .await;
    let outputs = run_all(
        &engine.client,
        vec![
            epd_request("img-0"),
            epd_request("lost-0"),
            request("text-0", 8, budget(3)),
        ],
    )
    .await;
    // The text request runs at once; the embedded one only once both ranks
    // received its image (rank 1 a poll later); the lost one fails.
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
    let lost = outputs[1].last().unwrap();
    assert_eq!(lost.finish_reason.as_deref(), Some("abort"));
    // The receive's own reason reaches the client, not a generic message.
    let details = &lost.finish_details.as_ref().unwrap().0;
    let message = details
        .iter()
        .find(|(key, _)| key == "message")
        .map(|(_, value)| value);
    assert!(
        matches!(message, Some(Value::Str(text)) if text.contains("the fake receive failed")),
        "the receive reason is surfaced: {details:?}"
    );
    assert_eq!(tokens(&outputs[2]), [1000, 1001, 1002]);
    engine.settle().await;
    for rank in 0..2 {
        assert_eq!(*engine.ranks[rank].epd_admitted.lock().unwrap(), ["img-0"]);
        // Its slot went back once the data plane copied its rows out.
        assert_eq!(*engine.ranks[rank].epd_released.lock().unwrap(), [7]);
        let released: Vec<String> = engine
            .released_on(rank)
            .into_iter()
            .map(|(rid, _)| rid)
            .collect();
        // The failed one too: the data plane forgets every admitted request.
        assert_eq!(released, ["img-0", "lost-0", "text-0"]);
    }
}

#[test]
fn epd_prefill_distinguishes_invalid_item_counts_from_capacity_pressure() {
    let wire = Wire {
        prefill_ranks: 2,
        rooms: HashMap::from([(
            3,
            WireRoom {
                preallocated: Some(0),
                ..Default::default()
            },
        )]),
        ..Default::default()
    };
    let image = |rid: &str, room, items, rows_per_item| {
        let mut req = epd_request_with_rows(rid, items, rows_per_item);
        req.bootstrap_host = Some("127.0.0.1".into());
        req.bootstrap_port = Some(8998);
        req.bootstrap_room = Some(room);
        EngineRequest::Add(Box::new(req))
    };
    let mut script: Script = vec![Vec::new(); 80];
    script[0] = vec![
        image("too-many", 1, 257, 1),
        image("byte-budget", 2, 1, 257),
        image("at-limit", 3, 256, 1),
        image("too-many-while-full", 4, 257, 1),
        image("staging-full", 5, 1, 1),
    ];
    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::new(Mutex::new(wire)),
            }),
            epd_receive_enabled: true,
            epd_admission: Some((1, Duration::from_secs(3))),
            epd_available_rows: Some(256),
            ..Default::default()
        },
        vec![script],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
    }
    assert_scripted_tokens(&ranks[0], "at-limit", 1);
    let invalid = "EPD prefill request has 257 external items, maximum is 256";
    let full = "EPD prefill embedding or staging capacity exhausted";
    for (rid, status, message) in [
        ("too-many", 400i64, invalid),
        ("byte-budget", 429, full),
        ("too-many-while-full", 400, invalid),
        ("staging-full", 429, full),
    ] {
        let output = ranks[0].outputs.iter().find(|out| out.rid == rid).unwrap();
        assert_eq!(output.finish_reason, Some("abort"), "{rid}");
        let details = output.finish_details.as_ref().unwrap();
        assert_eq!(
            details.get("status_code"),
            Some(&Value::from(status)),
            "{rid}"
        );
        assert_eq!(details.get("message"), Some(&Value::from(message)), "{rid}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn epd_rebuilds_follow_the_replica_agreed_admission_order() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            // Both requests start counting once they are both staged, however
            // the frontend batched them.
            epd_hold_until_staged: Some(2),
            ..Setup::default()
        },
    )
    .await;
    // `flip-0` completes first on rank 1 and last on rank 0 while `img-1`
    // lands the other way round, and `flip-0`'s items land in opposite order
    // on the two ranks: the rebuild must follow the replica-agreed admission
    // order, not either rank's own landing order.
    let outputs = run_all(
        &engine.client,
        vec![
            epd_request_with_items("flip-0", 2),
            epd_request_with_items("img-1", 2),
            epd_request("lost-2"),
        ],
    )
    .await;
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
    assert_eq!(tokens(&outputs[1]), [1000, 1001, 1002]);
    assert_eq!(
        outputs[2].last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    engine.settle().await;

    let admitted = |rank: usize| engine.ranks[rank].epd_admitted.lock().unwrap().clone();
    // Whichever request reaches the replica's agreement first, both ranks
    // rebuild in the same order: a rebuild never follows a rank's own landing
    // order.
    assert_eq!(admitted(0), admitted(1), "both ranks rebuild in one order");
    let mut agreed = admitted(0);
    agreed.sort();
    assert_eq!(agreed, ["flip-0", "img-1"]);
    // Each rank publishes `flip-0`'s items in its own order (the fake lands
    // them in opposite orders), and the two ranks complete the requests in
    // opposite orders, while the agreed rebuild sequence stays the same.
    let item_order = |rank: usize, rid: &str| -> Vec<usize> {
        engine.ranks[rank]
            .epd_log
            .lock()
            .unwrap()
            .iter()
            .filter_map(|call| match call {
                EpdCall::Publish {
                    rid: published,
                    indices,
                } if published == rid => Some(indices.clone()),
                _ => None,
            })
            .flatten()
            .collect()
    };
    assert_eq!(item_order(0, "flip-0"), [1, 0]);
    assert_eq!(item_order(1, "flip-0"), [0, 1]);
    for (rank, state) in engine.ranks.iter().enumerate().take(2) {
        let log = state.epd_log.lock().unwrap().clone();
        for rid in ["flip-0", "img-1"] {
            let rebuild = log
                .iter()
                .position(|call| {
                    matches!(call, EpdCall::Rebuild { rid: rebuilt, indices }
                        if rebuilt == rid && indices == &[0, 1])
                })
                .unwrap_or_else(|| panic!("rank {rank}: no rebuild of {rid}: {log:?}"));
            // Every item's rows were copied out of the pool before the
            // request's rebuild, whichever round it landed in.
            let mut published: Vec<usize> = Vec::new();
            for (position, call) in log.iter().enumerate() {
                if let EpdCall::Publish {
                    rid: landed,
                    indices,
                } = call
                {
                    if landed == rid {
                        assert!(
                            position < rebuild,
                            "rank {rank}: {rid} was rebuilt before its rows were copied"
                        );
                        published.extend(indices.iter().copied());
                    }
                }
            }
            published.sort_unstable();
            assert_eq!(published, [0, 1], "rank {rank}: {rid}'s items");
        }
        assert!(
            !log.iter()
                .any(|call| matches!(call, EpdCall::Rebuild { rid, .. } if rid == "lost-2")),
            "rank {rank}: a failed receive was rebuilt"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn epd_items_recycle_the_receive_pool_across_rounds() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            // One slot for a request of two items.
            epd_slots: Some(1),
            ..Setup::default()
        },
    )
    .await;
    let outputs = run_all(&engine.client, vec![epd_request_with_items("img-0", 2)]).await;
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
    engine.settle().await;

    for (rank, state) in engine.ranks.iter().enumerate().take(2) {
        let log = state.epd_log.lock().unwrap().clone();
        let position = |wanted: EpdCall| log.iter().position(|call| *call == wanted);
        let first = position(EpdCall::Publish {
            rid: "img-0".to_owned(),
            indices: vec![0],
        })
        .unwrap_or_else(|| panic!("rank {rank}: the first item never published: {log:?}"));
        let release = position(EpdCall::Release { slots: vec![0] })
            .unwrap_or_else(|| panic!("rank {rank}: the first slot never returned: {log:?}"));
        let second = position(EpdCall::Publish {
            rid: "img-0".to_owned(),
            indices: vec![1],
        })
        .unwrap_or_else(|| panic!("rank {rank}: the second item never published: {log:?}"));
        let rebuild = position(EpdCall::Rebuild {
            rid: "img-0".to_owned(),
            indices: vec![0, 1],
        })
        .unwrap_or_else(|| panic!("rank {rank}: the request never rebuilt: {log:?}"));
        // The one slot is copied out and released before the second item is
        // published; the rebuild waits for both items.
        assert!(first < release, "rank {rank}: {log:?}");
        assert!(release < second, "rank {rank}: {log:?}");
        assert!(second < rebuild, "rank {rank}: {log:?}");
        assert!(
            state.epd_released.lock().unwrap().contains(&0),
            "rank {rank}: the slot never returned"
        );
    }
    assert_eq!(*engine.ranks[0].epd_admitted.lock().unwrap(), ["img-0"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_epd_request_that_lands_while_paused_rebuilds_on_resume() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            ..Setup::default()
        },
    )
    .await;
    assert_eq!(
        control(&engine, pause("keep")).await,
        [("PauseSchedulerReqOutput", true)]
    );
    let running = engine.client.generate(epd_request("img-0")).await.unwrap();
    // The receive settles while paused: the rows are copied out on every
    // rank (so the replica agrees the request landed), but the request stays
    // withheld until the resume.
    let published = |rank: usize| {
        engine.ranks[rank]
            .epd_log
            .lock()
            .unwrap()
            .iter()
            .any(|call| matches!(call, EpdCall::Publish { rid, .. } if rid == "img-0"))
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !(published(0) && published(1)) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the request never landed on every rank while paused"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for (rank, state) in engine.ranks.iter().enumerate().take(2) {
        assert!(
            state.epd_admitted.lock().unwrap().is_empty(),
            "rank {rank}: a paused request was admitted"
        );
        // Every round with a staged request publishes, even with nothing
        // landed, so the draft settlement stays aligned across the ranks.
        assert!(
            state
                .epd_log
                .lock()
                .unwrap()
                .iter()
                .any(|call| matches!(call, EpdCall::PublishNothing)),
            "rank {rank}: no empty publish while the request waited"
        );
    }
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    let chunks = collect(running).await;
    assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
    engine.settle().await;
    for state in engine.ranks.iter().take(2) {
        assert_eq!(*state.epd_admitted.lock().unwrap(), ["img-0"]);
    }
}

/// A rank that receives an item whole has nothing to rebuild: its admission
/// queues no rebuild op, which the data plane would only return from.
#[tokio::test(flavor = "multi_thread")]
async fn epd_skips_the_rebuild_when_the_rank_receives_no_shards() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            epd_shards: Some(false),
            ..Setup::default()
        },
    )
    .await;
    let outputs = run_all(&engine.client, vec![epd_request("img-0")]).await;
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
    engine.settle().await;
    for (rank, state) in engine.ranks.iter().enumerate().take(2) {
        assert!(
            state.epd_admitted.lock().unwrap().is_empty(),
            "rank {rank} queued a rebuild for an unsharded receive"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn epd_rebuild_runs_only_on_the_pipeline_stage_that_receives() {
    let engine = start_ranks_with(
        Layout::Pp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            ..Setup::default()
        },
    )
    .await;
    let outputs = run_all(&engine.client, vec![epd_request("img-0")]).await;
    assert_eq!(tokens(&outputs[0]), [1000, 1001, 1002]);
    engine.settle().await;
    // Only the first stage owns a publisher, so only it rebuilds; a later
    // stage holding the same request must not queue a rebuild against one.
    assert_eq!(*engine.ranks[0].epd_admitted.lock().unwrap(), ["img-0"]);
    assert!(
        engine.ranks[1].epd_admitted.lock().unwrap().is_empty(),
        "a later pipeline stage rebuilt without a publisher"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn expert_parallel_ranks_rebalance_to_the_same_placement() {
    let engine = start_ranks_with(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            eplb: Some(eplb_config),
            ..Setup::default()
        },
    )
    .await;
    let requests = (0..4)
        .map(|i| TokenizedGenerateReqInput {
            data_parallel_rank: Some(i % 2),
            ..request(&format!("r{i}"), 20, budget(12))
        })
        .collect();
    run_all(&engine.client, requests).await;
    // Snapshot, commit and two one-layer chunks complete over the next
    // rounds, which run on even without requests. How many forwards the
    // requests took depends on how they were batched, so a later rebalance
    // may follow; the first one's load is the one known here.
    let applied: Vec<_> = engine
        .ranks
        .iter()
        .map(|rank| rank.applied.clone())
        .collect();
    let chunks = |rank: usize| applied[rank].lock().unwrap().len();
    for _ in 0..200 {
        if chunks(0) >= 2 && chunks(1) >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // The ranks stop after the same round, so each applied the same chunks.
    drop(engine);
    let (rank0, rank1) = (
        applied[0].lock().unwrap().clone(),
        applied[1].lock().unwrap().clone(),
    );
    assert_eq!(
        rank0, rank1,
        "every EP rank applies the broadcast placement"
    );
    assert!(rank0.len() >= 2, "{rank0:?}");
    // One layer per round, in order, rebalance after rebalance.
    for (index, (layers, _)) in rank0.iter().enumerate() {
        assert_eq!(*layers, [index % 2], "{rank0:?}");
    }
    let rank0 = &rank0[..2];
    // The group load: expert 0 counted 100 + 90 per slot it held, twice,
    // the others 2 per slot; the solver replicates the hot expert.
    let load: Vec<Vec<f64>> = vec![vec![380.0, 4.0, 2.0, 2.0]; 2];
    let expected =
        ts_control::eplb::rebalance_experts(&load, 6, None, 1, 2, Algorithm::Deepseek).unwrap();
    for (layers, rows) in rank0 {
        let row: Vec<usize> = rows[0].iter().map(|&e| e as usize).collect();
        assert_eq!(row, expected[layers[0]]);
    }
    assert!(rows_hold_expert_zero_thrice(rank0));
}

#[test]
fn manual_rebalance_refuses_unmapped_weights_and_can_retry() {
    fn short(size: usize, rank: usize) -> EplbConfig {
        EplbConfig {
            window_size: 2,
            rebalance_num_iterations: 100,
            ..eplb_config(size, rank)
        }
    }
    for (config, windowed) in [
        (eplb_config as fn(usize, usize) -> EplbConfig, false),
        (short, true),
    ] {
        let mut scripts = vec![vec![vec![]; 48]; 2];
        // Both ranks sleep, but only the first rank unmaps the route counters.
        for (script, tag) in scripts.iter_mut().zip(["weights", "kv_cache"]) {
            script[0].push(memory_transition(true, Some(&[tag])));
            script[12].push(memory_transition(false, Some(&[tag])));
            for round in [6, 18] {
                script[round].push(EngineRequest::Control(Box::new(
                    ControlRequest::RebalanceExperts(ts_wire::control::RebalanceExpertsReqInput {
                        rid: None,
                        http_worker_ipc: None,
                    }),
                )));
            }
        }
        scripts[0][20].push(EngineRequest::Add(Box::new(request("m", 20, budget(10)))));
        let ranks = run_scripted(
            Layout::Dp(2),
            0,
            Tiers::DeviceOnly,
            Setup {
                eplb: Some(config),
                ..Setup::default()
            },
            scripts,
            no_reaction,
        );
        for (rank, tag) in ranks.into_iter().zip(["weights", "kv_cache"]) {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(
                outcome(rank.replies),
                [
                    ("ReleaseMemoryOccupationReqOutput", true),
                    ("RebalanceExpertsReqOutput", false),
                    ("ResumeMemoryOccupationReqOutput", true),
                    ("RebalanceExpertsReqOutput", true),
                ]
            );
            if windowed {
                let edges: Vec<_> = rank
                    .device_ops
                    .iter()
                    .filter(|op| op.starts_with("record "))
                    .collect();
                // The retry uses the first window, already open at startup.
                assert_eq!(edges, ["record false"]);
            }
            assert!(rank.device_ops.iter().any(|op| op == "apply expert chunk"));
            assert_eq!(
                rank.device_ops[..2],
                [format!("release {tag}"), format!("resume {tag}")]
            );
        }
    }
}

fn rows_hold_expert_zero_thrice(applied: &[(Vec<usize>, Vec<Vec<i32>>)]) -> bool {
    applied
        .iter()
        .all(|(_, rows)| rows[0].iter().filter(|&&expert| expert == 0).count() == 3)
}

#[tokio::test(flavor = "multi_thread")]
async fn an_idle_data_parallel_rank_forwards_with_the_busy_one() {
    let engine = start_ranks(Layout::Dp(2), 1, Tiers::DeviceOnly).await;
    let requests = (0..3)
        .map(|i| TokenizedGenerateReqInput {
            data_parallel_rank: Some(0),
            ..request(&format!("r{i}"), 30, budget(6))
        })
        .collect();
    for chunks in run_all(&engine.client, requests).await {
        assert_eq!(tokens(&chunks), (1000..1006).collect::<Vec<_>>());
    }
    assert_eq!(engine.released_on(0).len(), 3);
    assert!(engine.released_on(1).is_empty());
    assert!(engine.idle_forwards(1) > 0);
    assert_eq!(engine.idle_forwards(0), 0);

    // The other rank serves its own requests.
    let pinned = TokenizedGenerateReqInput {
        data_parallel_rank: Some(1),
        ..request("s0", 10, budget(3))
    };
    assert_eq!(
        tokens(&run(&engine.client, pinned).await),
        [1000, 1001, 1002]
    );
    assert_eq!(engine.released_on(1), [("s0".to_owned(), 3 + 1)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn pipeline_stages_commit_the_last_stages_tokens() {
    // The chunk pipeline keeps one forward per stage in flight.
    let engine = start_ranks(Layout::Pp(2), 2, Tiers::DeviceOnly).await;
    let requests = (0..4)
        .map(|i| {
            request(
                &format!("r{i}"),
                MAX_SCHEDULED_TOKENS + 20 * i,
                budget(3 + i as i64),
            )
        })
        .collect();
    let results = run_all(&engine.client, requests).await;
    for (i, chunks) in results.iter().enumerate() {
        let expected: Vec<i32> = (1000..1003 + i as i32).collect();
        assert_eq!(tokens(chunks), expected, "r{i}");
    }
    // The first stage finished each request exactly when the last did.
    engine.settle().await;
    assert_eq!(engine.released_on(0).len(), 4);
    let last: Vec<String> = engine
        .released_on(1)
        .into_iter()
        .map(|(rid, _)| rid)
        .collect();
    let first: Vec<String> = engine
        .released_on(0)
        .into_iter()
        .map(|(rid, _)| rid)
        .collect();
    assert_eq!(first, last);
}

#[tokio::test(flavor = "multi_thread")]
async fn engram_windows_follow_each_requests_tokens() {
    for depth in [0, 1] {
        let engine = start_ranks_with(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup {
                ngram_context_len: 2,
                ..Setup::default()
            },
        )
        .await;
        let chunks = run(&engine.client, request("r", 3, budget(3))).await;
        assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
        let seen = engine.ranks[0].ngram.lock().unwrap().clone();
        // The prompt 1, 2, 3 prefills from position 0; each decode then sits
        // on the newest committed token. With the overlap schedule a decode
        // is dispatched before the previous forward commits, so it sits one
        // token behind; the in-flight token stays on the device.
        let expected = if depth == 0 {
            [
                (0, vec![1, -1, -1]),
                (3, vec![1000, 3, 2]),
                (4, vec![1001, 1000, 3]),
            ]
        } else {
            [
                (0, vec![1, -1, -1]),
                (2, vec![3, 2, 1]),
                (3, vec![1000, 3, 2]),
            ]
        };
        assert_eq!(seen[..3], expected, "depth {depth}");
    }
}

/// A prefill engine over `prefill_layout` and `prefill_tiers`, with
/// `prefill_setup` besides its PD half, and a single-rank decode engine,
/// joined by one wire.
async fn start_pd_pair(
    in_flight_depth: usize,
    prefill_layout: Layout,
    prefill_tiers: Tiers,
    prefill_setup: Setup,
) -> (Engine, Engine, Arc<Mutex<Wire>>) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: prefill_layout.sizes().1,
        ..Wire::default()
    }));
    let half = |role| {
        Some(Pd {
            role,
            wire: wire.clone(),
        })
    };
    let prefill = start_ranks_with(
        prefill_layout,
        in_flight_depth,
        prefill_tiers,
        Setup {
            pd: half(Role::Prefill),
            ..prefill_setup
        },
    )
    .await;
    let decode = start_ranks_with(
        Layout::Single,
        in_flight_depth,
        Tiers::DeviceOnly,
        Setup {
            pd: half(Role::Decode),
            ..Setup::default()
        },
    )
    .await;
    (prefill, decode, wire)
}

fn disaggregated(
    rid: &str,
    room: u64,
    prompt_len: usize,
    max_new_tokens: i64,
) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        bootstrap_host: Some("127.0.0.1".to_owned()),
        bootstrap_port: Some(8998),
        bootstrap_room: Some(room),
        ..request(rid, prompt_len, budget(max_new_tokens))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reports_a_completed_kv_transfer_while_the_next_prefill_runs() {
    for layout in [Layout::Single, Layout::Tp(2)] {
        let prefill_ranks = match layout {
            Layout::Single => 1,
            Layout::Tp(ranks) => ranks,
            _ => unreachable!(),
        };
        let transfer_gate = Arc::new(Gate::default());
        let wire = Arc::new(Mutex::new(Wire {
            prefill_ranks,
            rooms: HashMap::from([(
                7,
                WireRoom {
                    transfer_gate: Some(transfer_gate.clone()),
                    ..Default::default()
                },
            )]),
            ..Default::default()
        }));
        let pd = |role| {
            Some(Pd {
                role,
                wire: wire.clone(),
            })
        };
        let prefill = start_ranks_with(
            layout,
            0,
            Tiers::DeviceOnly,
            Setup {
                pd: pd(Role::Prefill),
                ..Setup::default()
            },
        )
        .await;
        let decode = start_ranks_with(
            Layout::Single,
            0,
            Tiers::DeviceOnly,
            Setup {
                pd: pd(Role::Decode),
                ..Setup::default()
            },
        )
        .await;

        let first_prefill = prefill
            .client
            .generate(disaggregated("pd-transfer", 7, 16, 1))
            .await
            .unwrap();
        let first_decode = decode
            .client
            .generate(disaggregated("pd-transfer", 7, 16, 1))
            .await
            .unwrap();
        wait_for_room(&wire, 7, |room| {
            room.preallocated.is_some() && room.sent_by.len() == prefill_ranks
        })
        .await;

        for rank in &prefill.ranks {
            *rank.forward_gate.open.lock().unwrap() = false;
        }
        let second_prefill = prefill
            .client
            .generate(disaggregated("pd-in-flight", 8, 16, 1))
            .await
            .unwrap();
        let second_decode = decode
            .client
            .generate(disaggregated("pd-in-flight", 8, 16, 1))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if prefill
                    .ranks
                    .iter()
                    .all(|rank| rank.plans.lock().unwrap().len() == 2)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("second prefill was never dispatched");

        transfer_gate.open();
        let first_result =
            tokio::time::timeout(Duration::from_secs(2), collect(first_prefill)).await;
        for rank in &prefill.ranks {
            assert_eq!(
                *rank.commits.lock().unwrap(),
                1,
                "the second prefill committed before its gate opened"
            );
            rank.forward_gate.open();
        }
        let first_chunks = first_result.expect("the first transfer waited for the next prefill");
        assert_eq!(tokens(&first_chunks), [1000]);
        assert_eq!(tokens(&collect(first_decode).await), [1000]);
        assert_eq!(tokens(&collect(second_prefill).await), [1000]);
        assert_eq!(tokens(&collect(second_decode).await), [1000]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn pending_decode_embeddings_leave_text_capacity_and_do_not_register_a_receiver() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Default::default()
    }));
    let pd = |role| {
        Some(Pd {
            role,
            wire: wire.clone(),
        })
    };
    let prefill = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            pd: pd(Role::Prefill),
            ..Default::default()
        },
    )
    .await;
    let decode = start_ranks_with(
        Layout::Tp(8),
        0,
        Tiers::DeviceOnly,
        Setup {
            pd: pd(Role::Decode),
            epd_admission: Some((1, Duration::from_secs(3))),
            ..Default::default()
        },
    )
    .await;
    let missing = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let image = |rid: &str, room| {
        let mut input = disaggregated(rid, room, 8, 3);
        input.bootstrap_port = Some(missing.local_addr().unwrap().port().into());
        let mut mm = epd_request(rid).multimodal_inputs.unwrap();
        for item in &mut mm.mm_items {
            item.encode_handshake = None;
        }
        input.multimodal_inputs = Some(mm);
        input
    };
    // A one-rank P has a ready room. The D owner discovers it over HTTP
    // and all eight real D loops must proceed through ordinary KV admission.
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = server.local_addr().unwrap();
    let status = tokio::spawn(async move {
        loop {
            let (mut socket, _) = server.accept().await.unwrap();
            let mut lines = BufReader::new(&mut socket).lines();
            let request = lines.next_line().await.unwrap().unwrap();
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.is_empty() {
                    break;
                }
            }
            let body = if request.starts_with("GET /epd-route ") {
                serde_json::json!(["current-P", [[[address.to_string(), "rank-0"]]]])
            } else {
                assert!(request.starts_with("GET /ready?instance=rank-0&rooms=86 "));
                serde_json::json!([1])
            }
            .to_string();
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        }
    });
    let mut ready = image("ready", 86);
    ready.bootstrap_port = Some(address.port().into());
    let p = prefill
        .client
        .generate(disaggregated("ready", 86, 8, 3))
        .await
        .unwrap();
    let d = tokio::time::timeout(Duration::from_secs(8), run(&decode.client, ready))
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out with ready registrations {:?}",
                wire.lock().unwrap().ready_routes
            )
        });
    status.abort();
    assert_eq!(tokens(&d), [1000, 1001, 1002], "{d:?}");
    assert_eq!(tokens(&collect(p).await), [1000]);
    let mut routes = wire.lock().unwrap().ready_routes.clone();
    routes.sort();
    assert_eq!(
        routes,
        (0..8)
            .map(|rank| (rank, 86, "current-P".to_owned()))
            .collect::<Vec<_>>()
    );

    let first = decode.client.generate(image("waiting", 82)).await.unwrap();
    let snapshot = admission_on_every_rank(&decode).await;
    assert_eq!(snapshot.len(), 8);
    assert!(snapshot.iter().all(|r| r.free_slots == r.total_slots));
    let full = run(&decode.client, image("over-limit", 83)).await;
    assert_eq!(full.last().unwrap().finish_reason.as_deref(), Some("abort"));
    let text = disaggregated("text", 84, 16, 3);
    let (_p, d) = tokio::join!(
        run(&prefill.client, text.clone()),
        run(&decode.client, text)
    );
    assert_eq!(tokens(&d), [1000, 1001, 1002]);
    assert!(!wire.lock().unwrap().rooms.contains_key(&82));
    let expired = tokio::time::timeout(Duration::from_secs(6), collect(first))
        .await
        .unwrap();
    assert_eq!(
        expired.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    assert!(!wire.lock().unwrap().rooms.contains_key(&82));
    let cancelled = decode.client.generate(image("cancel", 85)).await.unwrap();
    let _ = admission_on_every_rank(&decode).await;
    drop(cancelled);
    let _ = admission_on_every_rank(&decode).await;
    assert!(!wire.lock().unwrap().rooms.contains_key(&85));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefill_under_deferred_allocation_computes_before_its_destination_and_sends_once_granted(
) {
    for depth in [0, 1] {
        let (prefill, decode, _wire) = start_pd_pair(
            depth,
            Layout::Single,
            Tiers::DeviceOnly,
            Setup {
                deferred_allocation: true,
                ..Setup::default()
            },
        )
        .await;
        let request = disaggregated("r", 9, 40, 4);
        let (prefilled, decoded) = tokio::join!(run(&prefill.client, request.clone()), async {
            // The prefill engine computes the prompt before the decode
            // engine even knows the request.
            tokio::time::timeout(Duration::from_secs(5), async {
                while !prefill.ranks[0]
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(_, rids, _)| rids.iter().any(|rid| rid == "r"))
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("depth {depth}: the prompt was not computed"));
            run(&decode.client, request).await
        });
        assert_eq!(tokens(&prefilled), [1000], "depth {depth}");
        assert_eq!(
            prefilled.last().unwrap().finish_reason.as_deref(),
            Some("length")
        );
        assert_eq!(tokens(&decoded), [1000, 1001, 1002, 1003], "depth {depth}");
        assert_eq!(prefill.released().len(), 1, "depth {depth}");
        assert_eq!(
            prefill.ranks[0].plans.lock().unwrap().len(),
            1,
            "depth {depth}: remote-decode publication must not enqueue a second data-plane plan"
        );
    }
}

/// A prefill engine under deferred allocation, alone, one script batch per
/// round; no decode engine allocates any destination. Returns its rank and
/// the wire.
fn run_prefill_under_deferred_allocation(
    depth: usize,
    script: Script,
) -> (ScriptedRank, Arc<Mutex<Wire>>) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    let mut ranks = run_scripted(
        Layout::Single,
        depth,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Prefill,
                wire: wire.clone(),
            }),
            deferred_allocation: true,
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    (ranks.remove(0), wire)
}

#[test]
fn a_prefill_under_deferred_allocation_keeps_its_kv_until_the_destination_is_allocated() {
    for depth in [0, 1] {
        let mut script = vec![Vec::new(); 20];
        script[0].push(EngineRequest::Add(Box::new(disaggregated("r", 9, 40, 4))));
        let (rank, wire) = run_prefill_under_deferred_allocation(depth, script);
        // One forward computed the prompt; for the rounds after it landed
        // the prompt kept its pages and sent nothing.
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.forwards, 1, "depth {depth}");
        assert!(rank.released.is_empty(), "depth {depth}");
        let wire = wire.lock().unwrap();
        assert!(
            wire.rooms[&9].preallocated.is_none() && wire.rooms[&9].sent.is_none(),
            "depth {depth}"
        );
    }
}

#[test]
fn a_cancelled_prefill_under_deferred_allocation_is_released_without_its_destination() {
    // The abort comes with the submission, so the transfer fails while the
    // prompt's forward is still out at depth 1, or four rounds later, once
    // the computed prompt waits for its destination. Either way the retired
    // transfer's failure releases the request, and nothing is sent, to the
    // decode engine or to the client, which tore down its stream.
    for depth in [0, 1] {
        for abort_round in [0, 4] {
            let mut script = vec![Vec::new(); 12];
            script[0].push(EngineRequest::Add(Box::new(disaggregated(
                "doomed", 11, 40, 4,
            ))));
            script[abort_round].push(EngineRequest::Abort(vec!["doomed".to_owned()]));
            let (rank, wire) = run_prefill_under_deferred_allocation(depth, script);
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(
                rank.released
                    .iter()
                    .map(|(rid, _)| rid.as_str())
                    .collect::<Vec<_>>(),
                ["doomed"],
                "depth {depth}, abort round {abort_round}"
            );
            assert!(
                rank.outputs.iter().all(|output| output.rid != "doomed"),
                "depth {depth}, abort round {abort_round}"
            );
            let wire = wire.lock().unwrap();
            assert!(
                wire.rooms[&11].fails && wire.rooms[&11].sent.is_none(),
                "depth {depth}, abort round {abort_round}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_waiting_prefill_under_deferred_allocation_whose_transfer_fails_ends_with_an_abort() {
    // The prompt is computed and waits for its destination, then its
    // transfer fails: a bootstrap timeout, a decode node gone. Its output
    // waited for the transfer, even when its one token ended it, and its
    // client gets the abort a prompt failing before it is computed gets.
    for depth in [0, 1] {
        for max_new_tokens in [1, 4] {
            let wire = Arc::new(Mutex::new(Wire {
                prefill_ranks: 1,
                ..Wire::default()
            }));
            let prefill = start_ranks_with(
                Layout::Single,
                depth,
                Tiers::DeviceOnly,
                Setup {
                    pd: Some(Pd {
                        role: Role::Prefill,
                        wire: wire.clone(),
                    }),
                    deferred_allocation: true,
                    ..Setup::default()
                },
            )
            .await;
            let mut stream = prefill
                .client
                .generate(disaggregated("r", 9, 40, max_new_tokens))
                .await
                .unwrap();
            let case = format!("depth {depth}, max_new_tokens {max_new_tokens}");
            assert!(
                tokio::time::timeout(Duration::from_millis(200), stream.next())
                    .await
                    .is_err(),
                "{case}"
            );
            assert!(
                prefill.ranks[0]
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(_, rids, _)| rids.iter().any(|rid| rid == "r")),
                "{case}"
            );
            wire.lock().unwrap().rooms.entry(9).or_default().fails = true;
            let chunks = collect(stream).await;
            let last = chunks.last().unwrap();
            assert_eq!(last.finish_reason.as_deref(), Some("abort"), "{case}");
            let details = &last.finish_details.as_ref().unwrap().0;
            assert!(
                details.iter().any(|(k, v)| k == "message"
                    && *v == Value::from("PD/EPD remote transfer failed or timed out")),
                "{case}: {details:?}"
            );
            prefill.settle().await;
            assert_eq!(prefill.released().len(), 1, "{case}");
        }
    }
}

#[test]
fn a_grant_during_the_final_forward_sends_once_its_result_lands() {
    // The decode engine allocates the destination once the prompt's only
    // forward is dispatched. At depth 1 the round polls the grant while that
    // forward is out, so the prompt never waits for it; at depth 0 the result
    // lands first. Either way the KV goes out once its result landed.
    for depth in [0, 1] {
        let wire = Arc::new(Mutex::new(Wire {
            prefill_ranks: 1,
            ..Wire::default()
        }));
        wire.lock()
            .unwrap()
            .rooms
            .entry(9)
            .or_default()
            .preallocated_once_dispatched = true;
        let mut script = vec![Vec::new(); 20];
        script[0].push(EngineRequest::Add(Box::new(disaggregated("r", 9, 40, 4))));
        let rank = run_scripted(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup {
                pd: Some(Pd {
                    role: Role::Prefill,
                    wire: wire.clone(),
                }),
                deferred_allocation: true,
                ..Setup::default()
            },
            vec![script],
            no_reaction,
        )
        .remove(0);
        assert_eq!(rank.outcome, Ok(()), "depth {depth}");
        assert_eq!(rank.forwards, 1, "depth {depth}");
        assert_eq!(
            wire.lock().unwrap().rooms[&9].sent,
            Some(1000),
            "depth {depth}"
        );
        let outputs: Vec<_> = rank
            .outputs
            .iter()
            .filter(|output| output.rid == "r")
            .collect();
        assert_eq!(
            outputs
                .iter()
                .flat_map(|output| output.output_ids.clone())
                .collect::<Vec<_>>(),
            [1000],
            "depth {depth}"
        );
        assert_eq!(outputs.last().unwrap().finish_reason, Some("length"));
        assert_eq!(rank.released.len(), 1, "depth {depth}");
    }
}

#[test]
fn a_deferred_prefill_computes_in_its_submission_round_without_a_decode_peer() {
    for depth in [0, 1] {
        let script = vec![vec![EngineRequest::Add(Box::new(disaggregated(
            "r", 9, 40, 4,
        )))]];
        let (rank, wire) = run_prefill_under_deferred_allocation(depth, script);
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.forwards, 1, "depth {depth}");
        assert!(rank.released.is_empty());
        let wire = wire.lock().unwrap();
        assert!(!wire.rooms[&9].decode_registered);
        assert!(wire.rooms[&9].preallocated.is_none());
        assert!(wire.rooms[&9].sent.is_none());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_keep_pause_freezes_a_prefill_under_deferred_allocation_on_either_side_of_its_grant() {
    // Frozen, the engine computes nothing and polls no transfer. A prompt
    // whose destination is allocated before it arrives is not computed until
    // the resume; a computed prompt whose destination is allocated during
    // the freeze sends nothing until then. Both complete afterwards.
    for depth in [0, 1] {
        for granted_first in [true, false] {
            let case = format!("depth {depth}, granted first {granted_first}");
            let wire = Arc::new(Mutex::new(Wire {
                prefill_ranks: 1,
                ..Wire::default()
            }));
            let prefill = start_ranks_with(
                Layout::Single,
                depth,
                Tiers::DeviceOnly,
                Setup {
                    pd: Some(Pd {
                        role: Role::Prefill,
                        wire: wire.clone(),
                    }),
                    deferred_allocation: true,
                    ..Setup::default()
                },
            )
            .await;
            let forwards = || {
                prefill.ranks[0]
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(_, rids, _)| rids.iter().any(|rid| rid == "r"))
                    .count()
            };
            let request = disaggregated("r", 9, 40, 4);
            let mut stream = if granted_first {
                wire.lock()
                    .unwrap()
                    .rooms
                    .entry(9)
                    .or_default()
                    .preallocated = Some(1);
                assert_eq!(
                    control(&prefill, pause("keep")).await,
                    [("PauseSchedulerReqOutput", true)],
                    "{case}"
                );
                prefill.client.generate(request).await.unwrap()
            } else {
                let mut stream = prefill.client.generate(request).await.unwrap();
                assert!(
                    tokio::time::timeout(Duration::from_millis(200), stream.next())
                        .await
                        .is_err(),
                    "{case}"
                );
                assert_eq!(forwards(), 1, "{case}");
                assert_eq!(
                    control(&prefill, pause("keep")).await,
                    [("PauseSchedulerReqOutput", true)],
                    "{case}"
                );
                wire.lock()
                    .unwrap()
                    .rooms
                    .entry(9)
                    .or_default()
                    .preallocated = Some(1);
                stream
            };
            assert!(
                tokio::time::timeout(Duration::from_millis(200), stream.next())
                    .await
                    .is_err(),
                "{case}"
            );
            assert_eq!(forwards(), usize::from(!granted_first), "{case}");
            assert_eq!(wire.lock().unwrap().rooms[&9].sent, None, "{case}");
            assert_eq!(
                control(&prefill, resume()).await,
                [("ResumeSchedulerReqOutput", true)],
                "{case}"
            );
            let chunks = collect(stream).await;
            assert_eq!(tokens(&chunks), [1000], "{case}");
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some("length"),
                "{case}"
            );
            assert_eq!(forwards(), 1, "{case}");
            assert_eq!(wire.lock().unwrap().rooms[&9].sent, Some(1000), "{case}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wait_pause_drains_a_computed_prefill_under_deferred_allocation_once_its_destination_comes(
) {
    // The scheduler holds a computed prompt until its transfer starts, so a
    // wait pause answers only after the decode engine allocated its
    // destination and its KV went out.
    for depth in [0, 1] {
        let wire = Arc::new(Mutex::new(Wire {
            prefill_ranks: 1,
            ..Wire::default()
        }));
        let prefill = start_ranks_with(
            Layout::Single,
            depth,
            Tiers::DeviceOnly,
            Setup {
                pd: Some(Pd {
                    role: Role::Prefill,
                    wire: wire.clone(),
                }),
                deferred_allocation: true,
                ..Setup::default()
            },
        )
        .await;
        let mut stream = prefill
            .client
            .generate(disaggregated("r", 9, 40, 4))
            .await
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(200), stream.next())
                .await
                .is_err(),
            "depth {depth}"
        );
        let mut pausing = std::pin::pin!(prefill.client.control(pause("wait")));
        assert!(
            tokio::time::timeout(Duration::from_millis(200), &mut pausing)
                .await
                .is_err(),
            "depth {depth}: the pause answered with the prompt waiting"
        );
        assert_eq!(wire.lock().unwrap().rooms[&9].sent, None, "depth {depth}");
        wire.lock()
            .unwrap()
            .rooms
            .entry(9)
            .or_default()
            .preallocated = Some(1);
        let replies = tokio::time::timeout(Duration::from_secs(10), pausing)
            .await
            .unwrap_or_else(|_| panic!("depth {depth}: the pause never answered"))
            .unwrap();
        assert_eq!(
            outcome(replies),
            [("PauseSchedulerReqOutput", true)],
            "depth {depth}"
        );
        assert_eq!(
            wire.lock().unwrap().rooms[&9].sent,
            Some(1000),
            "depth {depth}"
        );
        let chunks = collect(stream).await;
        assert_eq!(tokens(&chunks), [1000], "depth {depth}");
        assert_eq!(
            control(&prefill, resume()).await,
            [("ResumeSchedulerReqOutput", true)],
            "depth {depth}"
        );
    }
}

#[test]
fn a_pd_abort_in_the_submission_round_retires_the_transfer() {
    for layout in [Layout::Single, Layout::Tp(2)] {
        for abort_first in [false, true] {
            let wire = Arc::new(Mutex::new(Wire {
                prefill_ranks: 1,
                ..Wire::default()
            }));
            let add = EngineRequest::Add(Box::new(disaggregated("cancelled", 70, 20, 4)));
            let abort = EngineRequest::Abort(vec!["cancelled".to_owned()]);
            let mut script = vec![Vec::new(); 10];
            script[0] = if abort_first {
                vec![abort, add]
            } else {
                vec![add, abort]
            };
            script[1].push(EngineRequest::Control(Box::new(pause("wait"))));
            let ranks = run_scripted(
                layout,
                1,
                Tiers::DeviceOnly,
                Setup {
                    pd: Some(Pd {
                        role: Role::Decode,
                        wire: wire.clone(),
                    }),
                    ..Setup::default()
                },
                vec![script],
                no_reaction,
            );
            assert!(wire.lock().unwrap().rooms[&70].cancel_pending);
            assert_eq!(
                outcome(ranks[0].replies.clone()),
                [("PauseSchedulerReqOutput", true)]
            );
            for rank in ranks {
                assert_eq!(rank.outcome, Ok(()));
                assert_eq!(rank.released, [("cancelled".to_owned(), 0)]);
                assert_eq!(rank.forwards, 0);
            }
        }
    }
}

/// While Decode waits for Prefill's KV, the transfer poll must leave the
/// scheduler available to a holder serving Prefill's prefix lookup.
#[tokio::test(flavor = "multi_thread")]
async fn a_decode_waiting_for_kv_leaves_the_scheduler_available_during_poll() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    let handle = Arc::new(Mutex::new(None));
    let decode = start_ranks_with(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Decode,
                wire: wire.clone(),
            }),
            scheduler: Some(handle.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _stream = decode
        .client
        .generate(disaggregated("waiting-kv", 70, 20, 4))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while wire
            .lock()
            .unwrap()
            .rooms
            .get(&70)
            .is_none_or(|room| room.preallocated.is_none())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("decode allocated its KV landing pages and waits for them");

    let scheduler = handle.lock().unwrap().clone().unwrap();
    let (observed, available) = tokio::sync::oneshot::channel();
    wire.lock().unwrap().rooms.get_mut(&70).unwrap().on_poll = Some(Box::new(move || {
        let _ = observed.send(scheduler.try_lock().is_some());
    }));
    assert!(
        tokio::time::timeout(Duration::from_secs(5), available)
            .await
            .expect("decode continued polling for KV")
            .unwrap(),
        "PD polling held the scheduler needed by the holder"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_pause_waits_for_pd_retirement_before_releasing_memory() {
    assert_pause_waits_for_pd_retirement("abort").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wait_pause_waits_for_failed_pd_retirement_before_releasing_memory() {
    assert_pause_waits_for_pd_retirement("wait").await;
}

async fn assert_pause_waits_for_pd_retirement(mode: &str) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 2,
        ..Wire::default()
    }));
    wire.lock()
        .unwrap()
        .rooms
        .entry(70)
        .or_default()
        .hold_cancel = true;
    let decode = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Decode,
                wire: wire.clone(),
            }),
            ..Setup::default()
        },
    )
    .await;
    let stream = decode
        .client
        .generate(disaggregated("waiting-kv", 70, 20, 4))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if wire
                .lock()
                .unwrap()
                .rooms
                .get(&70)
                .is_some_and(|room| room.preallocated.is_some())
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("decode allocated its KV landing pages");

    let paused = control(&decode, pause(mode));
    tokio::pin!(paused);
    if mode == "wait" {
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut paused)
                .await
                .is_err()
        );
        wire.lock().unwrap().rooms.get_mut(&70).unwrap().fails = true;
    }
    let chunks = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            response = &mut paused => panic!("pause completed before PD retirement: {response:?}"),
            chunks = collect(stream) => chunks,
        }
    })
    .await
    .expect("Failed ends the output while Stopped is withheld");
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut paused)
            .await
            .is_err()
    );
    if mode == "abort" {
        assert!(wire.lock().unwrap().rooms[&70].cancel_pending);
    }
    // Failed may already forget the request's output state; the scheduler's
    // transfer pin must still prevent its pages from being flushed.
    assert_eq!(
        control(
            &decode,
            ControlRequest::FlushCache(FlushCacheReqInput {
                rid: None,
                http_worker_ipc: None,
            })
        )
        .await,
        [("FlushCacheReqOutput", false)]
    );
    wire.lock().unwrap().rooms.get_mut(&70).unwrap().hold_cancel = false;
    assert_eq!(paused.await, [("PauseSchedulerReqOutput", true)]);
    assert!(tokens(&chunks).is_empty());
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    decode.settle().await;
    for rank in 0..decode.ranks.len() {
        // The fake device reserves the bootstrap token when it allocates
        // landing pages; no decode forward may actually have run.
        assert_eq!(decode.released_on(rank), [("waiting-kv".to_owned(), 1)]);
        assert!(decode.ranks[rank]
            .plans
            .lock()
            .unwrap()
            .iter()
            .all(|(_, rids, _)| rids.is_empty()));
    }
    assert_eq!(
        control(
            &decode,
            ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: Some(vec!["kv_cache".to_owned()]),
            })
        )
        .await,
        [("ReleaseMemoryOccupationReqOutput", true)]
    );
    assert_eq!(
        control(
            &decode,
            ControlRequest::ResumeMemoryOccupation(ResumeMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: Some(vec!["kv_cache".to_owned()]),
            })
        )
        .await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    assert_eq!(
        control(&decode, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    // A fresh request can use the released pages after a new KV transfer.
    {
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.entry(71).or_default();
        room.sent = Some(1000);
        room.sent_by = vec![0, 1];
    }
    assert_eq!(
        tokens(&run(&decode.client, disaggregated("resumed", 71, 20, 3)).await),
        [1000, 1001, 1002]
    );
}

#[test]
fn a_prefill_abort_waits_for_its_outstanding_forward_results() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 2,
        ..Wire::default()
    }));
    wire.lock().unwrap().rooms.insert(
        70,
        WireRoom {
            decode_registered: true,
            preallocated: Some(0),
            ..WireRoom::default()
        },
    );
    let mut script = vec![Vec::new(); 20];
    script[0].push(EngineRequest::Add(Box::new(disaggregated(
        "prefilling",
        70,
        3000,
        4,
    ))));
    script[3].push(EngineRequest::Control(Box::new(pause("abort"))));
    let ranks = run_scripted(
        Layout::Tp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Prefill,
                wire: wire.clone(),
            }),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    assert!(wire.lock().unwrap().rooms[&70].cancel_pending);
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [("PauseSchedulerReqOutput", true)]
    );
    assert_eq!(
        ranks[0].finished,
        [("prefilling".to_owned(), "abort".to_owned())]
    );
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert!(rank.forwards > 0 && rank.forwards < 12);
        assert_eq!(rank.released.len(), 1);
        assert_eq!(rank.released[0].0, "prefilling");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_prefills_on_one_engine_and_decodes_on_the_other() {
    for (prefill_layout, depth) in [
        (Layout::Single, 0),
        (Layout::Single, 1),
        (Layout::Tp(2), 0),
        (Layout::Tp(2), 1),
    ] {
        let (prefill, decode, _wire) =
            start_pd_pair(depth, prefill_layout, Tiers::DeviceOnly, Setup::default()).await;
        // As a gateway does: the same request to both nodes at once.
        let requests: Vec<_> = (0..3)
            .map(|i| disaggregated(&format!("r{i}"), 70 + i, 20 + 300 * i as usize, 4))
            .collect();
        let (prefilled, decoded) = tokio::join!(
            run_all(&prefill.client, requests.clone()),
            run_all(&decode.client, requests)
        );
        for (i, chunks) in prefilled.iter().enumerate() {
            // The prefill node streams only its first token, once the KV
            // reached the decode node.
            assert_eq!(
                tokens(chunks),
                [1000],
                "r{i} at depth {depth} on {prefill_layout:?}"
            );
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some("length")
            );
        }
        for (i, chunks) in decoded.iter().enumerate() {
            // The decode node's output starts with the prefill node's token.
            assert_eq!(
                tokens(chunks),
                [1000, 1001, 1002, 1003],
                "r{i} at depth {depth} on {prefill_layout:?}"
            );
        }
        assert_eq!(prefill.released().len(), 3);
        prefill.settle().await;
        assert_eq!(
            prefill.released_on(prefill.ranks.len() - 1),
            prefill.released()
        );
        assert_eq!(decode.released().len(), 3);
        // Each request's slot was made ready for its first decode.
        let landed = decode.ranks[0].landed.lock().unwrap().clone();
        assert_eq!(landed.len(), 3, "depth {depth}");
        assert!(landed
            .iter()
            .all(|(candidates, slot)| candidates.is_none() && slot.is_some()));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefill_engine_writes_back_what_it_evicts_and_loads_it_back() {
    // Under Host write-back the prefill engine stores nothing to the Host as
    // it caches a prompt; what an admission evicts is written back in the
    // round that evicts it and published on the Host at its acknowledgment.
    // Each prompt takes a dozen rounds or more, so acknowledgments three
    // polls late land before the next admission: the numbers stay the same.
    let three_polls_late: fn(usize) -> usize = |_| 3;
    for (depth, cache_ack_polls) in [
        (0, None),
        (1, None),
        (0, Some(three_polls_late)),
        (1, Some(three_polls_late)),
    ] {
        let (prefill, decode, _wire) = start_pd_pair(
            depth,
            Layout::Single,
            Tiers::HostL2WriteBack,
            Setup {
                cache_ack_polls,
                ..Setup::default()
            },
        )
        .await;
        let case = format!("depth {depth}, delayed {}", cache_ack_polls.is_some());
        // Three 3000-token prompts, 187 full pages and a tail each, on 512
        // Device pages: the third one's admission evicts the first one's
        // last pages. Then the first one is sent again.
        let mut cached = Vec::new();
        let prompts = [("a", 0), ("b", 10_000), ("c", 20_000), ("a-again", 0)];
        for (room, (rid, first)) in (70_u64..).zip(prompts) {
            if rid == "c" {
                // Caching the first two stored nothing to the Host.
                assert_eq!(prefill.cache_ops(CacheOpKind::WriteBack), 0, "{case}");
            }
            let request = TokenizedGenerateReqInput {
                input_ids: Some((first + 1..=first + 3000).collect()),
                ..disaggregated(rid, room, 1, 2)
            };
            let (prefilled, decoded) = tokio::join!(
                run(&prefill.client, request.clone()),
                run(&decode.client, request)
            );
            assert_eq!(tokens(&prefilled), [1000], "{rid} at {case}");
            assert_eq!(tokens(&decoded), [1000, 1001], "{rid} at {case}");
            cached.push(prefilled.last().unwrap().cached_tokens);
        }
        // The eviction's write-backs were acknowledged: the first prompt hits
        // all its full pages again, loading the written-back ones from the
        // Host. Unacknowledged, the Host would hold none of them.
        assert!(prefill.cache_ops(CacheOpKind::WriteBack) > 0, "{case}");
        assert_eq!(prefill.cache_ops(CacheOpKind::LoadBack), 1, "{case}");
        assert_eq!(cached, [0, 0, 0, 187 * 16], "{case}");
    }

    // The device acknowledges nothing until the test opens its gate. While
    // the third prompt's write-backs are unacknowledged, none of the pages
    // they carry is reused from the Host. The first prompt sent again waits
    // for those copies instead of recomputing a shorter prefix. Opening the
    // gate lets it load them back, evicting the second prompt's last pages;
    // the second prompt sent again loads those back too.
    let (prefill, decode, _wire) = start_pd_pair(
        1,
        Layout::Single,
        Tiers::HostL2WriteBack,
        Setup {
            held_cache_acks: true,
            ..Setup::default()
        },
    )
    .await;
    let mut cached = Vec::new();
    let prompts = [
        ("a", 0),
        ("b", 10_000),
        ("c", 20_000),
        ("a-again", 0),
        ("b-again", 10_000),
    ];
    for (room, (rid, first)) in (70_u64..).zip(prompts) {
        let request = TokenizedGenerateReqInput {
            input_ids: Some((first + 1..=first + 3000).collect()),
            ..disaggregated(rid, room, 1, 2)
        };
        let prefilled = prefill.client.generate(request.clone()).await.unwrap();
        let decoded = decode.client.generate(request).await.unwrap();
        if rid == "a-again" {
            assert_eq!(prefill.cache_ops(CacheOpKind::LoadBack), 0);
            assert!(prefill.ranks[0].acknowledged.lock().unwrap().is_empty());
            prefill.ranks[0].ack_gate.open();
        }
        let (prefilled, decoded) = tokio::join!(collect(prefilled), collect(decoded));
        assert_eq!(tokens(&prefilled), [1000], "{rid} held");
        assert_eq!(tokens(&decoded), [1000, 1001], "{rid} held");
        cached.push(prefilled.last().unwrap().cached_tokens);
    }
    // Both repeated prompts reuse all their full pages after the stores land.
    assert_eq!(prefill.cache_ops(CacheOpKind::LoadBack), 2);
    assert_eq!(cached, [0, 0, 0, 187 * 16, 187 * 16]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefill_replica_writes_back_what_it_evicts_on_every_rank() {
    // The test above on mirrored prefill ranks, the odd ones acknowledging
    // every cache op three polls after the even ones. Every rank copies its
    // part of what the replica evicts, and a written-back segment publishes
    // only once every rank holds its acknowledgment.
    for (layout, depth) in [
        (Layout::Tp(2), 0),
        (Layout::TpKvp(2, 2), 0),
        (Layout::TpKvp(2, 2), 1),
        (Layout::TpKvp(4, 2), 0),
    ] {
        let (prefill, decode, _wire) = start_pd_pair(
            depth,
            layout,
            Tiers::HostL2WriteBack,
            Setup {
                cache_ack_polls: Some(|rank| 3 * (rank % 2)),
                ..Setup::default()
            },
        )
        .await;
        let case = format!("{layout:?} at depth {depth}");
        let mut cached = Vec::new();
        let prompts = [("a", 0), ("b", 10_000), ("c", 20_000), ("a-again", 0)];
        for (room, (rid, first)) in (70_u64..).zip(prompts) {
            let request = TokenizedGenerateReqInput {
                input_ids: Some((first + 1..=first + 3000).collect()),
                ..disaggregated(rid, room, 1, 2)
            };
            let (prefilled, decoded) = tokio::join!(
                run(&prefill.client, request.clone()),
                run(&decode.client, request)
            );
            assert_eq!(tokens(&prefilled), [1000], "{rid} on {case}");
            assert_eq!(tokens(&decoded), [1000, 1001], "{rid} on {case}");
            cached.push(prefilled.last().unwrap().cached_tokens);
        }
        prefill.settle().await;
        // A request's release does not wait for its last plan's
        // acknowledgments, which the odd ranks send three polls late.
        let dispatched_ops: usize = [CacheOpKind::WriteBack, CacheOpKind::LoadBack]
            .into_iter()
            .map(|kind| prefill.cache_ops(kind))
            .sum();
        for _ in 0..500 {
            if prefill
                .ranks
                .iter()
                .all(|rank| rank.acknowledged.lock().unwrap().len() == dispatched_ops)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let plans: Vec<Vec<ExecutedPlan>> = prefill
            .ranks
            .iter()
            .map(|rank| rank.plans.lock().unwrap().clone())
            .collect();
        let acknowledged: Vec<Vec<(usize, CacheEventKind, u32)>> = prefill
            .ranks
            .iter()
            .map(|rank| rank.acknowledged.lock().unwrap().clone())
            .collect();
        // The ranks poll in the same rounds, so their poll counts are one
        // timeline: on every rank, the first prompt's load-back comes no
        // earlier than the poll at which the slowest rank acknowledged the
        // write-backs dispatched before it.
        for (rank, rank_plans) in plans.iter().enumerate() {
            let load = rank_plans
                .iter()
                .position(|(_, _, ops)| ops.iter().any(|op| op.kind == CacheOpKind::LoadBack))
                .unwrap_or_else(|| panic!("no load-back on rank {rank}, {case}"));
            let written_back: Vec<u32> = rank_plans[..load]
                .iter()
                .flat_map(|(_, _, ops)| ops)
                .filter(|op| op.kind == CacheOpKind::WriteBack)
                .map(|op| op.op_id)
                .collect();
            let landed = acknowledged
                .iter()
                .flatten()
                .filter(|&&(_, kind, op_id)| {
                    kind == CacheEventKind::WriteBackDone && written_back.contains(&op_id)
                })
                .map(|&(poll, _, _)| poll)
                .max()
                .unwrap_or_else(|| panic!("no write-back before the load on rank {rank}, {case}"));
            assert!(
                rank_plans[load].0 >= landed,
                "rank {rank}, {case}: loaded back at poll {}, written back at poll {landed}",
                rank_plans[load].0
            );
        }
        // Every rank ran the same plans and acknowledged each of their cache
        // ops once.
        let mut dispatched: Vec<u32> = plans[0]
            .iter()
            .flat_map(|(_, _, ops)| ops)
            .map(|op| op.op_id)
            .collect();
        dispatched.sort_unstable();
        for (rank, (rank_plans, rank_acks)) in plans.iter().zip(&acknowledged).enumerate() {
            assert_eq!(rank_plans, &plans[0], "rank {rank}, {case}");
            let mut op_ids: Vec<u32> = rank_acks.iter().map(|&(_, _, op_id)| op_id).collect();
            op_ids.sort_unstable();
            assert_eq!(op_ids, dispatched, "rank {rank}, {case}");
        }
        assert!(prefill.cache_ops(CacheOpKind::WriteBack) > 0, "{case}");
        assert_eq!(prefill.cache_ops(CacheOpKind::LoadBack), 1, "{case}");
        assert_eq!(cached, [0, 0, 0, 187 * 16], "{case}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_transfer_aborts_the_request_on_both_engines() {
    let (prefill, decode, wire) =
        start_pd_pair(1, Layout::Single, Tiers::DeviceOnly, Setup::default()).await;
    wire.lock().unwrap().rooms.entry(5).or_default().fails = true;
    let doomed = disaggregated("doomed", 5, 30, 4);
    let (prefilled, decoded) = tokio::join!(
        run(&prefill.client, doomed.clone()),
        run(&decode.client, doomed)
    );
    for chunks in [prefilled, decoded] {
        assert!(tokens(&chunks).is_empty());
        assert_eq!(
            chunks.last().unwrap().finish_reason.as_deref(),
            Some("abort")
        );
    }
    // A disaggregated engine refuses a request that names no peer.
    let chunks = run(&decode.client, request("lost", 3, budget(2))).await;
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_transfer_failing_on_one_prefill_rank_fails_on_every_rank() {
    // Only the second prefill rank sees the transfer break. The decode
    // engine connects first, so on its own the first rank would go on to
    // prefill; the replica agrees on the failure instead, and the decode
    // engine learns of it from the wire.
    let (prefill, decode, wire) =
        start_pd_pair(1, Layout::Tp(2), Tiers::DeviceOnly, Setup::default()).await;
    wire.lock()
        .unwrap()
        .rooms
        .entry(5)
        .or_default()
        .fails_on_prefill_rank = Some(1);
    let doomed = disaggregated("doomed", 5, 30, 4);
    let decoding = decode.client.generate(doomed.clone()).await.unwrap();
    for _ in 0..500 {
        if wire.lock().unwrap().rooms[&5].preallocated.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(wire.lock().unwrap().rooms[&5].preallocated.is_some());
    let (prefilled, decoded) = tokio::join!(run(&prefill.client, doomed), collect(decoding));
    for chunks in [prefilled, decoded] {
        assert!(tokens(&chunks).is_empty());
        assert_eq!(
            chunks.last().unwrap().finish_reason.as_deref(),
            Some("abort")
        );
    }
    // Both prefill ranks released it without a forward.
    prefill.settle().await;
    assert_eq!(prefill.released_on(0), [("doomed".to_owned(), 0)]);
    assert_eq!(prefill.released_on(1), prefill.released_on(0));

    // Under Host write-back, with the second rank holding back every cache
    // acknowledgment, the transfer breaks on that rank once the doomed
    // prompt's admission has written back what it evicted. Both ranks
    // release the prompt alike, and once the acknowledgments land nothing is
    // pinned or in flight: the cache flushes and serving goes on.
    for layout in [Layout::Tp(2), Layout::TpKvp(2, 2)] {
        let (prefill, decode, wire) = start_pd_pair(
            1,
            layout,
            Tiers::HostL2WriteBack,
            Setup {
                held_cache_acks: true,
                ..Setup::default()
            },
        )
        .await;
        prefill.ranks[0].ack_gate.open();
        // Three 3000-token prompts fill the Device; the third evicts the
        // first one's last pages.
        let prompts = [("a", 0), ("b", 10_000), ("c", 20_000)];
        for (room, (rid, first)) in (70_u64..).zip(prompts) {
            let request = TokenizedGenerateReqInput {
                input_ids: Some((first + 1..=first + 3000).collect()),
                ..disaggregated(rid, room, 1, 2)
            };
            let (prefilled, decoded) = tokio::join!(
                run(&prefill.client, request.clone()),
                run(&decode.client, request)
            );
            assert_eq!(tokens(&prefilled), [1000], "{rid} on {layout:?}");
            assert_eq!(tokens(&decoded), [1000, 1001], "{rid} on {layout:?}");
        }
        let written_back = prefill.cache_ops(CacheOpKind::WriteBack);
        assert!(written_back > 0, "{layout:?}");
        // The doomed prompt's first chunk evicts more. Polling once per
        // forward (FORWARD_TIME) sees that with a dozen chunks to go, and the
        // transfer breaks then.
        let doomed = TokenizedGenerateReqInput {
            input_ids: Some((30_001..=33_500).collect()),
            ..disaggregated("doomed", 90, 1, 2)
        };
        let decoding = decode.client.generate(doomed.clone()).await.unwrap();
        let prefilling = prefill.client.generate(doomed).await.unwrap();
        for _ in 0..5000 {
            if prefill.cache_ops(CacheOpKind::WriteBack) > written_back {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(
            prefill.cache_ops(CacheOpKind::WriteBack) > written_back,
            "{layout:?}"
        );
        wire.lock()
            .unwrap()
            .rooms
            .entry(90)
            .or_default()
            .fails_on_prefill_rank = Some(1);
        let (prefilled, decoded) = tokio::join!(collect(prefilling), collect(decoding));
        for chunks in [prefilled, decoded] {
            assert!(tokens(&chunks).is_empty(), "{layout:?}");
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some("abort"),
                "{layout:?}"
            );
        }
        prefill.settle().await;
        assert!(
            prefill.released_on(0).contains(&("doomed".to_owned(), 0)),
            "{layout:?}"
        );
        assert_eq!(prefill.released_on(1), prefill.released_on(0), "{layout:?}");
        assert!(
            prefill.ranks[1].acknowledged.lock().unwrap().is_empty(),
            "{layout:?}"
        );
        prefill.ranks[1].ack_gate.open();
        let dispatched: usize = [CacheOpKind::WriteBack, CacheOpKind::LoadBack]
            .into_iter()
            .map(|kind| prefill.cache_ops(kind))
            .sum();
        for _ in 0..500 {
            if prefill.ranks[1].acknowledged.lock().unwrap().len() == dispatched {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Both ranks ran the same plans.
        let plans = prefill.ranks[0].plans.lock().unwrap().clone();
        for (rank, member) in prefill.ranks.iter().enumerate() {
            assert_eq!(
                *member.plans.lock().unwrap(),
                plans,
                "rank {rank} on {layout:?}"
            );
            assert_eq!(
                member.acknowledged.lock().unwrap().len(),
                dispatched,
                "rank {rank} on {layout:?}"
            );
        }
        let flush = ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        });
        assert_eq!(
            control(&prefill, flush).await,
            [("FlushCacheReqOutput", true)],
            "{layout:?}"
        );
        let after = disaggregated("after", 91, 30, 2);
        let (prefilled, decoded) = tokio::join!(
            run(&prefill.client, after.clone()),
            run(&decode.client, after)
        );
        assert_eq!(tokens(&prefilled), [1000], "{layout:?}");
        assert_eq!(tokens(&decoded), [1000, 1001], "{layout:?}");
    }
}

fn pause(mode: &str) -> ControlRequest {
    ControlRequest::PauseScheduler(PauseSchedulerReqInput {
        rid: None,
        http_worker_ipc: None,
        mode: mode.to_owned(),
    })
}

fn resume() -> ControlRequest {
    ControlRequest::ResumeScheduler(ResumeSchedulerReqInput {
        rid: None,
        http_worker_ipc: None,
    })
}

/// Each engine's reply: its tag and whether it reports success (or the
/// queried flag).
fn outcome(replies: Vec<ControlOutput>) -> Vec<(&'static str, bool)> {
    replies
        .into_iter()
        .map(|reply| {
            let flag = match &reply {
                ControlOutput::PauseScheduler(r) => r.success,
                ControlOutput::ResumeScheduler(r) => r.success,
                ControlOutput::IsSchedulerPaused(r) => r.is_paused,
                ControlOutput::FlushCache(r) => r.success,
                ControlOutput::UpdateWeightFromDisk(r) => r.success,
                ControlOutput::UpdateWeightsFromDistributed(r) => r.success,
                ControlOutput::ReleaseMemoryOccupation(r) => r.success,
                ControlOutput::ResumeMemoryOccupation(r) => r.success,
                ControlOutput::RebalanceExperts(r) => r.success,
                ControlOutput::IsSleeping(r) => r.is_sleeping,
                ControlOutput::Profile(r) => r.success,
                ControlOutput::ReloadForward(r) => r.success,
                other => panic!("unexpected {}", other.tag()),
            };
            (reply.tag(), flag)
        })
        .collect()
}

async fn control(engine: &Engine, request: ControlRequest) -> Vec<(&'static str, bool)> {
    let tag = request.tag();
    outcome(
        tokio::time::timeout(Duration::from_secs(10), engine.client.control(request))
            .await
            .unwrap_or_else(|_| panic!("no reply to {tag}"))
            .unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wait_pause_answers_once_drained_and_withholds_new_requests() {
    let engine = start_engine(1).await;
    let running = engine
        .client
        .generate(request("r1", 3, budget(40)))
        .await
        .unwrap();
    // The pause answers only after r1 finished.
    let (paused, chunks) = tokio::join!(control(&engine, pause("wait")), collect(running));
    assert_eq!(paused, [("PauseSchedulerReqOutput", true)]);
    assert_eq!(tokens(&chunks).len(), 40);
    assert_eq!(
        control(
            &engine,
            ControlRequest::IsSchedulerPaused(IsSchedulerPausedReqInput {
                rid: None,
                http_worker_ipc: None,
            })
        )
        .await,
        [("IsSchedulerPausedReqOutput", true)]
    );
    // A request arriving while paused waits for the resume.
    let mut withheld = engine
        .client
        .generate(request("r2", 3, budget(3)))
        .await
        .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), withheld.next())
            .await
            .is_err()
    );
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    let mut chunks = Vec::new();
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(10), withheld.next())
        .await
        .unwrap()
    {
        chunks.push(chunk.unwrap());
    }
    assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_forward_reload_drains_runs_once_on_every_rank_and_resumes() {
    let engine = start_ranks(Layout::Tp(2), 1, Tiers::DeviceOnly).await;
    let running = engine
        .client
        .generate(request("r1", 3, budget(40)))
        .await
        .unwrap();
    let reload = ControlRequest::ReloadForward(ReloadForwardReqInput {
        rid: None,
        http_worker_ipc: None,
        mode: "wait".to_owned(),
        modules: None,
        id: Some("tp".to_owned()),
        timeout_s: None,
    });
    // The reload answers only after r1 finished, on the old code.
    let (reloaded, chunks) = tokio::join!(control(&engine, reload), collect(running));
    assert_eq!(reloaded, [("ReloadForwardReqOutput", true)]);
    assert_eq!(tokens(&chunks).len(), 40);
    for rank in &engine.ranks {
        assert_eq!(*rank.device_ops.lock().unwrap(), ["ReloadForwardReqInput"]);
    }
    // It resumed on its own: a new request is served.
    let served = collect(
        engine
            .client
            .generate(request("r2", 3, budget(3)))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(tokens(&served), [1000, 1001, 1002]);
}

#[test]
fn a_reload_runs_once_every_dp_engine_holds_the_same_one() {
    let reload = |id: &str| {
        EngineRequest::Control(Box::new(ControlRequest::ReloadForward(
            ReloadForwardReqInput {
                rid: None,
                http_worker_ipc: None,
                mode: "wait".to_owned(),
                modules: None,
                id: Some(id.to_owned()),
                timeout_s: None,
            },
        )))
    };
    let mut first: Script = vec![Vec::new(); 14];
    let mut second: Script = vec![Vec::new(); 14];
    // Sent to one engine only, it waits there until a resume cancels it.
    first[0].push(reload("lost"));
    first[3].push(EngineRequest::Control(Box::new(resume())));
    // Different reloads at the two heads wait, never fail the loop.
    first[5].push(reload("a"));
    second[5].push(reload("b"));
    first[7].push(EngineRequest::Control(Box::new(resume())));
    second[7].push(EngineRequest::Control(Box::new(resume())));
    // The same one on both runs once on each, in the round both drained.
    first[8].push(reload("both"));
    second[9].push(reload("both"));
    let ranks = run_scripted(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup::default(),
        vec![first, second],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.device_ops, ["ReloadForwardReqInput"]);
    }
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [
            ("ReloadForwardReqOutput", false),
            ("ResumeSchedulerReqOutput", true),
            ("ReloadForwardReqOutput", false),
            ("ResumeSchedulerReqOutput", true),
            ("ReloadForwardReqOutput", true)
        ]
    );
    assert_eq!(
        outcome(ranks[1].replies.clone()),
        [
            ("ReloadForwardReqOutput", false),
            ("ResumeSchedulerReqOutput", true),
            ("ReloadForwardReqOutput", true)
        ]
    );
}

#[test]
fn a_further_nccl_release_waits_for_every_already_sleeping_dp_engine() {
    let release = |tags: &[&str]| {
        EngineRequest::Control(Box::new(ControlRequest::ReleaseMemoryOccupation(
            ReleaseMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: Some(tags.iter().map(|tag| (*tag).to_owned()).collect()),
            },
        )))
    };
    let wake = || {
        EngineRequest::Control(Box::new(ControlRequest::ResumeMemoryOccupation(
            ResumeMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: None,
            },
        )))
    };
    let mut first: Script = vec![Vec::new(); 14];
    let mut second: Script = vec![Vec::new(); 14];
    first[0].push(release(&["kv_cache"]));
    second[0].push(release(&["kv_cache"]));
    // The next release has reached only one engine. A previously completed
    // KV release on the peer does not consent to this new device operation.
    first[3].push(release(&["weights", "nccl"]));
    first[7].push(wake());
    second[7].push(wake());
    first[8].push(EngineRequest::Control(Box::new(resume())));
    second[8].push(EngineRequest::Control(Box::new(resume())));
    let ranks = run_scripted(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            nccl_suspendable: true,
            ..Setup::default()
        },
        vec![first, second],
        no_reaction,
    );
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.device_ops, ["release kv_cache", "resume kv_cache"]);
    }
}

#[test]
fn nccl_resume_waits_for_every_dp_engine() {
    for send_peer in [false, true] {
        let release = || {
            EngineRequest::Control(Box::new(ControlRequest::ReleaseMemoryOccupation(
                ReleaseMemoryOccupationReqInput {
                    transition_id: None,
                    rid: None,
                    http_worker_ipc: None,
                    tags: None,
                },
            )))
        };
        let wake = || {
            EngineRequest::Control(Box::new(ControlRequest::ResumeMemoryOccupation(
                ResumeMemoryOccupationReqInput {
                    transition_id: None,
                    rid: None,
                    http_worker_ipc: None,
                    tags: None,
                },
            )))
        };
        let mut first: Script = vec![Vec::new(); 9];
        let mut second: Script = vec![Vec::new(); 9];
        first[0].push(release());
        second[0].push(release());
        first[3].push(wake());
        if send_peer {
            second[5].push(wake());
        }
        let ranks = run_scripted(
            Layout::Dp(2),
            1,
            Tiers::DeviceOnly,
            Setup {
                nccl_suspendable: true,
                ..Setup::default()
            },
            vec![first, second],
            no_reaction,
        );
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            let expected = if send_peer {
                vec![
                    "release kv_cache,weights,nccl",
                    "resume nccl,weights,kv_cache",
                    "finish memory resume",
                ]
            } else {
                vec!["release kv_cache,weights,nccl"]
            };
            assert_eq!(rank.device_ops, expected);
        }
    }
}

/// A JSON schema the toy vocabulary takes most of a second to compile.
fn slow_schema() -> String {
    let names: Vec<String> = (0..3000).map(|i| format!("p{i}")).collect();
    let properties: serde_json::Map<String, serde_json::Value> = names
        .iter()
        .map(|name| {
            (
                name.clone(),
                serde_json::json!({"type": "string", "pattern": "[ab]{3,9}x"}),
            )
        })
        .collect();
    serde_json::json!({"type": "object", "properties": properties, "required": names}).to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drain_cancels_the_requests_still_compiling_their_grammars() {
    let release = memory_request(true, None, None);
    for (drain, undo) in [
        (pause("wait"), resume()),
        (release, memory_request(false, None, None)),
    ] {
        let engine = start_ranks_with(
            Layout::Single,
            1,
            Tiers::DeviceOnly,
            Setup {
                grammar: true,
                ..Setup::default()
            },
        )
        .await;
        let mut cold = request("cold", 8, budget(6));
        cold.sampling_params.json_schema = Some(slow_schema());
        let stream = engine.client.generate(cold).await.unwrap();
        // The drain arrives while the grammar compiles: the request is not
        // in the scheduler, so the drain must end it rather than answer
        // with it withheld until the resume.
        let tag = drain.tag();
        let drained = control(&engine, drain).await;
        assert_eq!(drained.len(), 1);
        assert!(drained[0].1, "{tag}");
        let chunks = tokio::time::timeout(Duration::from_secs(1), collect(stream))
            .await
            .unwrap_or_else(|_| panic!("{tag} answered while the request still waits"));
        let last = chunks.last().unwrap();
        assert_eq!(last.finish_reason.as_deref(), Some("abort"), "{tag}");
        let details = &last.finish_details.as_ref().unwrap().0;
        assert!(
            details
                .iter()
                .any(|(k, v)| k == "message" && *v == Value::from("Aborted by pause")),
            "{tag}: {details:?}"
        );
        assert!(tokens(&chunks).is_empty());
        assert!(control(&engine, undo).await[0].1);
        // The engine serves on.
        let mut warm = request("warm", 8, budget(2));
        warm.sampling_params.regex = Some("a(b|x)".to_owned());
        assert_eq!(tokens(&run(&engine.client, warm).await), [0, 1]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_pause_aborts_what_runs_and_a_keep_pause_freezes_it() {
    let engine = start_engine(1).await;
    let running = engine
        .client
        .generate(request("r1", 3, budget(100_000)))
        .await
        .unwrap();
    let (paused, chunks) = tokio::join!(control(&engine, pause("abort")), collect(running));
    assert_eq!(paused, [("PauseSchedulerReqOutput", true)]);
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );

    // keep: the request stops where it is and continues after the resume.
    let mut frozen = engine
        .client
        .generate(request("r2", 3, budget(30)))
        .await
        .unwrap();
    let first = tokio::time::timeout(Duration::from_secs(10), frozen.next())
        .await
        .unwrap();
    assert!(first.unwrap().is_ok());
    assert_eq!(
        control(&engine, pause("keep")).await,
        [("PauseSchedulerReqOutput", true)]
    );
    // Drain what was dispatched before the freeze, then nothing moves.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut before = 1;
    while let Ok(Some(chunk)) = tokio::time::timeout(Duration::from_millis(50), frozen.next()).await
    {
        chunk.unwrap();
        before += 1;
    }
    assert!(before < 30, "the request kept running while frozen");
    let load = engine.client.loads()[0];
    assert_eq!(load.num_resident_tokens, Some(3 + before));
    assert_eq!(load.num_waiting_uncached_tokens, Some(0));
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    let mut rest = Vec::new();
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(10), frozen.next())
        .await
        .unwrap()
    {
        rest.push(chunk.unwrap());
    }
    assert_eq!(
        rest.last().unwrap().finish_reason.as_deref(),
        Some("length")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn flushes_and_weight_updates_run_on_every_data_parallel_rank() {
    let engine = start_ranks(Layout::Dp(2), 1, Tiers::DeviceOnly).await;
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    assert_eq!(
        control(&engine, flush).await,
        [("FlushCacheReqOutput", true), ("FlushCacheReqOutput", true)]
    );
    let load = ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
        rid: None,
        http_worker_ipc: None,
        model_path: "/checkpoint".to_owned(),
        load_format: None,
        weight_version: None,
        flush_cache: true,
    });
    assert_eq!(
        control(&engine, load).await,
        [
            ("UpdateWeightFromDiskReqOutput", true),
            ("UpdateWeightFromDiskReqOutput", true)
        ]
    );
    for rank in &engine.ranks[..2] {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            ["UpdateWeightFromDiskReqInput"]
        );
    }
    assert_weight_commits(&engine, &[true]).await;
    // Serving goes on.
    let chunks = run(&engine.client, request("r", 3, budget(2))).await;
    assert_eq!(tokens(&chunks), [1000, 1001]);
}

#[test]
fn different_data_parallel_weight_versions_do_not_change_the_collective_sequence() {
    // Different versions violate the caller's model-consistency contract.
    // They must still complete the same added namespace collectives, even
    // when only one engine reports a local version transition.
    for versions in [["v1", "v2"], ["v2", "v3"]] {
        let scripts = versions
            .iter()
            .enumerate()
            .map(|(rank, version)| {
                let mut script: Script = vec![Vec::new(); 30];
                script[0].push(EngineRequest::Control(Box::new(
                    ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
                        rid: None,
                        http_worker_ipc: None,
                        model_path: format!("/checkpoint-{version}"),
                        load_format: None,
                        weight_version: Some((*version).to_owned()),
                        flush_cache: true,
                    }),
                )));
                script[8].push(EngineRequest::Add(Box::new(request(
                    &format!("after-version-load-{rank}"),
                    1,
                    budget(2),
                ))));
                script
            })
            .collect();
        let ranks = run_scripted(
            Layout::Dp(2),
            1,
            Tiers::L3,
            Setup {
                l3_store: Some(Arc::new(StorageProbe::default())),
                ..Setup::default()
            },
            scripts,
            no_reaction,
        );
        for (rank, result) in ranks.iter().enumerate() {
            assert_eq!(result.outcome, Ok(()), "{versions:?}, DP {rank}");
            assert_eq!(
                outcome(result.replies.clone()),
                [("UpdateWeightFromDiskReqOutput", true)],
                "{versions:?}, DP {rank}"
            );
            assert_eq!(result.device_ops, ["UpdateWeightFromDiskReqInput"]);
            assert_eq!(
                result.weight_load_versions,
                [Some(versions[rank].to_owned())]
            );
            assert_eq!(result.weight_commits, [true]);
            assert_eq!(result.weight_commits, ranks[0].weight_commits);
            assert_scripted_tokens(result, &format!("after-version-load-{rank}"), 2);
        }
    }
}

/// Wait until every rank recorded `expected` weight commits. The reply
/// comes from one rank once the replica agreed; its peers record their own
/// commit right after the same agreement, on their own threads.
async fn assert_weight_commits(engine: &Engine, expected: &[bool]) {
    let settled = tokio::time::timeout(Duration::from_secs(10), async {
        while !engine
            .ranks
            .iter()
            .all(|rank| *rank.weight_commits.lock().unwrap() == expected)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    if settled.is_err() {
        let commits: Vec<Vec<bool>> = engine
            .ranks
            .iter()
            .map(|rank| rank.weight_commits.lock().unwrap().clone())
            .collect();
        panic!("weight commits {commits:?}, expected {expected:?} on every rank");
    }
}

/// Flush until every engine accepts: a request that just finished (or a
/// Host cache op still in flight) refuses a flush for a round or two.
async fn flush_until_idle(engine: &Engine) {
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while control(engine, flush.clone())
            .await
            .iter()
            .any(|(_, ok)| !ok)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the engine did not go idle");
}

fn disk_load() -> ControlRequest {
    ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
        rid: None,
        http_worker_ipc: None,
        model_path: "/checkpoint".to_owned(),
        load_format: None,
        weight_version: None,
        flush_cache: true,
    })
}

async fn controls_on_every_rank(engine: &Engine, request: ControlRequest) -> Vec<ControlOutput> {
    let offsets: Vec<usize> = engine
        .ranks
        .iter()
        .map(|rank| rank.control_replies.lock().unwrap().len())
        .collect();
    let tag = request.reply_tag();
    tokio::time::timeout(Duration::from_secs(10), engine.client.control(request))
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let outputs: Vec<Option<ControlOutput>> = engine
                .ranks
                .iter()
                .zip(&offsets)
                .map(|(rank, &offset)| {
                    rank.control_replies.lock().unwrap()[offset..]
                        .iter()
                        .find(|output| output.tag() == tag)
                        .cloned()
                })
                .collect();
            if outputs.iter().all(Option::is_some) {
                break outputs.into_iter().map(Option::unwrap).collect();
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a mirror did not record its control result")
}

async fn admission_on_every_rank(engine: &Engine) -> Vec<GetAdmissionReqOutput> {
    controls_on_every_rank(
        engine,
        ControlRequest::GetAdmission(GetAdmissionReqInput {
            rid: None,
            http_worker_ipc: None,
        }),
    )
    .await
    .into_iter()
    .map(|output| match output {
        ControlOutput::GetAdmission(output) => output,
        _ => unreachable!(),
    })
    .collect()
}

async fn publication_on_every_rank(
    engine: &Engine,
    query_id: &str,
    input_ids: &[i32],
) -> Vec<GetSharedPrefixPublicationReqOutput> {
    controls_on_every_rank(
        engine,
        ControlRequest::GetSharedPrefixPublication(GetSharedPrefixPublicationReqInput {
            rid: None,
            http_worker_ipc: None,
            query_id: query_id.to_owned(),
            input_ids: input_ids.to_vec(),
            max_prefix_tokens: input_ids.len() as i32 - 1,
        }),
    )
    .await
    .into_iter()
    .map(|output| match output {
        ControlOutput::GetSharedPrefixPublication(output) => output,
        _ => unreachable!(),
    })
    .collect()
}

fn storage_calls(
    engine: &Engine,
    stores: &[Arc<StorageProbe>],
) -> Vec<(usize, usize, usize, usize)> {
    engine
        .ranks
        .iter()
        .zip(stores)
        .map(|(rank, store)| {
            (
                *rank.storage_queries.lock().unwrap(),
                *rank.storage_gets.lock().unwrap(),
                store.puts.lock().unwrap().len(),
                store.removed.lock().unwrap().len(),
            )
        })
        .collect()
}

fn routed_prompt(rid: &str, input_ids: &[i32], dp_rank: Option<i64>) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        input_ids: Some(input_ids.to_vec()),
        data_parallel_rank: dp_rank,
        ..request(rid, input_ids.len(), budget(4))
    }
}

fn agreed_namespace(outputs: &[GetSharedPrefixPublicationReqOutput], version: &str) -> String {
    let namespace = outputs[0].storage_namespace.clone();
    let base = ts_l3::keys::key_prefix("serving", version, "");
    assert!(
        namespace == base || namespace.starts_with(&format!("{base}-g")),
        "{outputs:?}"
    );
    for mirror in outputs {
        assert_eq!(mirror.storage_namespace, namespace);
    }
    namespace
}

async fn wait_for_publication(
    engine: &Engine,
    input_ids: &[i32],
    owners: &[usize],
    namespace: &str,
) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let outputs = publication_on_every_rank(engine, "await-new-put", input_ids).await;
            if owners.iter().all(|&owner| {
                outputs[owner].storage_namespace == namespace
                    && outputs[owner].status == "published"
            }) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the new generation's PUT did not publish on every owner");
}

async fn wait_for_retained_capacity(engine: &Engine, expected: &[GetAdmissionReqOutput]) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let now = admission_on_every_rank(engine).await;
            if now.iter().zip(expected).all(|(now, expected)| {
                now.host_total_blocks == expected.host_total_blocks
                    && now.host_free_blocks == expected.host_free_blocks
            }) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("retired new-generation holds did not drain to the original unsafe capacity");
}

async fn evict_and_restore_from_l3(
    engine: &Engine,
    stores: &[Arc<StorageProbe>],
    input_ids: &[i32],
    dp_rank: Option<i64>,
    owners: &[usize],
    namespace: &str,
    target_keys: &HashSet<String>,
) {
    // Both tiers have 32 virtual blocks. Six independent nine-block prompts
    // evict the target through ordinary cache policy, without clearing the
    // new remote namespace or changing its generation.
    tokio::time::timeout(Duration::from_secs(10), async {
        for churn in 0..6 {
            let start = 10_000 + churn * 1_000;
            let ids: Vec<i32> = (start..start + 129).collect();
            let chunks = run(
                &engine.client,
                routed_prompt(&format!("churn-{dp_rank:?}-{churn}"), &ids, dp_rank),
            )
            .await;
            assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003]);
        }
    })
    .await
    .expect("bounded cache eviction did not finish");
    let before = storage_calls(engine, stores);
    let get_offsets: Vec<usize> = stores
        .iter()
        .map(|store| store.get_keys.lock().unwrap().len())
        .collect();
    let chunks = run(
        &engine.client,
        routed_prompt("restored-from-new-generation", input_ids, dp_rank),
    )
    .await;
    assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003]);
    assert!(chunks.last().unwrap().cached_tokens > 0);
    let after = storage_calls(engine, stores);
    for &owner in owners {
        assert!(after[owner].1 > before[owner].1, "owner {owner} did no GET");
        let keys = stores[owner].get_keys.lock().unwrap();
        let cold = &keys[get_offsets[owner]..];
        assert!(!cold.is_empty());
        assert!(cold
            .iter()
            .flatten()
            .all(|key| { key.starts_with(namespace) && target_keys.contains(key) }));
    }
    for output in publication_on_every_rank(engine, "after-cold-get", input_ids).await {
        assert_eq!(output.storage_namespace, namespace);
    }
}

struct ReleaseStoreGate(Arc<Gate>);

impl Drop for ReleaseStoreGate {
    fn drop(&mut self) {
        *self.0.open.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.0.opened.notify_all();
    }
}

async fn wait_for_store_put(store: &StorageProbe) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while store.puts.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the PUT did not reach the Store");
}

/// Wait for completed requests and Device copies, while permitting the test's
/// native storage jobs to remain held. A response or a fixed number of control
/// rounds does not establish this state on every mirrored rank.
async fn wait_for_storage_only_clear(engine: &Engine) {
    let schedulers: Vec<SharedScheduler> = engine
        .ranks
        .iter()
        .map(|rank| rank.scheduler.lock().unwrap().clone().unwrap())
        .collect();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let schedulers = schedulers.clone();
            // Queue real waiters: try_lock polling can miss every fairness
            // bump while a running native job keeps the event loop busy.
            let ready = tokio::task::spawn_blocking(move || {
                schedulers.iter().all(|scheduler| {
                    // Release this guard before inspecting another mirror;
                    // an event-loop collective may need that mirror's lock.
                    let scheduler = scheduler.lock();
                    let sizes = scheduler.sizes();
                    sizes.allocated_request_slots == 0 && scheduler.can_prepare_storage_clear()
                })
            })
            .await
            .unwrap();
            if ready {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("model requests and Device copies did not retire before the storage-only control");
}

async fn assert_frontend_can_wait(engine: &Engine) {
    engine.ranks[0].frontend_waits.lock().unwrap().clear();
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if engine.ranks[0]
                .frontend_waits
                .lock()
                .unwrap()
                .back()
                .is_some_and(|wait| wait.is_some_and(|duration| !duration.is_zero()))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("terminal or retained storage kept the frontend in polling mode");
}

#[tokio::test(flavor = "multi_thread")]
async fn terminal_and_retained_unsafe_storage_allow_the_idle_frontend_to_wait() {
    for layout in [Layout::Single, Layout::Tp(2)] {
        let remote = Arc::new(MemoryStore::new());
        let stores: Vec<_> = (0..layout.sizes().0)
            .map(|rank| {
                Arc::new(StorageProbe {
                    memory: remote.clone(),
                    failed_put_retirement: Mutex::new((rank == 0).then_some(false)),
                    ..StorageProbe::default()
                })
            })
            .collect();
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::L3,
            Setup {
                l3_stores: stores.clone(),
                ..Setup::default()
            },
        )
        .await;
        let ids: Vec<i32> = (1..=65).collect();
        assert_eq!(
            tokens(
                &run(
                    &engine.client,
                    routed_prompt("before-idle-recovery", &ids, None)
                )
                .await
            ),
            [1000, 1001, 1002, 1003]
        );
        tokio::time::timeout(Duration::from_secs(10), async {
            while stores
                .iter()
                .any(|store| store.put_results.lock().unwrap().is_empty())
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the Store calls did not return their retirement facts");
        assert!(stores[0].put_results.lock().unwrap().contains(&false));
        wait_for_storage_only_clear(&engine).await;
        // A final unretired completion cannot advance on another poll.
        // Waiting for new ingress must be possible even before recovery.
        assert_frontend_can_wait(&engine).await;
        tokio::time::timeout(Duration::from_millis(200), flush_until_idle(&engine))
            .await
            .expect("idle waiting hid a current unsafe operation from clear recovery");
        admission_on_every_rank(&engine).await;
        let retained = admission_on_every_rank(&engine).await;
        for capacity in &retained {
            assert!(capacity.host_free_blocks > 0);
            assert!(capacity.host_free_blocks < capacity.host_total_blocks);
            assert_eq!(capacity.host_free_blocks, retained[0].host_free_blocks);
        }
        // Historical native references still consume physical capacity,
        // but they cannot make ordinary empty rounds spin indefinitely.
        assert_frontend_can_wait(&engine).await;
        let after_wait = admission_on_every_rank(&engine).await;
        for (before, after) in retained.iter().zip(after_wait) {
            assert_eq!(after.host_free_blocks, before.host_free_blocks);
            assert_eq!(after.host_total_blocks, before.host_total_blocks);
        }
        drop(engine);
        assert!(!stores[0].closed.load(Ordering::SeqCst));
        assert!(stores
            .iter()
            .skip(1)
            .all(|store| store.closed.load(Ordering::SeqCst)));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_idle_loop_consumes_late_storage_retirement_without_new_ingress() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let handle = Arc::new(Mutex::new(None));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            l3_clear_cache_drain_timeout: Some(Duration::ZERO),
            scheduler: Some(handle.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("before-idle-late-retirement", &ids, None),
    )
    .await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    flush_until_idle(&engine).await;
    assert_frontend_can_wait(&engine).await;
    let scheduler = handle.lock().unwrap().clone().unwrap();
    let before = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if let Some(scheduler) = scheduler.try_lock_for(Duration::from_millis(100)) {
                break scheduler.storage_stats();
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the idle loop did not hand the scheduler to its observer");
    assert!(before.retained_operations > 0);
    assert!(before.retained_host_blocks > 0);
    assert!(store.put_results.lock().unwrap().is_empty());

    // No generate or control message follows. The bounded idle receive must
    // return on its own so the loop consumes the worker's late completion.
    gate.open();
    tokio::time::timeout(Duration::from_secs(1), async {
        while store.put_results.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the released native PUT did not return");
    let receipt = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if let Some(scheduler) = scheduler.try_lock_for(Duration::from_millis(100)) {
                let stats = scheduler.storage_stats();
                if stats.retained_operations == 0 && stats.held_blocks == 0 {
                    assert_eq!(stats.retained_host_blocks, 0);
                    assert_eq!(stats.operations, 0);
                    break scheduler.shared_prefix_publication(&ids, 64).unwrap();
                }
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("late storage retirement required a new frontend message to advance");
    assert_ne!(receipt.status, "published");
    assert!(!store.memory.keys().is_empty());
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_old_blocked_write_worker_does_not_close_new_generation_read_pressure() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let handle = Arc::new(Mutex::new(None));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            device_pages: Some(33),
            l3_host_blocks: Some(32),
            l3_default_pressure: true,
            l3_store: Some(store.clone()),
            l3_clear_cache_drain_timeout: Some(Duration::ZERO),
            scheduler: Some(handle.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let old_ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("old-blocked-writer", &old_ids, None),
    )
    .await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    flush_until_idle(&engine).await;
    let namespace = agreed_namespace(
        &publication_on_every_rank(&engine, "blocked-writer-new-generation", &old_ids).await,
        "v1",
    );
    let queries_before = store.queries.lock().unwrap().len();
    let target_ids: Vec<i32> = (1001..=1065).collect();
    let target = run(
        &engine.client,
        routed_prompt("new-backup-with-no-write-worker", &target_ids, None),
    )
    .await;
    assert_eq!(tokens(&target), [1000, 1001, 1002, 1003]);
    assert_eq!(target.last().unwrap().cached_tokens, 0);
    let target_keys: HashSet<String> = store.queries.lock().unwrap()[queries_before..]
        .iter()
        .flat_map(|(keys, _)| keys.iter())
        .filter(|key| key.starts_with(&namespace))
        .cloned()
        .collect();
    assert!(!target_keys.is_empty());
    // A separate writer can publish the same immutable objects while this
    // engine's only native write worker remains held by the old generation.
    // Seed the exact keys requested by the real scheduler, through Store API.
    let keys: Vec<String> = target_keys.iter().cloned().collect();
    let mut payload = vec![0x5a_u8; keys.len() * 8];
    let ranges: Vec<Range> = (0..keys.len())
        .map(|key| Range {
            offset: key * 8,
            size: 8,
        })
        .collect();
    let seeded = store
        .memory
        .batch_put_from(
            &keys,
            HostBuffer {
                base: payload.as_mut_ptr() as usize,
                len: payload.len(),
            },
            &ranges,
        )
        .unwrap();
    assert!(seeded.retired && seeded.success.iter().all(|success| *success));
    // The production age high watermark is 500ms. A new backup must reject
    // as retired, rather than sit behind the old worker and close read gates.
    tokio::time::sleep(Duration::from_millis(650)).await;
    let scheduler = handle.lock().unwrap().clone().unwrap();
    let stats = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if let Some(scheduler) = scheduler.try_lock_for(Duration::from_millis(100)) {
                let stats = scheduler.storage_stats();
                if stats.operations == stats.retained_operations {
                    break stats;
                }
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("new backups remained queued behind an old native write");
    assert!(stats.retained_operations > 0);
    assert!(stats.retained_host_blocks > 0);
    assert!(!stats.pressure_gate_closed);
    assert!(store.put_results.lock().unwrap().is_empty());
    let native_queries_before = engine.storage_queries();
    evict_and_restore_from_l3(
        &engine,
        std::slice::from_ref(&store),
        &target_ids,
        None,
        &[0],
        &namespace,
        &target_keys,
    )
    .await;
    assert!(engine.storage_queries() > native_queries_before);
    assert_eq!(store.puts.lock().unwrap().len(), 1);
    assert!(store.put_results.lock().unwrap().is_empty());
    gate.open();
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[test]
fn failed_nonce_preparation_keeps_weight_namespace_metadata_on_the_previous_version() {
    const CHILD: &str = "TS_TEST_NONCE_PREPARATION_EMFILE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "failed_nonce_preparation_keeps_weight_namespace_metadata_on_the_previous_version",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            if child.try_wait().unwrap().is_some() {
                break;
            }
            if std::time::Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!(
                    "isolated nonce failure test timed out:\n{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "isolated nonce failure test failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    // RLIMIT_NOFILE is process-wide, so only this exact isolated test may
    // lower it. Existing sockets stay live; opening the nonce file fails.
    interpreter();
    static ARM_EMFILE: AtomicBool = AtomicBool::new(false);
    fn fail_nonce_after_return_a_load(op: &ControlRequest) {
        let ControlRequest::UpdateWeightFromDisk(request) = op else {
            return;
        };
        if request.weight_version.as_deref() != Some("v1")
            || !ARM_EMFILE.swap(false, Ordering::SeqCst)
        {
            return;
        }
        Python::attach(|py| {
            // Imported before changing the limit; importing cannot itself
            // become the filesystem failure this test intends to observe.
            let resource = py.import("resource").unwrap();
            let nofile = resource.getattr("RLIMIT_NOFILE").unwrap();
            let (_, hard): (i64, i64) = resource
                .call_method1("getrlimit", (&nofile,))
                .unwrap()
                .extract()
                .unwrap();
            resource
                .call_method1("setrlimit", (&nofile, (0_i64, hard)))
                .unwrap();
        });
    }
    struct RestoreNoFile {
        limits: (i64, i64),
        restored: bool,
    }
    impl RestoreNoFile {
        fn restore(&mut self) {
            Python::attach(|py| {
                let resource = py.import("resource").unwrap();
                let nofile = resource.getattr("RLIMIT_NOFILE").unwrap();
                resource
                    .call_method1("setrlimit", (nofile, self.limits))
                    .unwrap();
            });
            self.restored = true;
        }
    }
    impl Drop for RestoreNoFile {
        fn drop(&mut self) {
            if !self.restored {
                Python::attach(|py| {
                    if let Ok(resource) = py.import("resource") {
                        if let Ok(nofile) = resource.getattr("RLIMIT_NOFILE") {
                            let _ = resource.call_method1("setrlimit", (nofile, self.limits));
                        }
                    }
                });
            }
        }
    }
    let limits = Python::attach(|py| {
        let resource = py.import("resource").unwrap();
        let nofile = resource.getattr("RLIMIT_NOFILE").unwrap();
        resource
            .call_method1("getrlimit", (nofile,))
            .unwrap()
            .extract()
            .unwrap()
    });
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let store = Arc::new(StorageProbe {
                failed_put_retirement: Mutex::new(Some(false)),
                ..StorageProbe::default()
            });
            let engine = start_ranks_with(
                Layout::Single,
                1,
                Tiers::L3,
                Setup {
                    l3_store: Some(store.clone()),
                    weight_update_hook: Some(fail_nonce_after_return_a_load),
                    ..Setup::default()
                },
            )
            .await;
            let ids: Vec<i32> = (1..=65).collect();
            run(
                &engine.client,
                routed_prompt("unsafe-a-before-nonce-failure", &ids, None),
            )
            .await;
            tokio::time::timeout(Duration::from_secs(2), async {
                while !store.put_results.lock().unwrap().contains(&false) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("the old A PUT did not report unknown retirement");
            wait_for_storage_only_clear(&engine).await;
            flush_until_idle(&engine).await;
            *store.failed_put_retirement.lock().unwrap() = None;
            let load = |version: &str, flush_cache: bool| {
                ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    model_path: format!("/checkpoint-{version}"),
                    load_format: None,
                    weight_version: Some(version.to_owned()),
                    flush_cache,
                })
            };
            assert_eq!(
                control(&engine, load("v2", true)).await,
                [("UpdateWeightFromDiskReqOutput", true)]
            );
            let previous = ts_l3::keys::key_prefix("serving", "v2", "");
            let mut restore = RestoreNoFile {
                limits,
                restored: false,
            };
            ARM_EMFILE.store(true, Ordering::SeqCst);
            let failed =
                tokio::time::timeout(Duration::from_secs(2), control(&engine, load("v1", true)))
                    .await;
            // Restore before inspecting results or sending any subsequent
            // request, including when an assertion or reply timeout fails.
            restore.restore();
            assert!(!ARM_EMFILE.load(Ordering::SeqCst));
            assert_eq!(
                failed.expect("nonce preparation did not return a bounded failure"),
                [("UpdateWeightFromDiskReqOutput", false)]
            );
            assert_weight_commits(&engine, &[true, false]).await;
            for output in publication_on_every_rank(&engine, "after-failed-nonce", &ids).await {
                assert_eq!(output.storage_namespace, previous);
            }
            assert_eq!(
                control(&engine, load("v1", false)).await,
                [("UpdateWeightFromDiskReqOutput", false)]
            );
            assert_weight_commits(&engine, &[true, false]).await;
            assert_eq!(
                control(&engine, load("v1", true)).await,
                [("UpdateWeightFromDiskReqOutput", true)]
            );
            assert_weight_commits(&engine, &[true, false, true]).await;
            let outputs = publication_on_every_rank(&engine, "after-retried-nonce", &ids).await;
            let actual = agreed_namespace(&outputs, "v1");
            assert_ne!(actual, ts_l3::keys::key_prefix("serving", "v1", ""));
            assert_eq!(
                *engine.ranks[0].weight_load_versions.lock().unwrap(),
                [
                    Some("v2".to_owned()),
                    Some("v1".to_owned()),
                    Some("v1".to_owned())
                ]
            );
            drop(engine);
            assert!(!store.closed.load(Ordering::SeqCst));
        });
}

#[tokio::test(flavor = "multi_thread")]
async fn startup_phases_clear_with_a_budget_while_an_old_put_is_still_running() {
    const IN_FLIGHT_DEPTH: usize = 1;
    for layout in [Layout::Single, Layout::Tp(2)] {
        let gate = Gate::closed();
        let remote = Arc::new(MemoryStore::new());
        let stores: Vec<_> = (0..layout.sizes().0)
            .map(|_| {
                Arc::new(StorageProbe {
                    memory: remote.clone(),
                    put_gate: Some(gate.clone()),
                    ..StorageProbe::default()
                })
            })
            .collect();
        let _release = ReleaseStoreGate(gate.clone());
        let engine = tokio::time::timeout(
            Duration::from_secs(2),
            start_ranks_with(
                layout,
                IN_FLIGHT_DEPTH,
                Tiers::L3,
                Setup {
                    l3_stores: stores.clone(),
                    l3_clear_cache_drain_timeout: Some(Duration::from_millis(40)),
                    startup: vec![
                        startup::Phase {
                            batch: 1,
                            prompt_len: 65,
                        },
                        startup::Phase {
                            batch: 1,
                            prompt_len: 81,
                        },
                    ],
                    ..Setup::default()
                },
            ),
        )
        .await
        .expect("startup waited for a background PUT before entering its clear budget");
        let _release_engine = ReleaseStoreGate(gate.clone());
        let original = ts_l3::keys::key_prefix("serving", "v1", "");
        for (rank, store) in stores.iter().enumerate() {
            let puts = store.puts.lock().unwrap();
            assert!(!puts.is_empty());
            assert!(puts[0].iter().all(|key| key.starts_with(&original)));
            assert!(store.put_results.lock().unwrap().is_empty());
            // Release records the fake device's physical samples, including
            // the extra dispatched step beyond the accepted output budget.
            let physical_samples = (STARTUP_OUTPUT_TOKENS + IN_FLIGHT_DEPTH) as i32;
            assert_eq!(
                engine.released_on(rank),
                [
                    (format!("{}0_0", startup::RID_PREFIX), physical_samples),
                    (format!("{}1_0", startup::RID_PREFIX), physical_samples),
                ]
            );
        }
        let ids: Vec<i32> = (1001..=1065).collect();
        let outputs = publication_on_every_rank(&engine, "after-budgeted-startup", &ids).await;
        assert_ne!(agreed_namespace(&outputs, "v1"), original);
        let capacities = admission_on_every_rank(&engine).await;
        assert!(capacities
            .iter()
            .all(|capacity| capacity.host_free_blocks < capacity.host_total_blocks));
        assert_eq!(
            tokens(
                &tokio::time::timeout(
                    Duration::from_secs(2),
                    run(
                        &engine.client,
                        routed_prompt("after-budgeted-startup", &ids, None),
                    ),
                )
                .await
                .expect("the attached frontend could not serve after startup recovery")
            ),
            [1000, 1001, 1002, 1003]
        );
        assert!(stores
            .iter()
            .all(|store| store.put_results.lock().unwrap().is_empty()));
        gate.open();
        drop(engine);
        assert!(stores
            .iter()
            .all(|store| store.closed.load(Ordering::SeqCst)));
    }
}

fn waiting_reload(id: &str, timeout_s: Option<f64>) -> ControlRequest {
    ControlRequest::ReloadForward(ReloadForwardReqInput {
        rid: None,
        http_worker_ipc: None,
        mode: "wait".to_owned(),
        modules: None,
        id: Some(id.to_owned()),
        timeout_s,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn ending_a_reload_during_storage_drain_restores_forward_progress() {
    for cancel in [false, true] {
        let gate = Gate::closed();
        let remote = Arc::new(MemoryStore::new());
        let stores: Vec<_> = (0..2)
            .map(|_| {
                Arc::new(StorageProbe {
                    memory: remote.clone(),
                    put_gate: Some(gate.clone()),
                    ..StorageProbe::default()
                })
            })
            .collect();
        let engine = start_ranks_with(
            Layout::Tp(2),
            1,
            Tiers::L3,
            Setup {
                l3_stores: stores.clone(),
                ..Setup::default()
            },
        )
        .await;
        let _release = ReleaseStoreGate(gate.clone());
        let old_ids: Vec<i32> = (1..=65).collect();
        run(
            &engine.client,
            routed_prompt("before-ended-reload", &old_ids, None),
        )
        .await;
        for store in &stores {
            wait_for_store_put(store).await;
        }
        wait_for_storage_only_clear(&engine).await;
        let reloaded = {
            let reload = control(
                &engine,
                waiting_reload("ends-while-draining", (!cancel).then_some(0.05)),
            );
            tokio::pin!(reload);
            let observe_wait = async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                // The drain has no model or device-copy work left. These two
                // complete rounds let reload readiness reach the clear gate,
                // where the still-running native PUT prevents normal purging.
                admission_on_every_rank(&engine).await;
                admission_on_every_rank(&engine).await;
                for rank in &engine.ranks {
                    assert!(rank.device_ops.lock().unwrap().is_empty());
                }
                assert!(stores
                    .iter()
                    .all(|store| store.put_results.lock().unwrap().is_empty()));
            };
            tokio::select! {
                output = &mut reload => panic!("reload ended before its storage-drain wait: {output:?}"),
                () = observe_wait => {}
            }
            if cancel {
                assert_eq!(
                    control(&engine, resume()).await,
                    [("ResumeSchedulerReqOutput", true)]
                );
            }
            tokio::time::timeout(Duration::from_secs(1), &mut reload)
                .await
                .expect("the expired or cancelled reload did not reply")
        };
        assert_eq!(reloaded, [("ReloadForwardReqOutput", false)]);
        let next_ids: Vec<i32> = (1001..=1065).collect();
        let chunks = tokio::time::timeout(
            Duration::from_secs(2),
            run(
                &engine.client,
                routed_prompt("after-ended-reload", &next_ids, None),
            ),
        )
        .await
        .expect("an ended reload left cache clearing frozen");
        assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003]);
        for rank in &engine.ranks {
            assert!(rank.device_ops.lock().unwrap().is_empty());
            assert!(rank.weight_commits.lock().unwrap().is_empty());
        }
        assert!(stores
            .iter()
            .all(|store| store.put_results.lock().unwrap().is_empty()));
        gate.open();
        drop(engine);
        assert!(stores
            .iter()
            .all(|store| store.closed.load(Ordering::SeqCst)));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_weight_load_refused_after_storage_drain_started_restores_forward_progress() {
    let gate = Gate::closed();
    let remote = Arc::new(MemoryStore::new());
    let stores: Vec<_> = (0..2)
        .map(|_| {
            Arc::new(StorageProbe {
                memory: remote.clone(),
                put_gate: Some(gate.clone()),
                ..StorageProbe::default()
            })
        })
        .collect();
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_stores: stores.clone(),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let old_ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("before-late-weight-refusal", &old_ids, None),
    )
    .await;
    for store in &stores {
        wait_for_store_put(store).await;
    }
    wait_for_storage_only_clear(&engine).await;
    let loaded = {
        let load = control(
            &engine,
            ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
                rid: None,
                http_worker_ipc: None,
                model_path: "/checkpoint-v2".to_owned(),
                load_format: None,
                weight_version: Some("v2".to_owned()),
                flush_cache: true,
            }),
        );
        tokio::pin!(load);
        let refuse_after_ready = async {
            tokio::time::timeout(Duration::from_millis(200), async {
                while !engine
                    .ranks
                    .iter()
                    .all(|rank| rank.weight_load_checks.load(Ordering::SeqCst) > 0)
                {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("the weight load never passed its initial prerequisite check");
            // A complete later control round proves the first successful
            // prerequisite check has already yielded from the clear gate.
            admission_on_every_rank(&engine).await;
            admission_on_every_rank(&engine).await;
            // Only one owner changes its prerequisites. Every mirror must
            // remove the deferred load and release the clear-wait freeze.
            engine.ranks[1]
                .weight_load_refused
                .store(true, Ordering::SeqCst);
        };
        let (loaded, ()) = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(&mut load, refuse_after_ready)
        })
        .await
        .expect("the deferred weight load did not reply after its refusal");
        loaded
    };
    assert_eq!(loaded, [("UpdateWeightFromDiskReqOutput", false)]);
    for rank in &engine.ranks {
        assert!(rank.weight_load_checks.load(Ordering::SeqCst) >= 2);
        assert!(rank.device_ops.lock().unwrap().is_empty());
        assert!(rank.weight_commits.lock().unwrap().is_empty());
    }
    let next_ids: Vec<i32> = (1001..=1065).collect();
    let chunks = tokio::time::timeout(
        Duration::from_secs(2),
        run(
            &engine.client,
            routed_prompt("after-late-weight-refusal", &next_ids, None),
        ),
    )
    .await
    .expect("a refused deferred weight load left cache clearing frozen");
    assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003]);
    assert!(stores
        .iter()
        .all(|store| store.put_results.lock().unwrap().is_empty()));
    gate.open();
    drop(engine);
    assert!(stores
        .iter()
        .all(|store| store.closed.load(Ordering::SeqCst)));
}

#[tokio::test(flavor = "multi_thread")]
async fn retained_unsafe_storage_does_not_prevent_a_forward_reload_from_becoming_ready() {
    let remote = Arc::new(MemoryStore::new());
    let stores = vec![
        Arc::new(StorageProbe {
            memory: remote.clone(),
            failed_put_retirement: Mutex::new(Some(false)),
            ..StorageProbe::default()
        }),
        Arc::new(StorageProbe {
            memory: remote,
            ..StorageProbe::default()
        }),
    ];
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_stores: stores.clone(),
            ..Setup::default()
        },
    )
    .await;
    let old_ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("before-retained-reload", &old_ids, None),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while stores
            .iter()
            .any(|store| store.put_results.lock().unwrap().is_empty())
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the original owners did not finish their native calls");
    assert!(stores[0].put_results.lock().unwrap().contains(&false));
    wait_for_storage_only_clear(&engine).await;
    flush_until_idle(&engine).await;
    *stores[0].failed_put_retirement.lock().unwrap() = None;
    admission_on_every_rank(&engine).await;
    let retained = admission_on_every_rank(&engine).await;
    assert!(retained.iter().all(|capacity| {
        capacity.host_free_blocks > 0 && capacity.host_free_blocks < capacity.host_total_blocks
    }));
    assert_eq!(retained[0].host_free_blocks, retained[1].host_free_blocks);
    let reloaded = tokio::time::timeout(
        Duration::from_secs(1),
        control(&engine, waiting_reload("retained-storage", Some(0.2))),
    )
    .await
    .expect("historical unsafe storage prevented reload readiness");
    assert_eq!(reloaded, [("ReloadForwardReqOutput", true)]);
    for rank in &engine.ranks {
        assert_eq!(*rank.device_ops.lock().unwrap(), ["ReloadForwardReqInput"]);
        assert!(rank.weight_commits.lock().unwrap().is_empty());
    }
    wait_for_retained_capacity(&engine, &retained).await;
    let next_ids: Vec<i32> = (1001..=1065).collect();
    let chunks = tokio::time::timeout(
        Duration::from_secs(2),
        run(
            &engine.client,
            routed_prompt("after-retained-reload", &next_ids, None),
        ),
    )
    .await
    .expect("serving did not resume after a reload with retained storage");
    assert_eq!(tokens(&chunks), [1000, 1001, 1002, 1003]);
    drop(engine);
    assert!(!stores[0].closed.load(Ordering::SeqCst));
    assert!(stores[1].closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_healthy_pending_put_drains_without_blocking_controls_or_rotating_the_namespace() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    assert_eq!(
        tokens(&run(&engine.client, routed_prompt("healthy-writer", &ids, None)).await),
        [1000, 1001, 1002, 1003]
    );
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    let namespace = ts_l3::keys::key_prefix("serving", "v1", "");
    let flush_finished = AtomicBool::new(false);
    let flush = async {
        let output = tokio::time::timeout(
            Duration::from_secs(2),
            control(
                &engine,
                ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }),
            ),
        )
        .await
        .expect("healthy flush did not finish after the native call retired");
        flush_finished.store(true, Ordering::SeqCst);
        output
    };
    let release = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        tokio::time::timeout(Duration::from_millis(100), admission_on_every_rank(&engine))
            .await
            .expect("waiting for storage blocked the control event loop");
        assert!(store.put_results.lock().unwrap().is_empty());
        assert!(!flush_finished.load(Ordering::SeqCst));
        gate.open();
    };
    let (flushed, ()) = tokio::join!(flush, release);
    assert_eq!(flushed, [("FlushCacheReqOutput", true)]);
    assert!(!store.put_results.lock().unwrap().is_empty());
    assert_eq!(*store.removed.lock().unwrap(), [format!("{namespace}_")]);
    assert!(store.memory.keys().is_empty());
    for output in publication_on_every_rank(&engine, "healthy-after-flush", &ids).await {
        assert_eq!(output.storage_namespace, namespace);
        assert_ne!(output.status, "published");
    }
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.host_free_blocks, capacity.host_total_blocks);
    }
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn configured_clear_drain_budgets_choose_between_waiting_and_isolating_healthy_io() {
    for (layout, budgets, release_after) in [
        (Layout::Single, vec![Duration::ZERO], None),
        (Layout::Single, vec![Duration::from_millis(40)], None),
        (
            Layout::Single,
            vec![Duration::from_millis(300)],
            Some(Duration::from_millis(100)),
        ),
        (
            Layout::Tp(2),
            vec![Duration::ZERO, Duration::from_millis(300)],
            None,
        ),
    ] {
        let gate = Gate::closed();
        let remote = Arc::new(MemoryStore::new());
        let stores: Vec<_> = (0..layout.sizes().0)
            .map(|_| {
                Arc::new(StorageProbe {
                    memory: remote.clone(),
                    put_gate: Some(gate.clone()),
                    ..StorageProbe::default()
                })
            })
            .collect();
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::L3,
            Setup {
                l3_stores: stores.clone(),
                l3_clear_cache_drain_timeouts: budgets.clone(),
                ..Setup::default()
            },
        )
        .await;
        let _release = ReleaseStoreGate(gate.clone());
        let ids: Vec<i32> = (1..=65).collect();
        run(
            &engine.client,
            routed_prompt("before-configured-clear", &ids, None),
        )
        .await;
        for store in &stores {
            wait_for_store_put(store).await;
        }
        wait_for_storage_only_clear(&engine).await;
        let original = ts_l3::keys::key_prefix("serving", "v1", "");
        let started = std::time::Instant::now();
        let flush = control(
            &engine,
            ControlRequest::FlushCache(FlushCacheReqInput {
                rid: None,
                http_worker_ipc: None,
            }),
        );
        if let Some(release_after) = release_after {
            let flush_finished = AtomicBool::new(false);
            let flush = async {
                let result = tokio::time::timeout(Duration::from_secs(2), flush)
                    .await
                    .expect("configured healthy drain did not finish after source retirement");
                flush_finished.store(true, Ordering::SeqCst);
                result
            };
            let release = async {
                tokio::time::sleep(release_after).await;
                tokio::time::timeout(Duration::from_millis(100), admission_on_every_rank(&engine))
                    .await
                    .expect("the configured drain blocked the event loop");
                assert!(!flush_finished.load(Ordering::SeqCst));
                assert!(stores
                    .iter()
                    .all(|store| store.put_results.lock().unwrap().is_empty()));
                gate.open();
            };
            let (flushed, ()) = tokio::join!(flush, release);
            assert!(flushed.iter().all(|(_, success)| *success));
            for output in publication_on_every_rank(&engine, "configured-normal-clear", &ids).await
            {
                assert_eq!(output.storage_namespace, original);
            }
            for store in &stores {
                assert_eq!(*store.removed.lock().unwrap(), [format!("{original}_")]);
            }
            for capacity in admission_on_every_rank(&engine).await {
                assert_eq!(capacity.host_free_blocks, capacity.host_total_blocks);
            }
        } else {
            let flushed = tokio::time::timeout(Duration::from_millis(200), flush)
                .await
                .unwrap_or_else(|_| panic!("clear did not honor owner budgets {budgets:?}"));
            assert!(flushed.iter().all(|(_, success)| *success));
            if budgets.iter().all(|budget| !budget.is_zero()) {
                assert!(started.elapsed() >= Duration::from_millis(20));
            }
            assert!(stores
                .iter()
                .all(|store| store.put_results.lock().unwrap().is_empty()));
            let outputs =
                publication_on_every_rank(&engine, "configured-isolated-clear", &ids).await;
            let namespace = agreed_namespace(&outputs, "v1");
            assert_ne!(namespace, original);
            let capacities = admission_on_every_rank(&engine).await;
            for capacity in &capacities {
                assert!(capacity.host_free_blocks < capacity.host_total_blocks);
                assert_eq!(capacity.host_free_blocks, capacities[0].host_free_blocks);
            }
            // A DP/replica copy of the same request may have already purged
            // the safe new generation; it can never purge the held prefix.
            assert!(stores.iter().all(|store| {
                store
                    .removed
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|prefix| prefix == &format!("{namespace}_"))
            }));
            gate.open();
        }
        drop(engine);
        assert!(stores
            .iter()
            .all(|store| store.closed.load(Ordering::SeqCst)));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn weight_operations_keep_their_order_and_load_once_after_async_storage_drain() {
    let gate = Gate::closed();
    let remote = Arc::new(MemoryStore::new());
    let stores: Vec<_> = (0..2)
        .map(|_| {
            Arc::new(StorageProbe {
                memory: remote.clone(),
                put_gate: Some(gate.clone()),
                ..StorageProbe::default()
            })
        })
        .collect();
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_stores: stores.clone(),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("before-weight-drain", &ids, None),
    )
    .await;
    for store in &stores {
        wait_for_store_put(store).await;
    }
    wait_for_storage_only_clear(&engine).await;
    let first_finished = AtomicBool::new(false);
    let second_finished = AtomicBool::new(false);
    let first = async {
        let output = tokio::time::timeout(
            Duration::from_secs(2),
            control(
                &engine,
                ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    model_path: "/checkpoint-v2".to_owned(),
                    load_format: None,
                    weight_version: Some("v2".to_owned()),
                    flush_cache: true,
                }),
            ),
        )
        .await
        .expect("the first queued weight update did not finish");
        first_finished.store(true, Ordering::SeqCst);
        output
    };
    let second = async {
        tokio::time::sleep(Duration::from_millis(10)).await;
        // A different wire kind can enter while the first request waits;
        // EngineClient serializes requests of the same kind itself.
        let output = tokio::time::timeout(
            Duration::from_secs(2),
            control(
                &engine,
                ControlRequest::UpdateWeightsFromDistributed(
                    UpdateWeightsFromDistributedReqInput {
                        rid: None,
                        http_worker_ipc: None,
                        names: vec!["weight".to_owned()],
                        dtype_names: vec!["float32".to_owned()],
                        shapes: vec![vec![1]],
                        group_name: "weight_update_group".to_owned(),
                        weight_version: Some("v3".to_owned()),
                        flush_cache: true,
                    },
                ),
            ),
        )
        .await
        .expect("the subsequent queued weight update did not finish");
        second_finished.store(true, Ordering::SeqCst);
        output
    };
    let release = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        tokio::time::timeout(Duration::from_millis(100), admission_on_every_rank(&engine))
            .await
            .expect("weight-update storage drain blocked the event loop");
        assert!(!first_finished.load(Ordering::SeqCst));
        assert!(!second_finished.load(Ordering::SeqCst));
        for rank in &engine.ranks {
            assert!(rank.device_ops.lock().unwrap().is_empty());
            assert!(rank.weight_commits.lock().unwrap().is_empty());
        }
        gate.open();
    };
    let (first, second, ()) = tokio::join!(first, second, release);
    assert_eq!(first, [("UpdateWeightFromDiskReqOutput", true)]);
    assert_eq!(second, [("UpdateWeightsFromDistributedReqOutput", true)]);
    assert_weight_commits(&engine, &[true, true]).await;
    for rank in &engine.ranks {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            [
                "UpdateWeightFromDiskReqInput",
                "UpdateWeightsFromDistributedReqInput"
            ]
        );
        assert_eq!(
            *rank.weight_load_versions.lock().unwrap(),
            [Some("v2".to_owned()), Some("v3".to_owned())]
        );
    }
    let namespace = ts_l3::keys::key_prefix("serving", "v3", "");
    for output in publication_on_every_rank(&engine, "after-ordered-weight-drain", &ids).await {
        assert_eq!(output.storage_namespace, namespace);
    }
    drop(engine);
    assert!(stores
        .iter()
        .all(|store| store.closed.load(Ordering::SeqCst)));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_healthy_put_that_outlasts_the_clear_budget_is_isolated_without_waiting_forever() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    run(
        &engine.client,
        routed_prompt("slow-healthy-writer", &ids, None),
    )
    .await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    let started = std::time::Instant::now();
    assert_eq!(
        tokio::time::timeout(
            Duration::from_secs(2),
            control(
                &engine,
                ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }),
            ),
        )
        .await
        .expect("clear waited indefinitely for a healthy but stalled native call"),
        [("FlushCacheReqOutput", true)]
    );
    assert!(started.elapsed() >= Duration::from_millis(400));
    assert!(store.put_results.lock().unwrap().is_empty());
    assert!(store.removed.lock().unwrap().is_empty());
    let before = publication_on_every_rank(&engine, "slow-put-isolated", &ids).await;
    let namespace = agreed_namespace(&before, "v1");
    let original = ts_l3::keys::key_prefix("serving", "v1", "");
    assert_ne!(namespace, original);
    for capacity in admission_on_every_rank(&engine).await {
        assert!(capacity.host_free_blocks < capacity.host_total_blocks);
    }
    gate.open();
    tokio::time::timeout(Duration::from_secs(10), async {
        while store.put_results.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the released old PUT did not return");
    assert!(store
        .memory
        .keys()
        .iter()
        .all(|key| key.starts_with(&original)));
    for output in publication_on_every_rank(&engine, "slow-put-late-result", &ids).await {
        assert_eq!(output.storage_namespace, namespace);
        assert_ne!(output.status, "published");
    }
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn returning_to_a_weight_version_with_old_unsafe_io_isolates_its_old_remote_objects() {
    let store = Arc::new(StorageProbe::default());
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            ..Setup::default()
        },
    )
    .await;
    let original_ids: Vec<i32> = (1..=65).collect();
    let original = ts_l3::keys::key_prefix("serving", "v1", "");
    run(
        &engine.client,
        routed_prompt("published-before-recovery", &original_ids, None),
    )
    .await;
    wait_for_publication(&engine, &original_ids, &[0], &original).await;
    let old_keys = store.memory.keys();
    assert!(!old_keys.is_empty());
    let finished = store.put_results.lock().unwrap().len();
    *store.failed_put_retirement.lock().unwrap() = Some(false);
    let unsafe_ids: Vec<i32> = (1001..=1065).collect();
    run(
        &engine.client,
        routed_prompt("unretired-before-weight-change", &unsafe_ids, None),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while !store.put_results.lock().unwrap()[finished..].contains(&false) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the old weight namespace did not receive its unsafe result");
    wait_for_storage_only_clear(&engine).await;
    flush_until_idle(&engine).await;
    *store.failed_put_retirement.lock().unwrap() = None;
    let load = |version: &str| {
        ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
            rid: None,
            http_worker_ipc: None,
            model_path: format!("/checkpoint-{version}"),
            load_format: None,
            weight_version: Some(version.to_owned()),
            flush_cache: true,
        })
    };
    assert_eq!(
        control(&engine, load("v2")).await,
        [("UpdateWeightFromDiskReqOutput", true)]
    );
    assert_eq!(
        control(&engine, load("v1")).await,
        [("UpdateWeightFromDiskReqOutput", true)]
    );
    assert_weight_commits(&engine, &[true, true]).await;
    assert!(store
        .memory
        .batch_exists(&old_keys)
        .unwrap()
        .iter()
        .all(|exists| *exists));
    let outputs =
        publication_on_every_rank(&engine, "returned-weight-version", &original_ids).await;
    let returned = agreed_namespace(&outputs, "v1");
    assert_ne!(returned, original);
    assert!(outputs.iter().all(|output| output.status != "published"));
    let queries_before = store.queries.lock().unwrap().len();
    let gets_before = store.get_keys.lock().unwrap().len();
    let restored = run(
        &engine.client,
        routed_prompt("recompute-after-return", &original_ids, None),
    )
    .await;
    assert_eq!(tokens(&restored), [1000, 1001, 1002, 1003]);
    assert_eq!(restored.last().unwrap().cached_tokens, 0);
    assert_eq!(store.get_keys.lock().unwrap().len(), gets_before);
    {
        let queries = store.queries.lock().unwrap();
        assert!(queries.len() > queries_before);
        assert!(queries[queries_before..]
            .iter()
            .flat_map(|(keys, _)| keys)
            .all(|key| key.starts_with(&returned)));
    }
    wait_for_publication(&engine, &original_ids, &[0], &returned).await;
    drop(engine);
    assert!(!store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_keep_pause_allows_an_already_running_put_to_publish() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    run(&engine.client, routed_prompt("paused-writer", &ids, None)).await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    assert_eq!(
        control(&engine, pause("keep")).await,
        [("PauseSchedulerReqOutput", true)]
    );
    gate.open();
    let namespace = ts_l3::keys::key_prefix("serving", "v1", "");
    wait_for_publication(&engine, &ids, &[0], &namespace).await;
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_non_storage_flush_refusal_keeps_an_existing_backup_attached() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            ..Setup::default()
        },
    )
    .await;
    let _release = ReleaseStoreGate(gate.clone());
    let ids: Vec<i32> = (1..=65).collect();
    run(&engine.client, routed_prompt("existing-backup", &ids, None)).await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;
    let previous_stores = engine.cache_ops(CacheOpKind::WriteBack);
    *engine.ranks[0].ack_gate.open.lock().unwrap() = false;
    let pending_ids: Vec<i32> = (1001..=1065).collect();
    run(
        &engine.client,
        routed_prompt("unretired-device-copy", &pending_ids, None),
    )
    .await;
    assert!(engine.cache_ops(CacheOpKind::WriteBack) > previous_stores);
    assert_eq!(
        tokio::time::timeout(
            Duration::from_secs(2),
            control(
                &engine,
                ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }),
            ),
        )
        .await
        .expect("non-storage flush refusal did not return"),
        [("FlushCacheReqOutput", false)]
    );
    gate.open();
    let namespace = ts_l3::keys::key_prefix("serving", "v1", "");
    wait_for_publication(&engine, &ids, &[0], &namespace).await;
    assert!(store.removed.lock().unwrap().is_empty());
    engine.ranks[0].ack_gate.open();
    flush_until_idle(&engine).await;
    drop(engine);
    assert!(store.closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_single_unsafe_owner_preserves_host_holds_and_restores_l3_in_a_new_generation() {
    for layout in [Layout::Tp(2), Layout::TpKvp(2, 2)] {
        let late = Gate::closed();
        let remote = Arc::new(MemoryStore::new());
        let stores = vec![
            Arc::new(StorageProbe {
                memory: remote.clone(),
                failed_put_retirement: Mutex::new(Some(false)),
                ..StorageProbe::default()
            }),
            Arc::new(StorageProbe {
                memory: remote.clone(),
                put_gate: Some(late.clone()),
                ..StorageProbe::default()
            }),
        ];
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::L3,
            Setup {
                device_pages: Some(33),
                l3_host_blocks: Some(32),
                l3_stores: stores.clone(),
                ..Setup::default()
            },
        )
        .await;
        struct Release(Arc<Gate>);
        impl Drop for Release {
            fn drop(&mut self) {
                self.0.open();
            }
        }
        let _release = Release(late.clone());
        let old_ids: Vec<i32> = (1..=65).collect();
        let warm_new_ids: Vec<i32> = (1001..=1065).collect();
        let target_ids: Vec<i32> = (2001..=2065).collect();
        assert_eq!(
            tokens(&run(&engine.client, routed_prompt("old-weights", &old_ids, None)).await),
            [1000, 1001, 1002, 1003]
        );
        tokio::time::timeout(Duration::from_secs(10), async {
            while stores[0].put_results.lock().unwrap().is_empty()
                || stores[1].puts.lock().unwrap().is_empty()
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("both owners must reach their old Store PUT");
        assert!(stores[0]
            .put_results
            .lock()
            .unwrap()
            .iter()
            .all(|retired| !retired));
        assert!(stores[1].put_results.lock().unwrap().is_empty());
        let old_namespace = ts_l3::keys::key_prefix("serving", "v1", "");

        wait_for_storage_only_clear(&engine).await;
        tokio::time::timeout(Duration::from_millis(200), flush_until_idle(&engine))
            .await
            .expect("current unsafe I/O should recover without waiting for the drain deadline");
        // The first following round consumes the recovery's queued-cancel
        // reports. Measure permanent holds after those safe tickets retire.
        admission_on_every_rank(&engine).await;
        let retained = admission_on_every_rank(&engine).await;
        for mirror in &retained {
            assert!(mirror.success);
            assert!(mirror.host_free_blocks > 0, "{layout:?}: {mirror:?}");
            assert!(mirror.host_free_blocks < mirror.host_total_blocks);
            assert_eq!(mirror.host_free_blocks, retained[0].host_free_blocks);
            assert_eq!(mirror.host_total_blocks, retained[0].host_total_blocks);
        }
        let first = publication_on_every_rank(&engine, "first-generation", &old_ids).await;
        let first_namespace = agreed_namespace(&first, "v1");
        assert_ne!(first_namespace, old_namespace);
        assert!(stores
            .iter()
            .all(|store| store.removed.lock().unwrap().is_empty()));
        // Historical holds do not poison the new generation. With no current
        // work left, the next clear purges it without rotating again.
        flush_until_idle(&engine).await;
        let second = publication_on_every_rank(&engine, "second-generation", &old_ids).await;
        assert_eq!(agreed_namespace(&second, "v1"), first_namespace);
        let second_capacity = admission_on_every_rank(&engine).await;
        for (before, after) in retained.iter().zip(second_capacity) {
            assert_eq!(before.host_free_blocks, after.host_free_blocks);
        }
        assert!(stores.iter().all(|store| {
            store.removed.lock().unwrap().last() == Some(&format!("{first_namespace}_"))
        }));
        // Only the old call is uncertain. The backend can service new jobs.
        *stores[0].failed_put_retirement.lock().unwrap() = None;
        let load = ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
            rid: None,
            http_worker_ipc: None,
            model_path: "/checkpoint-v2".to_owned(),
            load_format: None,
            weight_version: Some("v2".to_owned()),
            flush_cache: true,
        });
        assert!(control(&engine, load).await.iter().all(|(_, ok)| *ok));
        assert_weight_commits(&engine, &[true]).await;
        let switched = publication_on_every_rank(&engine, "after-switch", &old_ids).await;
        let namespace = agreed_namespace(&switched, "v2");
        assert!(switched.iter().all(|output| output.status != "published"));
        let fresh = run(
            &engine.client,
            routed_prompt("new-weights-while-old-write-is-held", &warm_new_ids, None),
        )
        .await;
        assert_eq!(tokens(&fresh), [1000, 1001, 1002, 1003]);
        assert_eq!(fresh.last().unwrap().cached_tokens, 0);
        for output in publication_on_every_rank(&engine, "blocked-new-backup", &warm_new_ids).await
        {
            assert_ne!(output.status, "published");
        }

        // The healthy worker is still in the old native call. Once released,
        // its late result keeps the old keys. Best-effort backups rejected
        // while that worker was full are not replayed automatically.
        late.open();
        let schedulers: Vec<SharedScheduler> = engine
            .ranks
            .iter()
            .map(|rank| rank.scheduler.lock().unwrap().clone().unwrap())
            .collect();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let schedulers = schedulers.clone();
                // Queue real waiters: a mirror without the frontend never
                // waits idle, so it hands its scheduler only to a queued
                // locker at its per-round fairness bump, never to try_lock.
                let retired = tokio::task::spawn_blocking(move || {
                    schedulers.iter().all(|scheduler| {
                        let stats = scheduler.lock().storage_stats();
                        // Every owner's native result has reached agreement:
                        // the old mixed-retirement ticket is now quarantined.
                        stats.quarantined > 0 && stats.operations == stats.retained_operations
                    })
                })
                .await
                .unwrap();
                if retired {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the old native PUT completion did not reach the scheduler");
        let put_offsets: Vec<usize> = stores
            .iter()
            .map(|store| store.puts.lock().unwrap().len())
            .collect();
        // A distinct prefill after actual worker retirement is a new backup
        // opportunity. It must publish normally on every owner.
        let fresh = run(
            &engine.client,
            routed_prompt("new-weights-after-old-write-retired", &target_ids, None),
        )
        .await;
        assert_eq!(tokens(&fresh), [1000, 1001, 1002, 1003]);
        assert_eq!(fresh.last().unwrap().cached_tokens, 0);
        wait_for_publication(&engine, &target_ids, &[0, 1], &namespace).await;
        assert!(remote
            .keys()
            .iter()
            .any(|key| key.starts_with(&old_namespace)));
        assert!(stores[1].puts.lock().unwrap()[0]
            .iter()
            .all(|key| key.starts_with(&old_namespace)));
        let mut target_keys = HashSet::new();
        for (owner, store) in stores.iter().enumerate() {
            let puts = store.puts.lock().unwrap();
            let new: Vec<_> = puts[put_offsets[owner]..]
                .iter()
                .flatten()
                .filter(|key| key.starts_with(&namespace))
                .cloned()
                .collect();
            assert!(!new.is_empty(), "owner {owner} did no new-generation PUT");
            target_keys.extend(new);
        }
        for output in publication_on_every_rank(&engine, "old-late-receipt", &old_ids).await {
            assert_eq!(output.storage_namespace, namespace);
            assert_ne!(output.status, "published");
        }
        evict_and_restore_from_l3(
            &engine,
            &stores,
            &target_ids,
            None,
            &[0, 1],
            &namespace,
            &target_keys,
        )
        .await;
        // The current generation is healthy even though old sources remain
        // unsafe. Normal clear must purge this namespace and keep its name.
        wait_for_storage_only_clear(&engine).await;
        flush_until_idle(&engine).await;
        wait_for_retained_capacity(&engine, &retained).await;
        for output in
            publication_on_every_rank(&engine, "healthy-generation-cleared", &target_ids).await
        {
            assert_eq!(output.storage_namespace, namespace);
        }
        assert!(stores.iter().all(|store| {
            store.removed.lock().unwrap().last() == Some(&format!("{namespace}_"))
        }));
        engine.settle().await;
        assert_eq!(engine.released_on(0), engine.released_on(1));
        drop(engine);
        assert!(stores[1].closed.load(Ordering::SeqCst));
        assert!(!stores[0].closed.load(Ordering::SeqCst));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn unequal_data_parallel_host_capacity_keeps_new_l3_generations_and_forwards_in_step() {
    let remote = Arc::new(MemoryStore::new());
    let stores = vec![
        Arc::new(StorageProbe {
            memory: remote.clone(),
            failed_put_retirement: Mutex::new(Some(false)),
            ..StorageProbe::default()
        }),
        Arc::new(StorageProbe {
            memory: remote,
            ..StorageProbe::default()
        }),
    ];
    let engine = start_ranks_with(
        Layout::Dp(2),
        1,
        Tiers::L3,
        Setup {
            device_pages: Some(33),
            l3_host_blocks: Some(32),
            l3_stores: stores.clone(),
            ..Setup::default()
        },
    )
    .await;
    let old_ids: Vec<i32> = (1..=65).collect();
    assert_eq!(
        tokens(
            &run(
                &engine.client,
                routed_prompt("old-on-dp0", &old_ids, Some(0))
            )
            .await
        ),
        [1000, 1001, 1002, 1003]
    );
    tokio::time::timeout(Duration::from_secs(10), async {
        while stores[0].put_results.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("DP rank 0 must receive its unretired PUT result");
    assert!(stores[0]
        .put_results
        .lock()
        .unwrap()
        .iter()
        .all(|retired| !retired));
    assert!(stores[1].puts.lock().unwrap().is_empty());
    assert!(engine.released_on(1).is_empty());
    wait_for_storage_only_clear(&engine).await;
    tokio::time::timeout(Duration::from_millis(200), flush_until_idle(&engine))
        .await
        .expect("current unsafe I/O should recover without the drain deadline");
    admission_on_every_rank(&engine).await;
    let retained = admission_on_every_rank(&engine).await;
    assert_eq!(retained[0].host_total_blocks, retained[1].host_total_blocks);
    assert!(retained[0].host_free_blocks > 0);
    assert!(retained[0].host_free_blocks < retained[1].host_free_blocks);
    assert_eq!(retained[1].host_free_blocks, retained[1].host_total_blocks);
    let original = ts_l3::keys::key_prefix("serving", "v1", "");
    let recovered = publication_on_every_rank(&engine, "unequal-dp-recovered", &old_ids).await;
    let recovered_namespace = agreed_namespace(&recovered, "v1");
    assert_ne!(recovered_namespace, original);
    // DP engines can receive the broadcast flush in different rounds. A
    // peer's later copy may already purge the new safe prefix, but the old
    // unsafe namespace must never be deleted by either engine.
    assert!(stores.iter().all(|store| {
        store
            .removed
            .lock()
            .unwrap()
            .iter()
            .all(|prefix| prefix == &format!("{recovered_namespace}_"))
    }));
    let removed_before: Vec<usize> = stores
        .iter()
        .map(|store| store.removed.lock().unwrap().len())
        .collect();
    flush_until_idle(&engine).await;
    let cleared = publication_on_every_rank(&engine, "unequal-dp-safe-clear", &old_ids).await;
    assert_eq!(agreed_namespace(&cleared, "v1"), recovered_namespace);
    for (store, offset) in stores.iter().zip(removed_before) {
        let removed = store.removed.lock().unwrap();
        assert!(removed.len() > offset);
        assert!(removed[offset..]
            .iter()
            .all(|prefix| prefix == &format!("{recovered_namespace}_")));
    }
    for (before, after) in retained.iter().zip(admission_on_every_rank(&engine).await) {
        assert_eq!(before.host_free_blocks, after.host_free_blocks);
    }
    *stores[0].failed_put_retirement.lock().unwrap() = None;
    let load = ControlRequest::UpdateWeightFromDisk(UpdateWeightFromDiskReqInput {
        rid: None,
        http_worker_ipc: None,
        model_path: "/checkpoint-v2".to_owned(),
        load_format: None,
        weight_version: Some("v2".to_owned()),
        flush_cache: true,
    });
    assert_eq!(
        control(&engine, load).await,
        [
            ("UpdateWeightFromDiskReqOutput", true),
            ("UpdateWeightFromDiskReqOutput", true)
        ]
    );
    assert_weight_commits(&engine, &[true]).await;
    let outputs = publication_on_every_rank(&engine, "unequal-dp-after-switch", &old_ids).await;
    let namespace = agreed_namespace(&outputs, "v2");
    assert!(outputs.iter().all(|output| output.status != "published"));
    let after_switch = admission_on_every_rank(&engine).await;
    for (before, after) in retained.iter().zip(after_switch) {
        assert_eq!(before.host_free_blocks, after.host_free_blocks);
    }
    for rank in 0..2 {
        let peer = 1 - rank;
        let idle_before = engine.idle_forwards(peer);
        let start = 1001 + rank as i32 * 1000;
        let target_ids: Vec<i32> = (start..start + 65).collect();
        let put_offset = stores[rank].puts.lock().unwrap().len();
        let fresh = run(
            &engine.client,
            routed_prompt(&format!("new-on-dp{rank}"), &target_ids, Some(rank as i64)),
        )
        .await;
        assert_eq!(tokens(&fresh), [1000, 1001, 1002, 1003]);
        assert_eq!(fresh.last().unwrap().cached_tokens, 0);
        wait_for_publication(&engine, &target_ids, &[rank], &namespace).await;
        let target_keys: HashSet<String> = stores[rank].puts.lock().unwrap()[put_offset..]
            .iter()
            .flatten()
            .filter(|key| key.starts_with(&namespace))
            .cloned()
            .collect();
        assert!(!target_keys.is_empty());
        evict_and_restore_from_l3(
            &engine,
            &stores,
            &target_ids,
            Some(rank as i64),
            &[rank],
            &namespace,
            &target_keys,
        )
        .await;
        assert!(engine.idle_forwards(peer) > idle_before);
    }
    for output in publication_on_every_rank(&engine, "unequal-dp-old-receipt", &old_ids).await {
        assert_eq!(output.storage_namespace, namespace);
        assert_ne!(output.status, "published");
    }
    wait_for_storage_only_clear(&engine).await;
    flush_until_idle(&engine).await;
    wait_for_retained_capacity(&engine, &retained).await;
    for output in
        publication_on_every_rank(&engine, "healthy-dp-generation-cleared", &old_ids).await
    {
        assert_eq!(output.storage_namespace, namespace);
    }
    assert!(stores
        .iter()
        .all(|store| { store.removed.lock().unwrap().last() == Some(&format!("{namespace}_")) }));
    drop(engine);
    assert!(stores[1].closed.load(Ordering::SeqCst));
    assert!(!stores[0].closed.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_weight_flush_commits_nothing_and_can_be_retried() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Dp(2), Layout::Pp(2)] {
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::HostL2,
            Setup {
                held_cache_acks: true,
                ..Setup::default()
            },
        )
        .await;
        assert_eq!(
            tokens(&run(&engine.client, request("warm", 65, budget(2))).await),
            [1000, 1001]
        );
        for _ in 0..500 {
            if engine.cache_ops(CacheOpKind::WriteBack) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(engine.cache_ops(CacheOpKind::WriteBack) > 0);
        // A write-back in flight refuses the flush, so no rank loads.
        let refused = control(&engine, disk_load()).await;
        assert_eq!(refused.len(), layout.sizes().2);
        assert!(refused.iter().all(|(_, success)| !success));
        for rank in &engine.ranks {
            assert!(rank.device_ops.lock().unwrap().is_empty());
            assert!(rank.weight_commits.lock().unwrap().is_empty());
        }
        // The untouched weights keep serving.
        assert_eq!(
            tokens(&run(&engine.client, request("after-refusal", 3, budget(2))).await),
            [1000, 1001]
        );
        for rank in &engine.ranks {
            rank.ack_gate.open();
        }
        flush_until_idle(&engine).await;
        assert!(control(&engine, disk_load())
            .await
            .iter()
            .all(|(_, success)| *success));
        assert_weight_commits(&engine, &[true]).await;
        assert_eq!(
            tokens(&run(&engine.client, request("after-retry", 3, budget(2))).await),
            [1000, 1001]
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_refused_by_any_rank_runs_on_none_and_can_be_retried() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Dp(2), Layout::Pp(2)] {
        // Every rank refuses, or only rank zero while its peers are ready:
        // a ready peer must not start loading without it.
        let refusals: [fn(usize) -> bool; 2] = [|_| true, |rank| rank == 0];
        for refused in refusals {
            let engine = start_ranks_with(
                layout,
                1,
                Tiers::DeviceOnly,
                Setup {
                    weight_load_refused: Some(refused),
                    ..Setup::default()
                },
            )
            .await;
            run(&engine.client, request("warm", 65, budget(2))).await;
            let replies = control(&engine, disk_load()).await;
            assert_eq!(replies.len(), layout.sizes().2);
            assert!(replies.iter().all(|(_, success)| !success));
            for rank in &engine.ranks {
                assert!(rank.device_ops.lock().unwrap().is_empty());
                assert!(rank.weight_commits.lock().unwrap().is_empty());
            }
            // The refusal came before the load's flush: the prefix cache
            // still serves the warm prompt (on the one engine that took it).
            let one_engine = layout.sizes().2 == 1;
            let chunks = run(&engine.client, request("after-refusal", 65, budget(2))).await;
            assert_eq!(tokens(&chunks), [1000, 1001]);
            if one_engine {
                assert!(chunks.last().unwrap().cached_tokens > 0, "{layout:?}");
            }
            for rank in &engine.ranks {
                rank.weight_load_refused.store(false, Ordering::SeqCst);
            }
            // The retry's flush can race the request that just finished; a
            // refused flush loads and commits nothing, so send it again.
            tokio::time::timeout(Duration::from_secs(10), async {
                while control(&engine, disk_load())
                    .await
                    .iter()
                    .any(|(_, success)| !success)
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the retried load never succeeded");
            assert_weight_commits(&engine, &[true]).await;
            // An admitted load flushes as asked.
            let chunks = run(&engine.client, request("after-retry", 65, budget(2))).await;
            assert_eq!(tokens(&chunks), [1000, 1001]);
            assert_eq!(chunks.last().unwrap().cached_tokens, 0, "{layout:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_weight_load_is_committed_as_invalid_on_every_rank() {
    for layout in [Layout::Dp(2), Layout::Tp(2), Layout::Pp(2)] {
        let engine = start_ranks_with(
            layout,
            1,
            Tiers::DeviceOnly,
            Setup {
                weight_update_failure_rank: Some(1),
                ..Setup::default()
            },
        )
        .await;
        let replies = control(&engine, disk_load()).await;
        assert_eq!(replies.len(), layout.sizes().2);
        assert!(replies
            .iter()
            .all(|(tag, success)| { *tag == "UpdateWeightFromDiskReqOutput" && !success }));
        assert_weight_commits(&engine, &[false]).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_released_pd_engine_refuses_requests_until_it_wakes() {
    let (prefill, decode, _wire) =
        start_pd_pair(1, Layout::Single, Tiers::DeviceOnly, Setup::default()).await;
    let release = memory_request(true, None, None);
    assert_eq!(
        control(&decode, release).await,
        [("ReleaseMemoryOccupationReqOutput", true)]
    );
    // Its transfer would name memory that is gone: an abort, not a wait.
    let refused = run(&decode.client, disaggregated("asleep", 90, 20, 4)).await;
    let last = refused.last().unwrap();
    assert_eq!(last.finish_reason.as_deref(), Some("abort"));
    let message = last.finish_details.as_ref().unwrap().0[1].1.clone();
    assert_eq!(
        message,
        "PD engine is releasing or has released its GPU memory; retry after \
         resume_memory_occupation"
            .into()
    );
    let wake = memory_request(false, None, None);
    assert_eq!(
        control(&decode, wake).await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    let request = disaggregated("awake", 91, 20, 4);
    let (prefilled, decoded) = tokio::join!(
        run(&prefill.client, request.clone()),
        run(&decode.client, request)
    );
    assert_eq!(
        prefilled.last().unwrap().finish_reason.as_deref(),
        Some("length")
    );
    assert_eq!(tokens(&decoded).len(), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_is_released_after_the_drain_and_resumed_in_reverse_order() {
    let engine = start_engine(1).await;
    let release = memory_request(true, None, None);
    let running = engine
        .client
        .generate(request("r1", 3, budget(20)))
        .await
        .unwrap();
    let (released, chunks) = tokio::join!(control(&engine, release), collect(running));
    assert_eq!(released, [("ReleaseMemoryOccupationReqOutput", true)]);
    assert_eq!(tokens(&chunks).len(), 20);
    let sleeping = ControlRequest::IsSleeping(IsSleepingReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    assert_eq!(
        control(&engine, sleeping.clone()).await,
        [("IsSleepingReqOutput", true)]
    );
    // A pause cannot undo a release.
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", false)]
    );
    let wake = memory_request(false, None, None);
    assert_eq!(
        control(&engine, wake).await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    assert_eq!(
        control(&engine, sleeping).await,
        [("IsSleepingReqOutput", false)]
    );
    assert_eq!(
        *engine.ranks[0].device_ops.lock().unwrap(),
        ["release kv_cache,weights", "resume weights,kv_cache"]
    );
    let profile = ControlRequest::Profile(ProfileReq {
        rid: None,
        http_worker_ipc: None,
        kind: PROFILE_START,
        output_dir: None,
        start_step: None,
        num_steps: Some(3),
        activities: None,
        profile_by_stage: false,
        with_stack: None,
        record_shapes: None,
        profile_id: None,
    });
    assert_eq!(
        control(&engine, profile).await,
        [("ProfileReqOutput", true)]
    );
    let chunks = run(&engine.client, request("r2", 3, budget(2))).await;
    assert_eq!(tokens(&chunks), [1000, 1001]);
}

fn memory_request(release: bool, tags: Option<&[&str]>, id: Option<&str>) -> ControlRequest {
    let tags = tags.map(|tags| tags.iter().map(|tag| (*tag).to_owned()).collect());
    let transition_id = id.map(str::to_owned);
    if release {
        ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
            rid: None,
            transition_id,
            http_worker_ipc: None,
            tags,
        })
    } else {
        ControlRequest::ResumeMemoryOccupation(ResumeMemoryOccupationReqInput {
            rid: None,
            transition_id,
            http_worker_ipc: None,
            tags,
        })
    }
}

fn memory_transition(release: bool, tags: Option<&[&str]>) -> EngineRequest {
    EngineRequest::Control(Box::new(memory_request(release, tags, None)))
}

#[path = "serving/test_memory_saver.rs"]
mod test_memory_saver;

#[test]
fn memory_release_waits_for_the_retirement_batch_queued_by_the_last_forward() {
    let sleeping = || {
        EngineRequest::Control(Box::new(ControlRequest::IsSleeping(IsSleepingReqInput {
            rid: None,
            http_worker_ipc: None,
        })))
    };
    let mut script = vec![Vec::new(); 8];
    script[0].push(add("early", 10, 3, 1));
    script[0].push(EngineRequest::Add(Box::new(request("r", 3, budget(2)))));
    script[0].push(EngineRequest::Add(Box::new(request("s", 3, budget(2)))));
    // A weights-only release exercises drain itself without a cache clear.
    script[0].push(EngineRequest::Control(Box::new(
        ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
            transition_id: None,
            rid: None,
            http_worker_ipc: None,
            tags: Some(vec!["weights".to_owned()]),
        }),
    )));
    // Consecutive releases queue two fences. The slower rank retires
    // "early" in round 4 and the final batch in round 5. Even though the
    // inputs crossed both commits, each fence gets its first poll in
    // the very next round. Delaying that poll would miss the round 6 query.
    script[2].push(sleeping());
    script[4].push(sleeping());
    script[6].push(sleeping());
    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            replay_ack_polls: Some(|rank| 1 + 3 * rank),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    let rank = &ranks[0];
    assert_scripted_tokens(rank, "early", 1);
    assert_scripted_tokens(rank, "r", 2);
    assert_scripted_tokens(rank, "s", 2);
    assert!(rank.cache_ops.is_empty());
    assert_eq!(rank.device_ops, ["release weights"]);
    assert_eq!(
        outcome(rank.replies.clone()),
        [
            ("IsSleepingReqOutput", false),
            ("IsSleepingReqOutput", false),
            ("ReleaseMemoryOccupationReqOutput", true),
            ("IsSleepingReqOutput", true),
        ]
    );
}

#[test]
fn dp_memory_release_waits_for_every_rank_to_pause_and_drain() {
    let release = memory_request(true, None, None);
    for peer_pause in [pause("wait"), release.clone()] {
        let peer_releases = matches!(&peer_pause, ControlRequest::ReleaseMemoryOccupation(_));
        let mut busy = vec![Vec::new(); 340];
        busy[0].push(EngineRequest::Add(Box::new(request(
            "busy",
            3,
            budget(300),
        ))));
        busy[10].push(EngineRequest::Control(Box::new(peer_pause)));
        let mut idle = vec![Vec::new(); 340];
        idle[2].push(EngineRequest::Control(Box::new(release.clone())));
        let ranks = run_scripted(
            Layout::Dp(2),
            0,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![busy, idle],
            no_reaction,
        );
        for rank in &ranks {
            assert!(rank.outcome.is_ok(), "{:?}", rank.outcome);
            assert!(outcome(rank.replies.clone()).iter().all(|(_, ok)| *ok));
        }
        assert_eq!(
            ranks[0].finished,
            [("busy".to_owned(), "length".to_owned())]
        );
        assert!(ranks[0].forwards >= 300);
        // Every real forward still has its peer's device participation,
        // including the rounds after the idle rank requested its release.
        assert_eq!(ranks[1].idle_forwards, ranks[0].forwards);
        assert_eq!(ranks[1].device_ops, ["release kv_cache,weights"]);
        assert_eq!(
            outcome(ranks[0].replies.clone()),
            [(
                if peer_releases {
                    "ReleaseMemoryOccupationReqOutput"
                } else {
                    "PauseSchedulerReqOutput"
                },
                true
            )]
        );
        assert_eq!(
            outcome(ranks[1].replies.clone()),
            [("ReleaseMemoryOccupationReqOutput", true)]
        );
    }
}

#[test]
fn dp_memory_release_waits_for_an_idle_peer_to_pause() {
    let mut peer = vec![Vec::new(); 60];
    peer[12].push(EngineRequest::Add(Box::new(request(
        "later",
        3,
        budget(20),
    ))));
    let mut releasing = vec![Vec::new(); 60];
    releasing[2].push(EngineRequest::Control(Box::new(memory_request(
        true, None, None,
    ))));
    let ranks = run_scripted(
        Layout::Dp(2),
        0,
        Tiers::DeviceOnly,
        Setup::default(),
        vec![peer, releasing],
        no_reaction,
    );
    for rank in &ranks {
        assert!(rank.outcome.is_ok(), "{:?}", rank.outcome);
        assert!(
            rank.device_ops.is_empty(),
            "an unpaused peer prevents release"
        );
        assert!(rank.replies.is_empty());
    }
    assert_eq!(
        ranks[0].finished,
        [("later".to_owned(), "length".to_owned())]
    );
    assert_eq!(ranks[1].idle_forwards, ranks[0].forwards);
}

#[test]
fn dp_memory_resume_waits_for_every_rank_and_region_before_forwarding() {
    for (nccl, wake_peer) in [(false, false), (false, true), (true, false), (true, true)] {
        let health: Vec<_> = (0..2)
            .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
            .collect();
        let mut scripts = vec![vec![Vec::new(); 90]; 2];
        for (rank, script) in scripts.iter_mut().enumerate() {
            script[0].push(memory_transition(true, None));
            let mut wake = vec![(4 + rank * 16, "weights"), (8 + rank * 22, "kv_cache")];
            if nccl {
                wake.insert(0, (2, "nccl"));
            }
            for (round, tag) in wake {
                if rank == 1 && tag == "kv_cache" && !wake_peer {
                    continue;
                }
                script[round].push(memory_transition(false, Some(&[tag])));
            }
        }
        scripts[0][5].push(EngineRequest::Add(Box::new(request(
            "awake",
            3,
            budget(40),
        ))));
        let ranks = run_scripted(
            Layout::Dp(2),
            0,
            Tiers::DeviceOnly,
            Setup {
                nccl_suspendable: nccl,
                health: health.clone(),
                ..Setup::default()
            },
            scripts,
            no_reaction,
        );
        for member in &health {
            let snapshot = member.snapshot();
            assert_eq!(snapshot.lifecycle, HealthLifecycle::Maintenance);
            // Initial serving and release use two epochs; a full restore
            // and scripted shutdown use two more. Blocked rounds add none.
            assert_eq!(
                snapshot.epoch,
                if wake_peer { 4 } else { 2 },
                "nccl={nccl}, wake_peer={wake_peer}: peer memory must keep health in maintenance"
            );
        }
        for rank in &ranks {
            assert!(rank.outcome.is_ok(), "{:?}", rank.outcome);
            assert!(outcome(rank.replies.clone()).iter().all(|(_, ok)| *ok));
        }
        for (rank, result) in ranks.iter().enumerate() {
            let mut expected = if nccl {
                vec!["release kv_cache,weights,nccl", "resume nccl"]
            } else {
                vec!["release kv_cache,weights"]
            };
            expected.push("resume weights");
            if rank == 0 || wake_peer {
                expected.push("resume kv_cache");
            }
            if nccl && wake_peer {
                expected.push("finish memory resume");
            }
            assert_eq!(result.device_ops, expected);
        }
        assert_eq!(ranks[1].idle_forwards, ranks[0].forwards);
        if wake_peer {
            assert_eq!(
                ranks[0].finished,
                [("awake".to_owned(), "length".to_owned())]
            );
            assert!(ranks[0].forwards >= 40);
        } else {
            assert!(ranks[0].finished.is_empty());
            assert_eq!(ranks[0].forwards, 0);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_release_waits_for_the_host_stores_in_flight() {
    // The devices hold every cache acknowledgment until the test opens their
    // gates; then the odd ranks of a mirrored replica acknowledge three polls
    // late. Under write-through a finished request's prefix is stored to the
    // Host; under write-back, what the third of three 3000-token prompts
    // evicts of the first one. Either way the KV cache cannot be cleared, nor
    // released, until the stores land.
    for layout in [
        Layout::Single,
        Layout::Tp(2),
        Layout::TpKvp(2, 2),
        Layout::Dp(2),
    ] {
        for (tiers, prompts) in [
            (Tiers::HostL2, &[("r1", 0, 65)][..]),
            (
                Tiers::HostL2WriteBack,
                &[("a", 0, 3000), ("b", 10_000, 3000), ("c", 20_000, 3000)][..],
            ),
        ] {
            let write_back = matches!(tiers, Tiers::HostL2WriteBack);
            let case = format!("{layout:?}, write-back {write_back}");
            let num_engines = layout.sizes().2;
            let engine = start_ranks_with(
                layout,
                1,
                tiers,
                Setup {
                    cache_ack_polls: Some(|rank| 3 * (rank % 2)),
                    held_cache_acks: true,
                    ..Setup::default()
                },
            )
            .await;
            for &(rid, first, len) in prompts {
                let chunks = run(
                    &engine.client,
                    TokenizedGenerateReqInput {
                        input_ids: Some((first + 1..=first + len).collect()),
                        data_parallel_rank: Some(0),
                        ..request(rid, 1, budget(2))
                    },
                )
                .await;
                assert_eq!(tokens(&chunks), [1000, 1001], "{rid} on {case}");
            }
            for _ in 0..500 {
                if engine.cache_ops(CacheOpKind::WriteBack) > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(engine.cache_ops(CacheOpKind::WriteBack) > 0, "{case}");
            // The final streamed token can reach the client before a mirror
            // finishes that round. Start the release experiment only after
            // the model requests retired and all mirrors dispatched the same
            // held Host writes. Other DP replicas own independent requests.
            let mirrored = layout.sizes().1;
            let host_ops = |rank: usize| -> Vec<u32> {
                engine.ranks[rank]
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .flat_map(|(_, _, operations)| operations)
                    .filter(|operation| operation.kind == CacheOpKind::WriteBack)
                    .map(|operation| operation.op_id)
                    .collect()
            };
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let expected_ops = host_ops(0);
                    if (0..mirrored).all(|rank| {
                        let released = engine.released_on(rank);
                        released.len() == prompts.len()
                            && released
                                .iter()
                                .zip(prompts)
                                .all(|((rid, _), (expected, _, _))| rid == expected)
                            && host_ops(rank) == expected_ops
                    }) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("Host-store preconditions did not settle on {case}"));
            for rank in &engine.ranks {
                assert!(rank.acknowledged.lock().unwrap().is_empty(), "{case}");
            }
            let release =
                ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
                    transition_id: None,
                    rid: None,
                    http_worker_ipc: None,
                    tags: Some(vec!["kv_cache".to_owned()]),
                });
            let mut release = std::pin::pin!(engine.client.control(release));
            assert!(
                tokio::time::timeout(Duration::from_millis(200), release.as_mut())
                    .await
                    .is_err(),
                "released with Host stores in flight on {case}"
            );
            for rank in &engine.ranks {
                assert!(rank.device_ops.lock().unwrap().is_empty(), "{case}");
                rank.ack_gate.open();
            }
            let released = tokio::time::timeout(Duration::from_secs(10), release)
                .await
                .unwrap_or_else(|_| {
                    let progress: Vec<_> = engine
                        .ranks
                        .iter()
                        .enumerate()
                        .map(|(rank, member)| {
                            (
                                rank,
                                engine.released_on(rank),
                                host_ops(rank),
                                member.acknowledged.lock().unwrap().clone(),
                                member.device_ops.lock().unwrap().clone(),
                            )
                        })
                        .collect();
                    panic!("no reply after Host gates opened on {case}: {progress:?}");
                })
                .unwrap();
            assert_eq!(
                outcome(released),
                vec![("ReleaseMemoryOccupationReqOutput", true); num_engines],
                "{case}"
            );
            let wake = ControlRequest::ResumeMemoryOccupation(ResumeMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: Some(vec!["kv_cache".to_owned()]),
            });
            assert_eq!(
                control(&engine, wake).await,
                vec![("ResumeMemoryOccupationReqOutput", true); num_engines],
                "{case}"
            );
            // The first prompt is served exactly after the wake. Under
            // write-through it hits its full pages on the Host. Under
            // write-back the Host holds only the first prompt's last pages,
            // which continued a prefix the cleared Device alone held: nothing
            // reaches them, and nothing hits.
            let (_, first, len) = prompts[0];
            let chunks = run(
                &engine.client,
                TokenizedGenerateReqInput {
                    input_ids: Some((first + 1..=first + len).collect()),
                    data_parallel_rank: Some(0),
                    ..request("again", 1, budget(2))
                },
            )
            .await;
            assert_eq!(tokens(&chunks), [1000, 1001], "{case}");
            assert_eq!(
                chunks.last().unwrap().cached_tokens,
                if write_back { 0 } else { 64 },
                "{case}"
            );
            // Each rank released and resumed the KV cache once; a follower may
            // get there after the first member replied.
            engine.settle().await;
            for (rank, member) in engine.ranks.iter().enumerate() {
                assert_eq!(
                    *member.device_ops.lock().unwrap(),
                    ["release kv_cache", "resume kv_cache"],
                    "rank {rank}, {case}"
                );
            }
        }
    }
}

#[test]
fn a_drain_cancels_the_requests_still_receiving_their_embeddings() {
    let release = memory_request(true, None, None);
    let wake = memory_request(false, None, None);
    for (drain, undo) in [(pause("wait"), resume()), (release, wake)] {
        let tag = drain.reply_tag();
        let undo_tag = undo.reply_tag();
        let mut script: Script = (0..16).map(|_| Vec::new()).collect();
        script[0].push(EngineRequest::Add(Box::new(epd_request("pending"))));
        // The receive lands on the third poll. Drain on the second round
        // while it is pending, then wait for the landed rows' copy to release
        // their receive slot before resuming the drained engine.
        script[1].push(EngineRequest::Control(Box::new(drain)));
        script[4].push(EngineRequest::Control(Box::new(undo)));
        script[5].push(EngineRequest::Add(Box::new(epd_request("img-1"))));
        let ranks = run_scripted(
            Layout::Single,
            1,
            Tiers::DeviceOnly,
            Setup {
                epd_receive_enabled: true,
                ..Setup::default()
            },
            vec![script],
            no_reaction,
        );
        let rank = &ranks[0];
        assert_eq!(rank.outcome, Ok(()), "{tag}");
        assert_eq!(
            outcome(rank.replies.clone()),
            [(tag, true), (undo_tag, true)]
        );
        let aborted = rank
            .outputs
            .iter()
            .find(|output| output.rid == "pending")
            .unwrap();
        assert_eq!(aborted.finish_reason, Some("abort"), "{tag}");
        assert!(aborted.output_ids.is_empty(), "{tag}");
        let details = &aborted.finish_details.as_ref().unwrap().0;
        assert!(
            details
                .iter()
                .any(|(k, v)| k == "message" && *v == Value::from("Aborted by pause")),
            "{tag}: {details:?}"
        );
        let recovered: Vec<_> = rank
            .outputs
            .iter()
            .filter(|output| output.rid == "img-1")
            .flat_map(|output| output.output_ids.iter().copied())
            .collect();
        assert_eq!(recovered, [1000, 1001, 1002], "{tag}");
    }
}

#[test]
fn an_engine_stops_once_its_frontend_is_gone() {
    // The frontend's last message is a request, then it is gone: every rank
    // of the replica stops after that round, without a stop request.
    let script = vec![vec![EngineRequest::Add(Box::new(request(
        "r1",
        5,
        budget(3),
    )))]];
    for (rank, outcome) in run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup::default(),
        vec![script],
        no_reaction,
    )
    .into_iter()
    .enumerate()
    {
        assert_eq!(outcome.outcome, Ok(()), "rank {rank}");
    }
}

#[test]
fn a_frozen_data_parallel_rank_keeps_its_rebalance_in_step() {
    // Rank 1 is frozen while rank 0 forwards its request, then both get a
    // rebalance trigger in the same round. The frozen rank's idle forwards
    // count like the busy rank's real ones, so both rebalances sit in the
    // same phase and the trigger runs the same collectives on both ranks.
    let rounds = 80;
    let mut first: Script = vec![Vec::new(); rounds];
    let mut second: Script = vec![Vec::new(); rounds];
    first[0].push(EngineRequest::Add(Box::new(request("r0", 20, budget(12)))));
    second[0].push(EngineRequest::Control(Box::new(pause("keep"))));
    for script in [&mut first, &mut second] {
        script[40].push(EngineRequest::Control(Box::new(
            ControlRequest::RebalanceExperts(ts_wire::control::RebalanceExpertsReqInput {
                rid: None,
                http_worker_ipc: None,
            }),
        )));
    }
    second[60].push(EngineRequest::Control(Box::new(resume())));
    let ranks = run_scripted(
        Layout::Dp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            eplb: Some(eplb_config),
            ..Setup::default()
        },
        vec![first, second],
        no_reaction,
    );
    for (index, rank) in ranks.iter().enumerate() {
        assert_eq!(rank.outcome, Ok(()), "rank {index}");
    }
    assert_eq!(ranks[0].finished, [("r0".to_owned(), "length".to_owned())]);
    assert!(ranks[1].idle_forwards > 0);
    let rebalanced = |rank: &ScriptedRank| -> Vec<bool> {
        rank.replies
            .iter()
            .filter_map(|reply| match reply {
                ControlOutput::RebalanceExperts(reply) => Some(reply.success),
                _ => None,
            })
            .collect()
    };
    assert_eq!(rebalanced(&ranks[0]).len(), 1);
    assert_eq!(rebalanced(&ranks[0]), rebalanced(&ranks[1]));
}

#[test]
fn a_flush_under_a_keep_pause_runs_once_the_cache_work_did() {
    // A finished request's prefix pages are written back to Host in the
    // round after it ends; the keep pause its finish triggers freezes the
    // engine first. Frozen rounds still plan cache work (the scheduler only
    // forbids forwards), so the write-back runs, and a flush under the
    // pause finds no Host copy in flight.
    fn freeze_on_finish(outputs: &[StreamedOutput]) -> Vec<EngineRequest> {
        if outputs.iter().any(|output| output.finish_reason.is_some()) {
            vec![EngineRequest::Control(Box::new(pause("keep")))]
        } else {
            Vec::new()
        }
    }
    let mut script: Script = vec![Vec::new(); 40];
    script[0].push(EngineRequest::Add(Box::new(request("r1", 65, budget(2)))));
    script[30].push(EngineRequest::Control(Box::new(
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        }),
    )));
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::HostL2,
        Setup::default(),
        vec![script],
        freeze_on_finish,
    );
    let rank = &ranks[0];
    assert_eq!(rank.outcome, Ok(()));
    assert_eq!(rank.finished, [("r1".to_owned(), "length".to_owned())]);
    assert_eq!(
        outcome(rank.replies.clone()),
        [
            ("PauseSchedulerReqOutput", true),
            ("FlushCacheReqOutput", true)
        ]
    );
    assert!(rank.cache_ops.contains(&CacheOpKind::WriteBack));
}

/// The process's one span recording: the tests that record take turns.
static PROFILE: Mutex<()> = Mutex::new(());

#[test]
fn a_profile_keeps_the_spans_of_rounds_that_did_something() {
    // One rank, run on this thread: its spans carry this thread's id.
    let setup = Setup::default();
    let config = loop_config(1, false, &setup);
    let (mut mesh_listeners, addresses) = mesh_listeners(1);
    let device = fake_device(Layout::Single, 0, &setup);
    let plans = device.plans.clone();
    // A request in the first round; the rounds after it finishes have
    // nothing to do, as a loop waiting on a transfer.
    const ROUNDS: usize = 40;
    let mut script: Script = vec![Vec::new(); ROUNDS];
    script[0] = vec![EngineRequest::Add(Box::new(request("r", 16, budget(3))))];
    let finished = Arc::new(Mutex::new(Vec::new()));
    let frontend = ScriptedFrontend {
        input: None,
        script: script.into(),
        react: no_reaction,
        reacted: Vec::new(),
        replies: Arc::new(Mutex::new(Vec::new())),
        finished: finished.clone(),
        outputs: Arc::new(Mutex::new(Vec::new())),
    };
    let spec = RankSpec {
        rank: 0,
        layout: Layout::Single,
        tiers: Tiers::DeviceOnly,
        config,
        setup,
        mesh_listener: mesh_listeners.pop().unwrap(),
        addresses,
        scheduler_observer: None,
        kv_events_progress: None,
    };

    let _recording = PROFILE.lock().unwrap_or_else(PoisonError::into_inner);
    profile::start();
    drop(profile::span("marker"));
    let outcome = run_rank(spec, device, None, || frontend, &AtomicBool::new(false));
    let recording = profile::stop();
    outcome.unwrap();
    assert_eq!(finished.lock().unwrap().len(), 1);

    // Other tests share the process: count this thread's spans only.
    let tid = recording
        .spans
        .iter()
        .find(|span| span.name == "marker")
        .unwrap()
        .tid;
    let count = |name: &str| {
        recording
            .spans
            .iter()
            .filter(|span| span.tid == tid && span.name == name)
            .count()
    };
    let rounds = count("EventLoop::round");
    let forwards = plans
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, rids, _)| !rids.is_empty())
        .count();
    assert!(forwards > 0);
    // Every round that dispatched or committed a forward is kept, the empty
    // rounds are not, and a dropped round takes its phases with it.
    assert!(
        forwards <= rounds && rounds < ROUNDS / 2,
        "{rounds} rounds kept"
    );
    assert_eq!(count("Scheduler::next_execution_plan"), rounds);
    assert!(count("EventLoop::commit") >= forwards);
    assert_eq!(count("EventLoop::broadcast_inputs"), 0);
    assert_eq!(count("EventLoop::gather_reports"), 0);
    // The request's admission, once.
    assert_eq!(count("ingress::admit"), 1);
    assert_eq!(count("EventLoop::register"), 1);
}

#[test]
fn a_profile_distinguishes_input_broadcasts_from_replay_reports() {
    let _lock = PROFILE.lock().unwrap_or_else(PoisonError::into_inner);
    let profile = ProfileRecordingGuard::start();
    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            replay_ack_polls: Some(|_| 1),
            ..Setup::default()
        },
        vec![vec![vec![add("r", 1, 3, 2)], vec![], vec![]]],
        no_reaction,
    );
    let recording = profile.stop();
    assert_scripted_tokens(&ranks[0], "r", 2);
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        let tid = recording
            .spans
            .iter()
            .find(|span| span.name == rank.profile_marker)
            .unwrap()
            .tid;
        let count = |name: &str| {
            recording
                .spans
                .iter()
                .filter(|span| span.tid == tid && span.name == name)
                .count()
        };
        // Initial inputs and two commit decisions. Only the final release
        // creates a replay fence for the next round to acknowledge.
        assert_eq!(count("EventLoop::broadcast_inputs"), 3);
        assert_eq!(count("EventLoop::gather_reports"), 1);
    }
}

/// What [`HeldQueryFrontend`] noted of a run.
#[derive(Default)]
struct RoundNotes {
    /// Each round's start, with the plans the device had run before it.
    starts: Vec<(i64, usize)>,
    /// The round that let the store answer the query.
    opened: Option<usize>,
}

/// Hands the engine one request and lets the store answer its L3 query
/// once the loop spun `held` rounds waiting on it; gone once the request
/// finished.
struct HeldQueryFrontend {
    request: Option<EngineRequest>,
    gate: Arc<Gate>,
    queries: Arc<Mutex<usize>>,
    plans: Arc<Mutex<Vec<ExecutedPlan>>>,
    held: usize,
    finished: bool,
    notes: Arc<Mutex<RoundNotes>>,
}

impl Frontend for HeldQueryFrontend {
    fn receive(&mut self, _wait: Option<Duration>) -> Vec<EngineRequest> {
        let mut notes = self.notes.lock().unwrap();
        let round = notes.starts.len();
        notes
            .starts
            .push((profile::now_ns(), self.plans.lock().unwrap().len()));
        if notes.opened.is_none() && *self.queries.lock().unwrap() > 0 {
            if self.held == 0 {
                self.gate.open();
                notes.opened = Some(round);
            } else {
                self.held -= 1;
            }
        }
        self.request.take().into_iter().collect()
    }

    fn closed(&self) -> bool {
        self.finished
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, _load: Load) {
        self.finished |= outputs.iter().any(|output| output.finish_reason.is_some());
    }

    fn reply(&mut self, _output: ControlOutput) {}
}

#[test]
fn a_profile_keeps_the_rounds_that_only_advance_storage() {
    // One rank with L3, run on this thread. Its request waits on its L3
    // query, then on the get that follows, before the device sees it: in
    // between, the loop's only work is the storage operations'.
    const HELD: usize = 20;
    let setup = Setup::default();
    let config = loop_config(1, false, &setup);
    let (mut mesh_listeners, addresses) = mesh_listeners(1);
    let device = fake_device(Layout::Single, 0, &setup);
    let plans = device.plans.clone();
    let store = ScriptedStore {
        landed: None,
        gate: Gate::closed(),
        queries: Arc::new(Mutex::new(0)),
        gets: Arc::new(Mutex::new(0)),
        probe: None,
    };
    let (queries, gets) = (store.queries.clone(), store.gets.clone());
    let notes = Arc::new(Mutex::new(RoundNotes::default()));
    let frontend = HeldQueryFrontend {
        request: Some(EngineRequest::Add(Box::new(request("r", 65, budget(2))))),
        gate: store.gate.clone(),
        queries: queries.clone(),
        plans: plans.clone(),
        held: HELD,
        finished: false,
        notes: notes.clone(),
    };
    let spec = RankSpec {
        rank: 0,
        layout: Layout::Single,
        tiers: Tiers::L3,
        config,
        setup,
        mesh_listener: mesh_listeners.pop().unwrap(),
        addresses,
        scheduler_observer: None,
        kv_events_progress: None,
    };

    let _recording = PROFILE.lock().unwrap_or_else(PoisonError::into_inner);
    profile::start();
    drop(profile::span("marker"));
    let outcome = run_rank(
        spec,
        device,
        Some(store),
        || frontend,
        &AtomicBool::new(false),
    );
    let recording = profile::stop();
    outcome.unwrap();
    assert_eq!((*queries.lock().unwrap(), *gets.lock().unwrap()), (1, 1));

    let notes = notes.lock().unwrap();
    let opened = notes.opened.expect("the store held the query");
    let (opened_ns, plans_before) = notes.starts[opened];
    // The first round from then on that ran a plan on the device.
    let device_round = (opened..notes.starts.len() - 1)
        .find(|&round| notes.starts[round + 1].1 > plans_before)
        .expect("the request reached the device");
    let device_ns = notes.starts[device_round].0;
    // Other tests share the process: count this thread's spans only.
    let tid = recording
        .spans
        .iter()
        .find(|span| span.name == "marker")
        .unwrap()
        .tid;
    let kept_rounds = |within: &dyn Fn(i64, i64) -> bool| {
        recording
            .spans
            .iter()
            .filter(|span| {
                span.tid == tid
                    && span.name == "EventLoop::round"
                    && within(span.begin_ns, span.end_ns)
            })
            .count()
    };
    // The rounds waiting on the query leave no spans, though each takes the
    // replica's storage tick; a round taking the query's answer or starting
    // the get does.
    let waiting_ns = notes.starts[opened - HELD].0;
    assert_eq!(
        kept_rounds(&|begin, end| begin > waiting_ns && end < opened_ns),
        0
    );
    assert!(
        kept_rounds(&|_, end| end > opened_ns && end < device_ns) > 0,
        "no round of the {} before the device's was kept",
        device_round - opened
    );
}

/// Read the real Prometheus files without involving a server or GPU.
fn exported_metric_values(
    directory: &Path,
    kind: &str,
    suffix: Option<&str>,
) -> HashMap<String, f64> {
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals
            .set_item("directory", directory.to_str().unwrap())
            .unwrap();
        globals
            .set_item(
                "helper_path",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/prometheus.py"),
            )
            .unwrap();
        globals.set_item("kind", kind).unwrap();
        globals.set_item("suffix", suffix).unwrap();
        py.run(c"import importlib.util\nspec = importlib.util.spec_from_file_location('ts_test_metrics', helper_path)\nmodule = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\nvalues = {sample['name']: sample['value'] for sample in module.collect_samples(directory) if sample['kind'] == kind and (suffix is None or sample['name'].endswith(suffix))}", Some(&globals), None).unwrap();
        globals
            .get_item("values")
            .unwrap()
            .unwrap()
            .extract()
            .unwrap()
    })
}

fn exported_gauges(directory: &Path) -> HashMap<String, f64> {
    exported_metric_values(directory, "gauge", None)
}

fn exported_histogram_counts(directory: &Path) -> HashMap<String, f64> {
    exported_metric_values(directory, "histogram", Some("_count"))
}

#[test]
fn scheduler_metrics_suppress_physical_host_gauges_for_shared_l2_clients() {
    interpreter();
    for (name, tiers, shared) in [
        ("disabled", Tiers::DeviceOnly, false),
        ("local", Tiers::HostL2, false),
        ("shared", Tiers::SharedL2, true),
    ] {
        let directory =
            std::env::temp_dir().join(format!("ts-host-gauges-{}-{name}", std::process::id()));
        let mut script = vec![Vec::new(); 30];
        script[0].push(add("host-gauge-request", 1, 32, 2));
        let ranks = run_scripted(
            Layout::Single,
            0,
            tiers,
            Setup {
                metrics_dir: Some(directory.clone()),
                pool: shared.then(|| Arc::new(Mutex::new(FakePool::default()))),
                ..Setup::default()
            },
            vec![script],
            no_reaction,
        );
        assert_eq!(ranks[0].outcome, Ok(()));
        assert_eq!(ranks[0].released.len(), 1);
        let gauges = exported_gauges(&directory.join("0"));
        for metric in [
            "tokenspeed:host_cache_blocks",
            "tokenspeed:host_cache_entries",
        ] {
            assert_eq!(gauges.contains_key(metric), !shared, "{name}: {metric}");
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn scheduler_metrics_follow_dispatched_forwards_and_return_to_zero() {
    interpreter();
    for (role, deferred_allocation) in [
        (Role::Plain, false),
        (Role::Prefill, false),
        (Role::Prefill, true),
        (Role::Decode, false),
    ] {
        for depth in [0, 1] {
            let directory = std::env::temp_dir().join(format!(
                "ts-control-metrics-{}-{role:?}-{depth}-{deferred_allocation}",
                std::process::id()
            ));
            let wire = Arc::new(Mutex::new(Wire {
                prefill_ranks: 1,
                ready_routes: Vec::new(),
                rooms: (0..12)
                    .map(|room| {
                        (
                            room,
                            WireRoom {
                                decode_registered: true,
                                preallocated: (role == Role::Prefill).then_some(room as i32 + 1),
                                sent: (role == Role::Decode).then_some(1000),
                                sent_by: if role == Role::Decode {
                                    vec![0]
                                } else {
                                    Vec::new()
                                },
                                ..WireRoom::default()
                            },
                        )
                    })
                    .collect(),
            }));
            let mut script = vec![Vec::new(); 80];
            for row in 0..12 {
                let rid = format!("metrics-{row}");
                let request = if role == Role::Plain {
                    request(&rid, 80, budget(4))
                } else {
                    disaggregated(&rid, row, 80, 4)
                };
                script[0].push(EngineRequest::Add(Box::new(request)));
            }
            let ranks = run_scripted(
                Layout::Single,
                depth,
                Tiers::DeviceOnly,
                Setup {
                    metrics_dir: Some(directory.clone()),
                    deferred_allocation,
                    resident_requests: Some(if role == Role::Decode { 12 } else { 8 }),
                    pd: (role != Role::Plain).then_some(Pd { role, wire }),
                    ..Setup::default()
                },
                vec![script],
                no_reaction,
            );
            assert_eq!(ranks[0].outcome, Ok(()));
            assert_eq!(ranks[0].released.len(), 12);
            assert!(ranks[0].forwards > 0);
            let gauges = exported_gauges(&directory.join("0"));
            for name in [
                "num_requests_running",
                "num_requests_waiting",
                "num_requests_inflight",
            ] {
                assert_eq!(
                    gauges[&format!("tokenspeed:{name}")],
                    0.0,
                    "{role:?}/{depth}/{name}"
                );
            }
            let counts = exported_histogram_counts(&directory.join("0"));
            for (name, expected) in [
                (
                    "pd_bootstrap_wait_seconds",
                    role != Role::Plain && !deferred_allocation,
                ),
                (
                    "pd_prefill_schedule_wait_seconds",
                    role == Role::Prefill && !deferred_allocation,
                ),
                ("pd_prefill_dispatch_wait_seconds", role == Role::Prefill),
                ("pd_prefill_time_seconds", role == Role::Prefill),
                ("pd_prefill_kv_transfer_tail_seconds", role == Role::Prefill),
                ("pd_decode_kv_reserve_wait_seconds", role == Role::Decode),
                ("pd_decode_kv_arrival_wait_seconds", role == Role::Decode),
                ("decode_ready_wait_seconds", role == Role::Decode),
            ] {
                assert_eq!(
                    counts
                        .get(&format!("tokenspeed:{name}_count"))
                        .copied()
                        .unwrap_or(0.0),
                    if expected { 12.0 } else { 0.0 },
                    "{role:?}/{depth}/{name}"
                );
            }
            std::fs::remove_dir_all(directory).unwrap();
        }
    }
}

#[test]
fn scheduler_metrics_count_ready_decode_requests_waiting_for_a_permit() {
    interpreter();
    let directory = std::env::temp_dir().join(format!("ts-metrics-ready-{}", std::process::id()));
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ready_routes: Vec::new(),
        rooms: (0..12)
            .map(|room| {
                (
                    room,
                    WireRoom {
                        sent: Some(1000),
                        sent_by: vec![0],
                        ..WireRoom::default()
                    },
                )
            })
            .collect(),
    }));
    let mut script = vec![Vec::new(); 20];
    script[0] = (0..12)
        .map(|row| {
            EngineRequest::Add(Box::new(disaggregated(
                &format!("ready-{row}"),
                row,
                80,
                100,
            )))
        })
        .collect();
    let ranks = run_scripted(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            metrics_dir: Some(directory.clone()),
            resident_requests: Some(12),
            pd: Some(Pd {
                role: Role::Decode,
                wire,
            }),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    assert_eq!(ranks[0].outcome, Ok(()));
    let gauges = exported_gauges(&directory.join("0"));
    assert_eq!(gauges["tokenspeed:num_requests_running"], 8.0);
    assert_eq!(gauges["tokenspeed:num_decode_ready_waiting_reqs"], 4.0);
    assert_eq!(gauges["tokenspeed:num_requests_waiting"], 4.0);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn scheduler_metrics_keep_paused_queues_current_without_a_forward() {
    interpreter();
    let directory = std::env::temp_dir().join(format!("ts-metrics-paused-{}", std::process::id()));
    let mut script = vec![Vec::new(); 6];
    script[0].push(EngineRequest::Add(Box::new(request(
        "running",
        16,
        budget(100),
    ))));
    script[1].push(EngineRequest::Control(Box::new(pause("keep"))));
    script[2].push(EngineRequest::Add(Box::new(request(
        "paused",
        16,
        budget(100),
    ))));
    let ranks = run_scripted(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            metrics_dir: Some(directory.clone()),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    assert_eq!(ranks[0].outcome, Ok(()));
    let gauges = exported_gauges(&directory.join("0"));
    assert_eq!(gauges["tokenspeed:num_requests_running"], 0.0);
    assert_eq!(gauges["tokenspeed:num_requests_waiting"], 1.0);
    assert_eq!(gauges["tokenspeed:num_requests_inflight"], 2.0);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn scheduler_metrics_exclude_dp_idle_padding() {
    interpreter();
    let directory = std::env::temp_dir().join(format!("ts-metrics-dp-{}", std::process::id()));
    let mut active = vec![Vec::new(); 20];
    active[0].push(EngineRequest::Add(Box::new(request(
        "active",
        16,
        budget(4),
    ))));
    let ranks = run_scripted(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            metrics_dir: Some(directory.clone()),
            ..Setup::default()
        },
        vec![active, vec![Vec::new(); 20]],
        no_reaction,
    );
    assert!(ranks[1].idle_forwards > 0);
    assert_eq!(ranks[1].forwards, 0);
    for (rank, outcome) in ranks.iter().enumerate() {
        assert_eq!(outcome.outcome, Ok(()));
        let gauges = exported_gauges(&directory.join(rank.to_string()));
        assert_eq!(gauges["tokenspeed:num_requests_running"], 0.0);
    }
    std::fs::remove_dir_all(directory).unwrap();
}

fn assert_room_conflict_409(outputs: &[StreamedOutput], rid: &str) {
    let finals: Vec<_> = outputs
        .iter()
        .filter(|output| output.rid == rid && output.finish_reason.is_some())
        .collect();
    assert_eq!(finals.len(), 1, "{rid}: expected one final output");
    assert_eq!(finals[0].finish_reason, Some("abort"));
    assert_eq!(finals[0].completion_tokens, 0);
    assert_eq!(
        finals[0]
            .finish_details
            .as_ref()
            .unwrap()
            .get(&"status_code".to_owned()),
        Some(&Value::from(409i64)),
        "{rid}: expected a 409 refusal"
    );
}

/// The final chunk of a client stream refused for its bootstrap room.
fn assert_chunks_room_conflict_409(chunks: &[OutputChunk]) {
    let last = chunks.last().expect("a final chunk");
    assert!(tokens(chunks).is_empty());
    assert_eq!(last.finish_reason.as_deref(), Some("abort"));
    let details = &last.finish_details.as_ref().unwrap().0;
    let field = |key: &str| details.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    assert_eq!(field("status_code"), Some(&Value::from(409i64)));
    assert!(matches!(
        field("message"),
        Some(Value::Str(message)) if message.starts_with("Bootstrap room")
    ));
}

/// Wait until `room` on the wire satisfies `ready`.
async fn wait_for_room(wire: &Arc<Mutex<Wire>>, room: u64, ready: impl Fn(&WireRoom) -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !wire.lock().unwrap().rooms.get(&room).is_some_and(&ready) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("room {room} never became ready"));
}

#[tokio::test(flavor = "multi_thread")]
async fn retiring_room_fails_bootstrap_and_decode_serves_the_next_request() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    wire.lock().unwrap().rooms.entry(42).or_default().retiring = true;
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Decode,
                wire: wire.clone(),
            }),
            ..Setup::default()
        },
    )
    .await;
    let chunks = run(&engine.client, disaggregated("reuse", 42, 16, 3)).await;
    assert!(tokens(&chunks).is_empty());
    let last = chunks.last().unwrap();
    assert_eq!(last.finish_reason.as_deref(), Some("abort"));
    let details = &last.finish_details.as_ref().unwrap().0;
    assert!(details.iter().any(|(k, v)| {
        k == "message" && *v == Value::from(
        "PD bootstrap failed because room 42 is still retiring. Retry with a new bootstrap_room."
    )
    }));
    assert!(details
        .iter()
        .any(|(k, v)| k == "status_code" && *v == Value::from(409i64)));
    assert!(wire.lock().unwrap().rooms[&42].preallocated.is_none());
    wire.lock().unwrap().rooms.insert(
        43,
        WireRoom {
            sent: Some(1000),
            sent_by: vec![0],
            ..WireRoom::default()
        },
    );
    let next = run(&engine.client, disaggregated("next", 43, 16, 3)).await;
    assert_eq!(tokens(&next), [1000, 1001, 1002]);
    engine.settle().await;
    for rank in 0..2 {
        assert_eq!(engine.released_on(rank).len(), 2);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn duplicate_bootstrap_room_is_refused_with_409_while_active_and_reusable_after_retirement() {
    for layout in [Layout::Single, Layout::Tp(2)] {
        for role in [Role::Decode, Role::Prefill] {
            let wire = Arc::new(Mutex::new(Wire {
                prefill_ranks: 1,
                ..Wire::default()
            }));
            let engine = start_ranks_with(
                layout,
                1,
                Tiers::DeviceOnly,
                Setup {
                    pd: Some(Pd {
                        role,
                        wire: wire.clone(),
                    }),
                    ..Setup::default()
                },
            )
            .await;
            let original = engine
                .client
                .generate(disaggregated("orig", 42, 16, 3))
                .await
                .unwrap();
            // The original is tracked by the transfer peer: Decode allocated
            // its landing pages, Prefill registered and waits for them.
            match role {
                Role::Decode => wait_for_room(&wire, 42, |room| room.preallocated.is_some()).await,
                _ => wait_for_room(&wire, 42, |_| true).await,
            }

            let refused = run(&engine.client, disaggregated("dup", 42, 16, 3)).await;
            assert_chunks_room_conflict_409(&refused);

            // Let the original finish on its untouched state.
            {
                let mut wire = wire.lock().unwrap();
                let room = wire.rooms.get_mut(&42).unwrap();
                match role {
                    Role::Decode => {
                        room.sent = Some(1000);
                        room.sent_by = vec![0];
                    }
                    _ => room.preallocated = Some(0),
                }
            }
            let original = collect(original).await;
            let expected: &[i32] = match role {
                Role::Decode => &[1000, 1001, 1002],
                _ => &[1000],
            };
            assert_eq!(tokens(&original), expected, "{layout:?} {role:?}");
            engine.settle().await;

            // Healthy retirement frees the room for a fresh request.
            wire.lock().unwrap().rooms.insert(
                42,
                match role {
                    Role::Decode => WireRoom {
                        sent: Some(1000),
                        sent_by: vec![0],
                        ..WireRoom::default()
                    },
                    _ => WireRoom {
                        preallocated: Some(0),
                        ..WireRoom::default()
                    },
                },
            );
            let reused = run(&engine.client, disaggregated("reused", 42, 16, 3)).await;
            assert_eq!(tokens(&reused), expected, "{layout:?} {role:?}");
            engine.settle().await;
            for rank in 0..engine.ranks.len() {
                let released: Vec<String> = engine
                    .released_on(rank)
                    .into_iter()
                    .map(|(rid, _)| rid)
                    .collect();
                // The refused request never reached the data plane.
                assert_eq!(released, ["orig", "reused"], "{layout:?} {role:?}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn duplicate_bootstrap_room_is_refused_with_409_while_draining_until_stopped() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    wire.lock()
        .unwrap()
        .rooms
        .entry(77)
        .or_default()
        .hold_cancel = true;
    let decode = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Decode,
                wire: wire.clone(),
            }),
            ..Setup::default()
        },
    )
    .await;
    let stream = decode
        .client
        .generate(disaggregated("draining", 77, 20, 3))
        .await
        .unwrap();
    wait_for_room(&wire, 77, |room| room.preallocated.is_some()).await;

    // The failure ends the output while the held cancellation keeps
    // `Stopped` back: the transfer peer still owns room 77.
    wire.lock().unwrap().rooms.get_mut(&77).unwrap().fails = true;
    let failed = collect(stream).await;
    assert_eq!(
        failed.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );

    let refused = run(&decode.client, disaggregated("dup", 77, 20, 3)).await;
    assert_chunks_room_conflict_409(&refused);

    // Once the writers retire, the room is free again. Wait on `FlushCache`,
    // which succeeds only once every rank's transfer peer retired `draining`.
    wire.lock().unwrap().rooms.get_mut(&77).unwrap().hold_cancel = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if control(
                &decode,
                ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }),
            )
            .await
                == [("FlushCacheReqOutput", true)]
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the draining transfer retired");
    decode.settle().await;
    wire.lock().unwrap().rooms.insert(
        77,
        WireRoom {
            sent: Some(1000),
            sent_by: vec![0],
            ..WireRoom::default()
        },
    );
    let reused = run(&decode.client, disaggregated("reused", 77, 20, 2)).await;
    assert_eq!(tokens(&reused), [1000, 1001]);
    decode.settle().await;
    for rank in 0..decode.ranks.len() {
        let released: Vec<String> = decode
            .released_on(rank)
            .into_iter()
            .map(|(rid, _)| rid)
            .collect();
        assert_eq!(released, ["draining", "reused"]);
    }
}

#[test]
fn duplicate_bootstrap_room_is_refused_while_withheld_and_released_when_aborted() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    wire.lock().unwrap().rooms.insert(
        88,
        WireRoom {
            sent: Some(1000),
            sent_by: vec![0],
            ..WireRoom::default()
        },
    );
    let mut script: Script = vec![Vec::new(); 30];
    script[0] = vec![
        EngineRequest::Control(Box::new(pause("freeze"))),
        EngineRequest::Add(Box::new(disaggregated("withheld-orig", 88, 16, 3))),
        EngineRequest::Add(Box::new(disaggregated("dup-same-round", 88, 16, 3))),
    ];
    // Arrives while `withheld-orig` sits in `withheld`, before `TransferPeer::register`.
    script[1].push(EngineRequest::Add(Box::new(disaggregated(
        "dup-while-withheld",
        88,
        16,
        3,
    ))));
    // Aborting the withheld request and resuming drops its `RoomLease`.
    script[2] = vec![
        EngineRequest::Abort(vec!["withheld-orig".to_owned()]),
        EngineRequest::Control(Box::new(resume())),
    ];
    script[4].push(EngineRequest::Add(Box::new(disaggregated(
        "after-withheld-abort",
        88,
        16,
        3,
    ))));

    let ranks = run_scripted(
        Layout::Tp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Decode,
                wire,
            }),
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert!(!rank
            .released
            .iter()
            .any(|(rid, _)| rid == "dup-same-round" || rid == "dup-while-withheld"));
    }
    assert_room_conflict_409(&ranks[0].outputs, "dup-same-round");
    assert_room_conflict_409(&ranks[0].outputs, "dup-while-withheld");
    assert_scripted_tokens(&ranks[0], "after-withheld-abort", 3);
}

#[test]
fn duplicate_bootstrap_room_is_refused_while_epd_staged_and_released_on_epd_failure() {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    wire.lock().unwrap().rooms.insert(
        91,
        WireRoom {
            preallocated: Some(0),
            ..WireRoom::default()
        },
    );
    let mut lost_epd = epd_request("lost-staged");
    lost_epd.bootstrap_host = Some("127.0.0.1".to_owned());
    lost_epd.bootstrap_port = Some(8998);
    lost_epd.bootstrap_room = Some(91);

    let mut script: Script = vec![Vec::new(); 25];
    script[0] = vec![
        EngineRequest::Add(Box::new(lost_epd)),
        EngineRequest::Add(Box::new(disaggregated("dup-same-round", 91, 8, 2))),
    ];
    // `lost-staged` is still waiting in `staged` on round 1 before failing on round 2.
    script[1].push(EngineRequest::Add(Box::new(disaggregated(
        "dup-while-staged",
        91,
        8,
        2,
    ))));
    // Once `lost-staged` fails EPD staging, its `RoomLease` is dropped and a
    // fresh request can use room 91.
    script[6].push(EngineRequest::Add(Box::new(disaggregated(
        "after-epd-fail",
        91,
        8,
        2,
    ))));

    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            pd: Some(Pd {
                role: Role::Prefill,
                wire,
            }),
            epd_receive_enabled: true,
            ..Setup::default()
        },
        vec![script],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert!(!rank
            .released
            .iter()
            .any(|(rid, _)| rid == "dup-same-round" || rid == "dup-while-staged"));
    }
    assert_room_conflict_409(&ranks[0].outputs, "dup-same-round");
    assert_room_conflict_409(&ranks[0].outputs, "dup-while-staged");
    assert_scripted_tokens(&ranks[0], "after-epd-fail", 1);
}

/// What a test's pool did, in order.
#[derive(Debug, Clone, PartialEq)]
enum PoolEvent {
    /// One lookup request: the requests it asked about, and the plans the
    /// device had run by then.
    Lookup {
        rids: Vec<String>,
        plans: usize,
    },
    /// The write `op_id`, of this many blocks, was started, after the
    /// device's `commits`-th forward was committed.
    Wrote {
        op_id: u32,
        blocks: usize,
        commits: usize,
        state_blocks: usize,
    },
    /// A write was reported finished.
    WriteDone,
    Released(u64),
    /// The proxy blocks of a round's answers were mapped to pool pages, this
    /// many.
    Mapped(usize),
}

/// A shared L2 pool as one rank sees it: the owner and the rank's client in
/// one, scripted by the test.
#[derive(Default)]
struct FakePool {
    /// Pause delivery after the owner has answered, leaving other RPCs free.
    hold_next_reply: Option<Arc<Gate>>,
    /// How many of its prompt's full pages the pool holds, per request; a
    /// request not named misses.
    held: HashMap<String, usize>,
    /// Report a prefix longer than this prompt to exercise scheduler rejection.
    invalid_hit: Option<&'static str>,
    /// The owner answers no lookup request.
    fail_lookups: bool,
    /// Every write fails; the next poll reports it.
    fail_writes: bool,
    /// The client's ping to the owner fails once the device ran this many
    /// plans; every poll from then on reports it.
    ping_fails_after: Option<usize>,
    /// Every load from the pool fails: the client holds the failure from
    /// the plan that carries the load on.
    fail_loads: bool,
    /// The polls a write stays in flight before it is reported finished.
    write_polls: usize,
    /// Writes started and not reported, each with the polls it still waits.
    writes: Vec<(usize, u32)>,
    tickets: u64,
    pages: i32,
    log: Vec<PoolEvent>,
}

impl FakePool {
    fn lookup_batches(&self) -> impl Iterator<Item = &[String]> {
        self.log.iter().filter_map(|event| match event {
            PoolEvent::Lookup { rids, .. } => Some(rids.as_slice()),
            _ => None,
        })
    }
}

/// One rank's client of a [`FakePool`].
#[derive(Clone)]
struct FakePoolClient {
    pool: Arc<Mutex<FakePool>>,
    /// The rank's device: the plans it ran and the forwards committed.
    plans: Arc<Mutex<Vec<ExecutedPlan>>>,
    commits: Arc<Mutex<usize>>,
}

impl PoolClient for FakePoolClient {
    fn submit_provisional_lookup(
        &mut self,
        batch: Vec<SharedL2LookupView>,
        reply: LookupReplySender,
    ) -> Result<(), PoolError> {
        let mut client = self.clone();
        std::thread::spawn(move || {
            let result = client.lookup(&batch);
            reply.send(result, move |ticket| {
                client
                    .pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .log
                    .push(PoolEvent::Released(ticket));
            });
        });
        Ok(())
    }

    fn lookup(
        &mut self,
        lookups: &[SharedL2LookupView],
    ) -> Result<Vec<SharedL2AnswerView>, PoolError> {
        let plans = self.plans.lock().unwrap().len();
        let mut pool = self.pool.lock().unwrap();
        if pool.fail_lookups {
            return Err(PoolError("the owner did not answer the lookups".to_owned()));
        }
        pool.log.push(PoolEvent::Lookup {
            rids: lookups
                .iter()
                .map(|lookup| lookup.request_id.clone())
                .collect(),
            plans,
        });
        let mut answers = Vec::new();
        for lookup in lookups {
            let hit = pool
                .held
                .get(&lookup.request_id)
                .map_or(0, |held| *held.min(&lookup.prefix_hashes.len()));
            if hit > 0 {
                pool.tickets += 1;
            }
            let first_page = pool.pages;
            pool.pages += hit as i32;
            answers.push(SharedL2AnswerView {
                request_id: lookup.request_id.clone(),
                ticket: if hit > 0 { pool.tickets } else { 0 },
                num_tokens: if pool.invalid_hit == Some(lookup.request_id.as_str()) {
                    lookup.max_tokens + 1
                } else {
                    16 * hit as i32
                },
                kv_tokens: 16 * hit as i32,
                tail_tokens: 0,
                tail_hash: String::new(),
                keys: lookup.prefix_hashes[..hit]
                    .iter()
                    .map(|hash| StorageKeyView {
                        group_id: 0,
                        content_hash: hash.clone(),
                        page_offset: 0,
                    })
                    .collect(),
                buckets: vec![0; hit],
                pool_pages: (1..=hit as i32).map(|page| first_page + page).collect(),
            });
        }
        let hold = pool.hold_next_reply.take();
        drop(pool);
        if let Some(gate) = hold {
            gate.pass();
        }
        Ok(answers)
    }

    fn poll_writes(&mut self) -> Result<Vec<u32>, PoolError> {
        let plans = self.plans.lock().unwrap().len();
        let mut pool = self.pool.lock().unwrap();
        if pool.ping_fails_after.is_some_and(|after| plans >= after) {
            return Err(PoolError("the owner did not answer a ping".to_owned()));
        }
        if let (true, Some((_, write))) = (pool.fail_writes, pool.writes.first()) {
            return Err(PoolError(format!("pool write {write} failed")));
        }
        for (polls, _) in &mut pool.writes {
            *polls = polls.saturating_sub(1);
        }
        let (finished, open) = std::mem::take(&mut pool.writes)
            .into_iter()
            .partition(|(polls, _)| *polls == 0);
        pool.writes = open;
        let finished: Vec<u32> = finished.into_iter().map(|(_, write)| write).collect();
        for _ in &finished {
            pool.log.push(PoolEvent::WriteDone);
        }
        Ok(finished)
    }

    fn map_proxy_blocks(&mut self, proxy_blocks: &[SharedL2ProxyBlockView]) {
        let mut pool = self.pool.lock().unwrap();
        pool.log.push(PoolEvent::Mapped(proxy_blocks.len()));
    }

    fn submit(&mut self, ops: &[SharedL2OpView]) -> Result<(), PoolError> {
        let commits = *self.commits.lock().unwrap();
        let mut pool = self.pool.lock().unwrap();
        for op in ops {
            match op.kind {
                SharedL2OpKind::Write => {
                    let polls = pool.write_polls;
                    pool.writes.push((polls, op.op_id));
                    pool.log.push(PoolEvent::Wrote {
                        op_id: op.op_id,
                        blocks: op.keys.len(),
                        commits,
                        state_blocks: op.keys.iter().filter(|key| key.group_id == 1).count(),
                    });
                }
                SharedL2OpKind::Release => pool.log.push(PoolEvent::Released(op.ticket)),
                _ => {}
            }
        }
        Ok(())
    }

    fn check_failure(&self) -> Result<(), PoolError> {
        let loaded = self
            .plans
            .lock()
            .unwrap()
            .iter()
            .any(|(_, _, ops)| ops.iter().any(|op| op.kind == CacheOpKind::LoadBack));
        if loaded && self.pool.lock().unwrap().fail_loads {
            return Err(PoolError("a load from the pool failed".to_owned()));
        }
        Ok(())
    }
}

/// A request whose prompt is `len` tokens from `first` on, so that prompts
/// with different `first` share no prefix.
fn add(rid: &str, first: i32, len: i32, max_new_tokens: i64) -> EngineRequest {
    EngineRequest::Add(Box::new(TokenizedGenerateReqInput {
        input_ids: Some((first..first + len).collect()),
        stream: true,
        ..TokenizedGenerateReqInput::new(rid, budget(max_new_tokens))
    }))
}

/// Run one rank whose Host tier is the proxy of `pool` through `script`,
/// its frontend reacting to outputs with `react`; returns what the rank
/// left behind and what the pool did.
fn run_with_pool(
    pool: FakePool,
    in_flight_depth: usize,
    script: Script,
    react: fn(&[StreamedOutput]) -> Vec<EngineRequest>,
) -> (ScriptedRank, Vec<PoolEvent>) {
    let pool = Arc::new(Mutex::new(pool));
    let setup = Setup {
        pool: Some(pool.clone()),
        ..Setup::default()
    };
    let rank = run_scripted(
        Layout::Single,
        in_flight_depth,
        Tiers::SharedL2,
        setup,
        vec![script],
        react,
    )
    .remove(0);
    let log = pool.lock().unwrap().log.clone();
    (rank, log)
}

#[test]
fn a_round_looks_up_its_new_prompts_in_one_request_before_its_plan() {
    // A prompt the pool holds three pages of arrives once "first" has its
    // fifth token: at the head of the round whose plan, the sixth the device
    // runs, gives "first" its next one.
    fn late_arrival(outputs: &[StreamedOutput]) -> Vec<EngineRequest> {
        if outputs
            .iter()
            .any(|output| output.rid == "first" && output.output_ids.contains(&1004))
        {
            vec![add("late", 5000, 64, 2)]
        } else {
            Vec::new()
        }
    }
    let mut script: Script = vec![Vec::new(); 40];
    script[0] = vec![add("first", 1, 64, 30), add("second", 1000, 64, 30)];
    let (rank, log) = run_with_pool(
        FakePool {
            held: HashMap::from([("late".to_owned(), 3)]),
            ..FakePool::default()
        },
        0,
        script,
        late_arrival,
    );
    // The prompts a round took in are asked about together, in one request,
    // before the round's plan: no plan ran between a prompt's arrival and
    // its lookup.
    let lookups: Vec<_> = log
        .iter()
        .filter_map(|event| match event {
            PoolEvent::Lookup { rids, plans } => Some((rids.clone(), *plans)),
            _ => None,
        })
        .collect();
    assert_eq!(
        lookups,
        [
            (vec!["first".to_owned(), "second".to_owned()], 0),
            (vec!["late".to_owned()], 5)
        ],
        "{log:?}"
    );
    // The plan built after each lookup returned ran its prompts, with the
    // answers: the late one in the plan of the round it arrived in, behind
    // the pages the pool holds.
    assert_eq!(
        rank.prefixes,
        [
            (0, "first".to_owned(), 0),
            (0, "second".to_owned(), 0),
            (5, "late".to_owned(), 48),
        ]
    );
    for (rid, count) in [("first", 30), ("second", 30), ("late", 2)] {
        assert_scripted_tokens(&rank, rid, count);
    }
}

#[test]
fn metadata_demotion_ack_precedes_the_next_forward() {
    for depth in [0, 1] {
        let setup = Setup::default();
        let (mut listeners, addresses) = mesh_listeners(1);
        let replies = Arc::new(Mutex::new(Vec::new()));
        let mut device = fake_device(Layout::Single, 0, &setup);
        let plans = device.plans.clone();
        device.required_demote_ack = Some(replies.clone());
        let mut script: Script = vec![Vec::new(); 10];
        script[0] = vec![
            EngineRequest::Control(Box::new(ControlRequest::DemoteSessions(
                ts_wire::control::DemoteSessionsReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    session_ids: vec!["finished".into()],
                    ended: true,
                },
            ))),
            EngineRequest::Control(Box::new(ControlRequest::DemoteCacheGroups(
                ts_wire::control::DemoteCacheGroupsReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    cache_group_ids: vec!["finished".into()],
                    ended: true,
                },
            ))),
            EngineRequest::Add(Box::new(request("next", 16, budget(3)))),
        ];
        let frontend = ScriptedFrontend {
            input: None,
            script: script.into(),
            react: no_reaction,
            reacted: Vec::new(),
            replies: replies.clone(),
            finished: Arc::new(Mutex::new(Vec::new())),
            outputs: Arc::new(Mutex::new(Vec::new())),
        };
        let spec = RankSpec {
            rank: 0,
            layout: Layout::Single,
            tiers: Tiers::DeviceOnly,
            config: loop_config(depth, false, &setup),
            setup,
            mesh_listener: listeners.pop().unwrap(),
            addresses,
            scheduler_observer: None,
            kv_events_progress: None,
        };
        run_rank(spec, device, None, || frontend, &AtomicBool::new(false)).unwrap();
        assert!(!plans.lock().unwrap().is_empty());
        assert_eq!(replies.lock().unwrap().len(), 2);
    }
}

#[test]
fn a_rejected_answer_stops_serving_without_releasing_the_accepted_hit() {
    let mut script: Script = vec![Vec::new(); 3];
    script[0] = vec![
        add("accepted", 1, 33, 1),
        add("bad", 101, 33, 1),
        add("later", 201, 33, 1),
    ];
    let (rank, log) = run_with_pool(
        FakePool {
            held: HashMap::from([
                ("accepted".into(), 1),
                ("bad".into(), 1),
                ("later".into(), 1),
            ]),
            invalid_hit: Some("bad"),
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    let error = rank.outcome.unwrap_err();
    assert!(error.contains("outside the prompt"), "{error}");
    assert_eq!(rank.forwards, 0);
    assert!(rank.outputs.is_empty());
    // The scheduler took the first hit before it rejected the second answer.
    assert!(!log.contains(&PoolEvent::Released(1)), "{log:?}");
}

#[test]
fn a_failed_lookup_stops_the_engine_and_plans_nothing_for_its_prompt() {
    let mut script: Script = vec![Vec::new(); 20];
    script[0] = vec![add("asked", 1, 64, 2)];
    let (rank, log) = run_with_pool(
        FakePool {
            fail_lookups: true,
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    // The pool's failure is the engine's: no miss stands in for the answer.
    let error = rank.outcome.unwrap_err();
    assert!(
        error.contains("the owner did not answer the lookups"),
        "{error}"
    );
    assert_eq!((rank.forwards, &rank.prefixes[..]), (0, &[][..]));
    assert!(rank.outputs.is_empty() && log.is_empty());
}

#[test]
fn a_failed_pool_write_stops_the_engine() {
    let mut script: Script = vec![Vec::new(); 20];
    script[0] = vec![add("writer", 1, 64, 2)];
    let (rank, log) = run_with_pool(
        FakePool {
            fail_writes: true,
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    // The next poll reports the first failed write, even if the request
    // has already submitted its final partial page.
    let error = rank.outcome.unwrap_err();
    let Some(PoolEvent::Wrote {
        op_id, blocks: 4, ..
    }) = log
        .iter()
        .find(|event| matches!(event, PoolEvent::Wrote { .. }))
    else {
        panic!("{log:?}");
    };
    assert!(
        error.contains(&format!("pool write {op_id} failed")),
        "{error}"
    );
}

#[test]
fn a_failed_pool_load_fails_the_commit_of_the_forward_it_let_go() {
    // The prompt's first plan loads its hit from the pool and computes the
    // rest. The load fails and lets the forward go over pages it never
    // filled: the client holds the failure, and the commit of that forward
    // ends serving before its token is streamed.
    let mut script: Script = vec![Vec::new(); 20];
    script[0] = vec![add("hit", 1, 64, 4)];
    let failing = || FakePool {
        held: HashMap::from([("hit".to_owned(), 3)]),
        fail_loads: true,
        ..FakePool::default()
    };
    let (rank, log) = run_with_pool(failing(), 0, script, no_reaction);
    let error = rank.outcome.unwrap_err();
    assert!(error.contains("a load from the pool failed"), "{error}");
    assert_eq!(
        (rank.forwards, &rank.cache_ops[..]),
        (1, &[CacheOpKind::LoadBack][..])
    );
    assert!(rank.outputs.is_empty(), "{:?}", rank.outputs);
    assert!(log.contains(&PoolEvent::Mapped(3)), "{log:?}");

    // One forward ahead of its commit, and a prompt of three chunks: the
    // second plan carries the write of the pages the first forward computed,
    // which waits for that forward's commit. The commit ends serving, and
    // the write never starts.
    let mut script: Script = vec![Vec::new(); 20];
    script[0] = vec![add("hit", 1, 2 * MAX_SCHEDULED_TOKENS as i32 + 64, 4)];
    let (rank, log) = run_with_pool(failing(), 1, script, no_reaction);
    let error = rank.outcome.unwrap_err();
    assert!(error.contains("a load from the pool failed"), "{error}");
    assert_eq!(rank.forwards, 2, "{log:?}");
    assert!(
        !log.iter()
            .any(|event| matches!(event, PoolEvent::Wrote { .. })),
        "{log:?}"
    );
}

#[test]
fn a_failure_the_client_stored_stops_the_engine_with_no_write_in_flight() {
    // An idle rank, which never sent the pool anything: the poll at the head
    // of its round reads the failed ping.
    let (idle, log) = run_with_pool(
        FakePool {
            ping_fails_after: Some(0),
            ..FakePool::default()
        },
        0,
        vec![Vec::new(); 20],
        no_reaction,
    );
    let error = idle.outcome.unwrap_err();
    assert!(error.contains("the owner did not answer a ping"), "{error}");
    assert!(log.is_empty(), "{log:?}");

    // A rank that only decodes: the write of the prompt's pages finished
    // long before the ping fails, and the next page is not full yet. The
    // round after the eighth plan stops the engine, with eight tokens out.
    let mut script: Script = vec![Vec::new(); 40];
    script[0] = vec![add("decoding", 1, 64, 30)];
    let (decoding, log) = run_with_pool(
        FakePool {
            ping_fails_after: Some(8),
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    let error = decoding.outcome.unwrap_err();
    assert!(error.contains("the owner did not answer a ping"), "{error}");
    assert_eq!(decoding.forwards, 8, "{log:?}");
    assert!(
        matches!(log[..], [.., PoolEvent::Wrote { .. }, PoolEvent::WriteDone]),
        "{log:?}"
    );
}

#[test]
fn a_pool_miss_computes_its_prompt_as_without_a_pool() {
    let mut script: Script = vec![Vec::new(); 12];
    script[0] = vec![add("miss", 1, 64, 4)];
    let (with_pool, log) = run_with_pool(FakePool::default(), 0, script.clone(), no_reaction);
    let without = run_scripted(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup::default(),
        vec![script],
        no_reaction,
    )
    .remove(0);
    // The pool was asked and holds nothing of the prompt: no page is mapped
    // or loaded, and the prompt runs through the same plans as on a rank
    // without a pool.
    assert_eq!(
        log[0],
        PoolEvent::Lookup {
            rids: vec!["miss".to_owned()],
            plans: 0
        }
    );
    assert!(
        !log.iter()
            .any(|event| matches!(event, PoolEvent::Mapped(1..) | PoolEvent::Released(_))),
        "{log:?}"
    );
    assert_eq!(with_pool.prefixes, [(0, "miss".to_owned(), 0)]);
    assert_eq!(with_pool.prefixes, without.prefixes);
    assert_eq!(with_pool.forwards, without.forwards);
    assert_eq!(
        (&with_pool.cache_ops[..], &without.cache_ops[..]),
        (&[][..], &[][..])
    );
    for rank in [&with_pool, &without] {
        assert_scripted_tokens(rank, "miss", 4);
    }
}

#[test]
fn a_pool_hit_loads_its_prefix_and_releases_its_ticket() {
    let mut script: Script = vec![Vec::new(); 12];
    script[0] = vec![add("hit", 1, 64, 2)];
    let (rank, log) = run_with_pool(
        FakePool {
            held: HashMap::from([("hit".to_owned(), 3)]),
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    // The prompt resumes behind the three pages the pool holds, which a
    // load-back reads through the proxy blocks the client was told of; the
    // load-back's acknowledgment lets go of them, and of the ticket.
    assert_eq!(rank.prefixes, [(0, "hit".to_owned(), 48)]);
    assert_eq!(rank.cache_ops, [CacheOpKind::LoadBack]);
    assert!(log.contains(&PoolEvent::Mapped(3)), "{log:?}");
    assert!(log.contains(&PoolEvent::Released(1)), "{log:?}");
    assert_scripted_tokens(&rank, "hit", 2);
}

#[test]
fn a_pool_write_pins_its_blocks_until_the_client_reports_it_even_while_frozen() {
    let flush = || {
        EngineRequest::Control(Box::new(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })))
    };
    let mut script: Script = vec![Vec::new(); 34];
    script[0] = vec![add("writer", 1, 64, 2)];
    // The request is gone, but what it published is on its way to the pool:
    // a flush cannot drop the blocks the write reads.
    script[8] = vec![EngineRequest::Control(Box::new(pause("keep"))), flush()];
    // The frozen rounds took the write's completion to the scheduler.
    script[28] = vec![flush()];
    script[30] = vec![EngineRequest::Control(Box::new(resume()))];
    let (rank, log) = run_with_pool(
        FakePool {
            write_polls: 16,
            ..FakePool::default()
        },
        0,
        script,
        no_reaction,
    );
    assert_eq!(
        outcome(rank.replies.clone()),
        [
            ("PauseSchedulerReqOutput", true),
            ("FlushCacheReqOutput", false),
            ("FlushCacheReqOutput", true),
            ("ResumeSchedulerReqOutput", true),
        ]
    );
    // The writes carried the pages the prompt published and the partial
    // page its finish published, and both were reported.
    let wrote: Vec<usize> = log
        .iter()
        .filter_map(|event| match event {
            PoolEvent::Wrote { blocks, .. } => Some(*blocks),
            _ => None,
        })
        .collect();
    assert_eq!(wrote, [4, 1], "{log:?}");
    assert_eq!(
        log.iter()
            .filter(|event| **event == PoolEvent::WriteDone)
            .count(),
        2
    );
    assert_scripted_tokens(&rank, "writer", 2);
}

#[test]
fn a_pool_command_planned_while_paused_reaches_the_client() {
    // The prompt's hit is loaded by its first plan. The device acknowledges
    // the load-back eight polls later, long after the pause of the third
    // round: the plan that drops the hit's proxy blocks, and so releases the
    // owner's ticket, is a frozen round's.
    let mut script: Script = vec![Vec::new(); 30];
    script[0] = vec![add("hit", 1, 64, 2)];
    script[2] = vec![EngineRequest::Control(Box::new(pause("keep")))];
    let pool = Arc::new(Mutex::new(FakePool {
        held: HashMap::from([("hit".to_owned(), 3)]),
        ..FakePool::default()
    }));
    let setup = Setup {
        pool: Some(pool.clone()),
        cache_ack_polls: Some(|_| 8),
        ..Setup::default()
    };
    let rank = run_scripted(
        Layout::Single,
        0,
        Tiers::SharedL2,
        setup,
        vec![script],
        no_reaction,
    )
    .remove(0);
    let log = pool.lock().unwrap().log.clone();
    assert_eq!(
        outcome(rank.replies.clone()),
        [("PauseSchedulerReqOutput", true)]
    );
    // The request ran its two forwards before the pause, and no forward ran
    // after it.
    assert_scripted_tokens(&rank, "hit", 2);
    assert_eq!(rank.forwards, 2);
    assert_eq!(rank.cache_ops, [CacheOpKind::LoadBack]);
    // The frozen round's release reached the client: the engine never
    // resumed.
    assert!(log.contains(&PoolEvent::Released(1)), "{log:?}");
}

#[test]
fn aborted_decode_holds_only_the_state_write_until_replay_retires() {
    assert_aborted_decode_writes(1, &[(1, 0)], &[(1, 0), (0, 1)]);
}

#[test]
fn aborted_decode_holds_a_mixed_kv_state_write_until_replay_retires() {
    // Both keys share an op ID and a single ACK, even though KV is ready.
    assert_aborted_decode_writes(2, &[], &[(1, 1)]);
}

/// Each pair counts the (KV, State) blocks submitted in one tail write.
fn assert_aborted_decode_writes(
    max_keys_per_write: usize,
    before_retirement: &[(usize, usize)],
    after_retirement: &[(usize, usize)],
) {
    // Stop the same script just before retirement, at the fence and after the
    // pool ACK. Inspect the scheduler directly: a pending replay fence alone
    // would also make a frontend cache flush fail.
    for (rounds, retired, acknowledged) in [(9, false, false), (10, true, false), (14, true, true)]
    {
        let pool = Arc::new(Mutex::new(FakePool {
            write_polls: 3,
            ..FakePool::default()
        }));
        let scheduler = Arc::new(Mutex::new(None));
        let setup = Setup {
            pool: Some(pool.clone()),
            scheduler: Some(scheduler.clone()),
            replay_ack_polls: Some(|_| 6),
            ..Setup::default()
        };
        let mut script = vec![Vec::new(); rounds];
        // Round 0 prefills, 1 rotates the prompt checkpoint and 2 decodes
        // in place. The client abort on round 3 ends a live decode on the
        // host. Its release fence completes on the sixth poll, in round 9.
        script[0].push(add("writer", 1, 16, 20));
        script[3].push(EngineRequest::Abort(vec!["writer".to_owned()]));
        let rank = run_scripted(
            Layout::Single,
            0,
            Tiers::SharedL2State { max_keys_per_write },
            setup,
            vec![script],
            no_reaction,
        )
        .remove(0);
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.released, [("writer".to_owned(), 4)]);

        // Ignore the earlier prompt checkpoint. The tail is published at
        // the fourth commit, but its State is still being updated in place.
        let pool = pool.lock().unwrap();
        let tail: Vec<_> = pool
            .log
            .iter()
            .filter_map(|event| match event {
                PoolEvent::Wrote {
                    commits: 4,
                    blocks,
                    state_blocks,
                    ..
                } => Some((blocks - state_blocks, *state_blocks)),
                _ => None,
            })
            .collect();
        let expected = if retired {
            after_retirement
        } else {
            before_retirement
        };
        assert_eq!(tail, expected, "rounds={rounds}: {:?}", pool.log);
        // The op containing State pins all its sources while held in
        // Control and after submission, until the pool acknowledges it.
        assert_eq!(pool.writes.len(), usize::from(retired && !acknowledged));
        let scheduler = scheduler.lock().unwrap().take().unwrap();
        assert_eq!(scheduler.lock().can_clear_cache(), acknowledged);
    }
}

#[test]
fn a_finished_request_writes_its_tail_before_an_unrelated_forward_commits() {
    // At depth one, the second forward is in flight when the first commits.
    // The writer has just one partial page and finishes with its first token.
    let mut script: Script = vec![Vec::new(); 16];
    script[0] = vec![add("writer", 1, 9, 1)];
    script[1] = vec![add("unrelated", 5000, 43, 6)];
    let (rank, log) = run_with_pool(FakePool::default(), 1, script, no_reaction);

    let first_write = log
        .iter()
        .find(|event| matches!(event, PoolEvent::Wrote { .. }));
    assert!(
        matches!(
            first_write,
            Some(PoolEvent::Wrote {
                blocks: 1,
                commits: 1,
                ..
            })
        ),
        "{log:?}"
    );
    assert_scripted_tokens(&rank, "writer", 1);
    assert_scripted_tokens(&rank, "unrelated", 6);
}

#[test]
fn a_pool_write_starts_only_once_the_forward_that_fills_its_blocks_landed() {
    // One forward ahead of its commit, and a prompt of three chunks: the
    // plan that carries the write of a chunk's pages is made while the
    // forward that computes them is still on the device.
    let mut script: Script = vec![Vec::new(); 20];
    script[0] = vec![add("writer", 1, 2 * MAX_SCHEDULED_TOKENS as i32 + 64, 4)];
    let (rank, log) = run_with_pool(FakePool::default(), 1, script, no_reaction);
    let started: Vec<(usize, usize)> = log
        .iter()
        .filter_map(|event| match event {
            PoolEvent::Wrote {
                blocks, commits, ..
            } => Some((*blocks, *commits)),
            _ => None,
        })
        .collect();
    // The client reads the Device blocks at once, beside the device's
    // streams. Each chunk's pages go in a write of their own, in the plan
    // after the chunk's: the client got the k-th write only once the k-th
    // forward was committed, not merely the first.
    assert_eq!(
        started
            .iter()
            .map(|(blocks, _)| *blocks)
            .collect::<Vec<_>>()[..3],
        [16, 16, 4],
        "{log:?}"
    );
    for (write, (_, commits)) in started.iter().enumerate() {
        assert!(*commits > write, "write {write}: {log:?}");
    }
    assert_scripted_tokens(&rank, "writer", 4);
}

#[test]
fn with_a_pool_weight_loads_and_forward_reloads_are_refused_as_they_arrive() {
    let reload = ControlRequest::ReloadForward(ReloadForwardReqInput {
        rid: None,
        http_worker_ipc: None,
        mode: "abort".to_owned(),
        modules: None,
        id: Some("pool".to_owned()),
        timeout_s: None,
    });
    let mut script: Script = vec![Vec::new(); 50];
    script[0] = vec![add("running", 1, 64, 30)];
    script[3] = vec![EngineRequest::Control(Box::new(reload))];
    script[40] = vec![EngineRequest::Control(Box::new(disk_load()))];
    script[42] = vec![add("again", 1, 64, 2)];
    let (rank, _) = run_with_pool(FakePool::default(), 0, script, no_reaction);
    assert_eq!(
        outcome(rank.replies.clone()),
        [
            ("ReloadForwardReqOutput", false),
            ("UpdateWeightFromDiskReqOutput", false),
        ]
    );
    for reply in &rank.replies {
        let message = match reply {
            ControlOutput::ReloadForward(reply) => &reply.message,
            ControlOutput::UpdateWeightFromDisk(reply) => &reply.message,
            other => panic!("unexpected {}", other.tag()),
        };
        assert!(message.contains("shared L2 pool"), "{message}");
    }
    // Neither drained nor flushed anything: the abort-mode reload left the
    // running request alone, and the same prompt still resumes behind its
    // pages on the Device.
    assert_scripted_tokens(&rank, "running", 30);
    assert!(rank
        .prefixes
        .iter()
        .any(|(_, rid, prefix)| rid == "again" && *prefix == 48));
    assert_scripted_tokens(&rank, "again", 2);
}

#[path = "serving/test_epd_retirement.rs"]
mod test_epd_retirement;

#[path = "serving/test_epd_encode_pools.rs"]
mod test_epd_encode_pools;

#[test]
fn metadata_demotion_agrees_on_mirrored_schedulers_without_a_forward() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Dp(2)] {
        let (_, _, engines) = layout.sizes();
        let mut script: Script = vec![Vec::new(); 3];
        script[0] = vec![
            EngineRequest::Control(Box::new(ControlRequest::DemoteSessions(
                ts_wire::control::DemoteSessionsReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    session_ids: vec!["ended".into()],
                    ended: true,
                },
            ))),
            EngineRequest::Control(Box::new(ControlRequest::DemoteCacheGroups(
                ts_wire::control::DemoteCacheGroupsReqInput {
                    rid: None,
                    http_worker_ipc: None,
                    cache_group_ids: vec!["ended".into()],
                    ended: true,
                },
            ))),
        ];
        let ranks = run_scripted(
            layout,
            0,
            Tiers::DeviceOnly,
            Setup::default(),
            vec![script; engines],
            no_reaction,
        );
        let mut owners = 0;
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(rank.forwards, 0);
            if !rank.replies.is_empty() {
                owners += 1;
                assert!(matches!(&rank.replies[0], ControlOutput::DemoteSessions(r) if r.success));
                assert!(
                    matches!(&rank.replies[1], ControlOutput::DemoteCacheGroups(r) if r.success)
                );
                assert_eq!(rank.replies.len(), 2);
            }
        }
        assert_eq!(owners, engines);
    }
}

struct TempSocketDir(PathBuf);

impl TempSocketDir {
    fn new(prefix: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ts-control-{}-{prefix}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn ipc(&self, name: &str) -> String {
        format!("ipc://{}", self.0.join(format!("{name}.sock")).display())
    }
}

impl Drop for TempSocketDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Find two consecutive free TCP ports outside Linux's default ephemeral range
/// (`32768..=60999`) so concurrent `bind(..., 0)` calls in parallel tests do
/// not reclaim the ports before `KvEventPublisher::start` binds them.
fn free_consecutive_tcp_ports() -> u16 {
    const BASE: u16 = 20_000;
    const SPAN: u16 = 10_000;
    static CURSOR: AtomicU16 = AtomicU16::new(0);
    let pid_offset = ((std::process::id() as u16).wrapping_mul(137)) % (SPAN - 2);
    for _ in 0..(SPAN / 2) {
        let step = CURSOR.fetch_add(2, Ordering::Relaxed) % (SPAN - 2);
        let port = BASE + ((pid_offset + step) % (SPAN - 2));
        if let (Ok(first), Ok(second)) = (
            std::net::TcpListener::bind(("0.0.0.0", port)),
            std::net::TcpListener::bind(("0.0.0.0", port + 1)),
        ) {
            drop(second);
            drop(first);
            return port;
        }
    }
    for _ in 0..64 {
        let first = std::net::TcpListener::bind(("0.0.0.0", 0)).unwrap();
        let port = first.local_addr().unwrap().port();
        if let Some(next) = port.checked_add(1) {
            if let Ok(second) = std::net::TcpListener::bind(("0.0.0.0", next)) {
                drop(second);
                drop(first);
                return port;
            }
        }
    }
    panic!("could not find two consecutive free TCP ports");
}

#[derive(Debug)]
enum WireKvEvent {
    Stored {
        hashes: Vec<u64>,
        block_size: i32,
        medium: Option<String>,
    },
    Removed {
        hashes: Vec<u64>,
        medium: Option<String>,
    },
}

fn decode_kv_event_batch(bytes: &[u8]) -> (Vec<WireKvEvent>, i64) {
    let frames = [Bytes::copy_from_slice(bytes)];
    let mut dec = ts_wire::msgpack::Decoder::new(&frames);
    assert_eq!(dec.array_len().unwrap(), 3);
    let _ts = dec.float().unwrap();
    let count = dec.array_len().unwrap();
    let mut events = Vec::with_capacity(count);
    for _ in 0..count {
        let fields = dec.array_len().unwrap();
        let tag = dec.str().unwrap();
        match tag {
            "BlockStored" => {
                assert_eq!(fields, 7);
                let hash_len = dec.array_len().unwrap();
                let mut hashes = Vec::with_capacity(hash_len);
                for _ in 0..hash_len {
                    hashes.push(dec.integer().unwrap().narrow::<u64>("hash").unwrap());
                }
                if !dec.take_nil().unwrap() {
                    let _ = dec.integer().unwrap().narrow::<u64>("parent").unwrap();
                }
                let tok_len = dec.array_len().unwrap();
                for _ in 0..tok_len {
                    let _ = dec.int32().unwrap();
                }
                let block_size = dec.int32().unwrap();
                assert!(dec.take_nil().unwrap(), "lora_id must be nil");
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                events.push(WireKvEvent::Stored {
                    hashes,
                    block_size,
                    medium,
                });
            }
            "BlockRemoved" => {
                assert_eq!(fields, 3);
                let hash_len = dec.array_len().unwrap();
                let mut hashes = Vec::with_capacity(hash_len);
                for _ in 0..hash_len {
                    hashes.push(dec.integer().unwrap().narrow::<u64>("hash").unwrap());
                }
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                events.push(WireKvEvent::Removed { hashes, medium });
            }
            other => panic!("unexpected wire KV event tag: {other}"),
        }
    }
    let dp_rank = dec.integer().unwrap().narrow::<i64>("dp_rank").unwrap();
    dec.finish().unwrap();
    (events, dp_rank)
}

fn replay_kv_event_batches(replay_addr: &str) -> Vec<(u64, Vec<WireKvEvent>, i64)> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut client = DealerSocket::new();
        client.connect(replay_addr).await.unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&0u64.to_be_bytes()));
        client.send(request).await.unwrap();
        let mut batches = Vec::new();
        loop {
            let frames = tokio::time::timeout(Duration::from_secs(10), client.recv())
                .await
                .expect("timed out waiting for KV event replay frame")
                .unwrap()
                .into_vec();
            assert_eq!(frames.len(), 3, "[delimiter, seq, payload]");
            let seq = i64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
            if seq == -1 {
                return batches;
            }
            let (events, dp_rank) = decode_kv_event_batch(&frames[2]);
            batches.push((seq as u64, events, dp_rank));
        }
    })
}

struct ProfileRecordingGuard(bool);

impl ProfileRecordingGuard {
    fn start() -> Self {
        profile::start();
        Self(true)
    }

    fn stop(mut self) -> profile::Recording {
        self.0 = false;
        profile::stop()
    }
}

impl Drop for ProfileRecordingGuard {
    fn drop(&mut self) {
        if self.0 {
            let _ = profile::stop();
        }
    }
}

#[test]
fn leader_only_kv_events_keep_mirrored_ranks_in_lockstep() {
    // Tight Device capacity (12 usable pages, 16 tokens/page) with HostL2:
    // "first" caches 4 pages on Device and backs them up to Host L2;
    // "second" hits the 48-token prefix on Device; "evict-a"/"evict-b"
    // (distinct prefixes, 6 pages each) evict "first"'s pages from Device
    // (triggering BlockRemoved + Host L2 residency mutations); "reload"
    // re-hits "first"'s prefix from Host L2 back onto Device.
    let workload: [(&str, i32, i32, i64); 5] = [
        ("first", 1, 64, 2),
        ("second", 1, 64, 2),
        ("evict-a", 10_000, 96, 2),
        ("evict-b", 20_000, 96, 2),
        ("reload", 1, 64, 2),
    ];

    for (layout, in_flight_depth) in [
        (Layout::Tp(2), 1),
        (Layout::Pp(2), 2),
        (Layout::TpDp { tp: 2, dp: 2 }, 1),
    ] {
        let (world, tp_size, num_engines) = layout.sizes();
        let sockets = TempSocketDir::new("kv-events");
        let (endpoint, replay_endpoint, replay_connect_addrs): (String, String, Vec<String>) =
            if num_engines == 1 {
                let pub_ep = sockets.ipc("pub");
                let rep_ep = sockets.ipc("replay");
                (pub_ep, rep_ep.clone(), vec![rep_ep])
            } else {
                // Allocate lazily right before starting TpDp so the ports stay
                // untouched by earlier layouts.
                let pub_port = free_consecutive_tcp_ports();
                let rep_port = free_consecutive_tcp_ports();
                let connect = (0..num_engines)
                    .map(|engine| format!("tcp://127.0.0.1:{}", rep_port + engine as u16))
                    .collect();
                (
                    format!("tcp://*:{pub_port}"),
                    format!("tcp://*:{rep_port}"),
                    connect,
                )
            };

        let mut txs = Vec::with_capacity(num_engines);
        let mut rxs = Vec::with_capacity(num_engines);
        for _ in 0..num_engines {
            let (tx, rx) = std::sync::mpsc::channel();
            txs.push(tx);
            rxs.push(rx);
        }

        let _profile_lock = PROFILE.lock().unwrap_or_else(PoisonError::into_inner);
        let profile_guard = ProfileRecordingGuard::start();
        let mut replayed_by_engine: Vec<Vec<(u64, Vec<WireKvEvent>, i64)>> = Vec::new();
        let ranks = run_scripted_live(
            layout,
            in_flight_depth,
            Tiers::HostL2,
            Setup {
                device_pages: Some(13),
                kv_events_endpoint: Some(endpoint),
                kv_events_replay_endpoint: Some(replay_endpoint),
                ..Setup::default()
            },
            vec![Vec::new(); num_engines],
            no_reaction,
            LiveRun {
                inputs: rxs,
                drive: |observed: &[LiveObservation], stop: &AtomicBool| {
                    for &(rid, start_token, prompt_len, decode_tokens) in &workload {
                        let mut acks = Vec::with_capacity(txs.len());
                        for tx in &txs {
                            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
                            tx.send((
                                vec![add(rid, start_token, prompt_len, decode_tokens)],
                                ack_tx,
                            ))
                            .unwrap();
                            acks.push(ack_rx);
                        }
                        for ack_rx in acks {
                            ack_rx
                                .recv_timeout(Duration::from_secs(20))
                                .unwrap_or_else(|_| {
                                    panic!("{layout:?}: engine did not receive {rid}")
                                });
                        }
                        let deadline = Instant::now() + Duration::from_secs(20);
                        while !observed.iter().all(|obs| {
                            obs.released
                                .lock()
                                .unwrap()
                                .iter()
                                .any(|(released_rid, _)| released_rid == rid)
                        }) {
                            assert!(
                                Instant::now() < deadline,
                                "{layout:?}: timed out waiting for {rid} to release on all ranks"
                            );
                            thread::sleep(Duration::from_millis(5));
                        }
                    }

                    // While the leaders' publishers are still live, wait for
                    // queued batches to finish encoding and replay every batch
                    // from sequence 0 over the real ZMQ ROUTER socket.
                    for (engine, replay_addr) in replay_connect_addrs.iter().enumerate() {
                        let leader_idx = engine * tp_size;
                        let deadline = Instant::now() + Duration::from_secs(10);
                        let batches = loop {
                            let settled = observed[leader_idx]
                                .kv_events_progress
                                .lock()
                                .unwrap()
                                .as_ref()
                                .is_some_and(|progress| {
                                    let stats = progress.snapshot();
                                    stats.completed_batches >= 3 && stats.pending_batches == 0
                                });
                            if settled {
                                let batches = replay_kv_event_batches(replay_addr);
                                let has_gpu_store = batches.iter().any(|(_, evs, _)| {
                                    evs.iter().any(|ev| {
                                        matches!(
                                            ev,
                                            WireKvEvent::Stored {
                                                hashes,
                                                block_size: 16,
                                                medium: None,
                                            } if !hashes.is_empty()
                                        )
                                    })
                                });
                                let has_gpu_remove = batches.iter().any(|(_, evs, _)| {
                                    evs.iter().any(|ev| {
                                        matches!(
                                            ev,
                                            WireKvEvent::Removed {
                                                hashes,
                                                medium: None,
                                            } if !hashes.is_empty()
                                        )
                                    })
                                });
                                let has_host_store = batches.iter().any(|(_, evs, _)| {
                                    evs.iter().any(|ev| {
                                        matches!(
                                            ev,
                                            WireKvEvent::Stored {
                                                hashes,
                                                block_size: 16,
                                                medium: Some(medium),
                                            } if medium == "CPU_PINNED" && !hashes.is_empty()
                                        )
                                    })
                                });
                                if has_gpu_store && has_gpu_remove && has_host_store {
                                    break batches;
                                }
                                assert!(
                                    Instant::now() < deadline,
                                    "{layout:?} engine {engine}: missing expected wire KV events \
                                     (gpu_store={has_gpu_store}, gpu_remove={has_gpu_remove}, \
                                     host_store={has_host_store}) in {batches:?}"
                                );
                            } else {
                                assert!(
                                    Instant::now() < deadline,
                                    "{layout:?} engine {engine}: publisher did not settle"
                                );
                            }
                            thread::sleep(Duration::from_millis(20));
                        };
                        replayed_by_engine.push(batches);
                    }

                    drop(txs);
                    stop.store(true, Ordering::Relaxed);
                },
            },
        );
        let recording = profile_guard.stop();
        assert_eq!(ranks.len(), world);

        for (engine, batches) in replayed_by_engine.iter().enumerate() {
            let seqs: Vec<u64> = batches.iter().map(|(seq, _, _)| *seq).collect();
            let expected_seqs: Vec<u64> = (0..batches.len() as u64).collect();
            assert_eq!(
                seqs, expected_seqs,
                "{layout:?} engine {engine}: replay sequence gap"
            );
            for (seq, _, dp_rank) in batches {
                assert_eq!(
                    *dp_rank, engine as i64,
                    "{layout:?} engine {engine} seq {seq}: wrong dp_rank on wire"
                );
            }
        }

        for engine in 0..num_engines {
            let leader_idx = engine * tp_size;
            let leader = &ranks[leader_idx];
            for rid in ["first", "second", "evict-a", "evict-b", "reload"] {
                assert_scripted_tokens(leader, rid, 2);
            }

            let expected_released: Vec<String> = {
                let mut rids: Vec<_> = leader.released.iter().map(|(rid, _)| rid.clone()).collect();
                rids.sort();
                rids
            };
            assert_eq!(
                expected_released,
                vec!["evict-a", "evict-b", "first", "reload", "second"],
                "{layout:?} engine {engine}"
            );

            for offset in 0..tp_size {
                let idx = leader_idx + offset;
                let rank = &ranks[idx];
                assert_eq!(rank.outcome, Ok(()), "{layout:?} rank {idx}");
                let mut rids: Vec<_> = rank.released.iter().map(|(rid, _)| rid.clone()).collect();
                rids.sort();
                assert_eq!(rids, expected_released, "{layout:?} rank {idx}");
                assert_eq!(
                    rank.prefill_prefixes, leader.prefill_prefixes,
                    "{layout:?} rank {idx} diverged in prefix reuse"
                );
                assert_eq!(
                    rank.cache_ops, leader.cache_ops,
                    "{layout:?} rank {idx} diverged in Host L2 cache ops"
                );
                assert!(
                    rank.cache_ops.contains(&CacheOpKind::WriteBack),
                    "{layout:?} rank {idx} did not write back to Host L2: {:?}",
                    rank.cache_ops
                );
                assert!(
                    rank.cache_ops.contains(&CacheOpKind::LoadBack),
                    "{layout:?} rank {idx} did not reload from Host L2: {:?}",
                    rank.cache_ops
                );
                assert!(
                    rank.prefill_prefixes
                        .iter()
                        .any(|(rid, prefix)| rid == "second" && *prefix == 48),
                    "{layout:?} rank {idx} missed Device prefix cache: {:?}",
                    rank.prefill_prefixes
                );
                assert!(
                    rank.prefill_prefixes
                        .iter()
                        .any(|(rid, prefix)| rid == "reload" && *prefix == 48),
                    "{layout:?} rank {idx} missed Host L2 reload prefix cache: {:?}",
                    rank.prefill_prefixes
                );
                // Leader drained every round; follower never recorded any KV events.
                assert_eq!(
                    rank.remaining_kv_events, 0,
                    "{layout:?} rank {idx} left undrained KV events"
                );

                // Verify via host profile spans that only replica leaders
                // invoked Scheduler::drain_kv_events inside EventLoop::round.
                let tid = recording
                    .spans
                    .iter()
                    .find(|span| span.name == rank.profile_marker)
                    .unwrap_or_else(|| panic!("{layout:?} rank {idx}: missing profile marker"))
                    .tid;
                let round_spans = recording
                    .spans
                    .iter()
                    .filter(|span| span.tid == tid && span.name == "EventLoop::round")
                    .count();
                assert!(
                    round_spans > 0,
                    "{layout:?} rank {idx}: expected recorded EventLoop::round spans"
                );
                let drain_spans = recording
                    .spans
                    .iter()
                    .filter(|span| span.tid == tid && span.name == "Scheduler::drain_kv_events")
                    .count();
                if offset == 0 {
                    assert!(
                        drain_spans > 0,
                        "{layout:?} leader rank {idx}: expected Scheduler::drain_kv_events spans"
                    );
                    let leader_stats = rank
                        .kv_events_progress
                        .as_ref()
                        .expect("replica leader should run the KV event publisher")
                        .snapshot();
                    assert!(
                        leader_stats.completed_batches >= 3,
                        "{layout:?} leader rank {idx} published too few KV event batches: {leader_stats:?}"
                    );
                } else {
                    assert_eq!(
                        drain_spans, 0,
                        "{layout:?} follower rank {idx} unexpectedly called Scheduler::drain_kv_events"
                    );
                    assert!(
                        rank.kv_events_progress.is_none(),
                        "{layout:?} follower rank {idx} should not run a KV event publisher"
                    );
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "a KV event publisher requires LoopConfig.kv_events = true")]
fn event_loop_rejects_kv_event_publisher_when_draining_is_disabled() {
    let sockets = TempSocketDir::new("kv-events-miswired");
    let setup = Setup::default();
    let scheduler = Arc::new(parking_lot::Mutex::new(new_scheduler(
        Tiers::DeviceOnly,
        Role::Plain,
        1,
        &setup,
    )));
    let listener = Listener::bind("127.0.0.1").unwrap();
    let address = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[address], Duration::from_secs(5)).unwrap();
    let replica = Group::new(1, vec![0], 0).unwrap();
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: sockets.ipc("pub"),
            replay_endpoint: None,
            buffer_steps: 10,
            max_queue_size: 8,
            topic: "kv-events".to_owned(),
        },
        0,
    )
    .unwrap();
    let mut config = loop_config(1, false, &setup);
    config.kv_events = false;
    let frontend = ScriptedFrontend {
        input: None,
        script: VecDeque::new(),
        react: no_reaction,
        reacted: Vec::new(),
        replies: Arc::new(Mutex::new(Vec::new())),
        finished: Arc::new(Mutex::new(Vec::new())),
        outputs: Arc::new(Mutex::new(Vec::new())),
    };
    let device = fake_device(Layout::Single, 0, &setup);
    let _loop = EventLoop::new(
        scheduler,
        device,
        frontend,
        OutputProcessor::new(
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
        ),
        config,
        Ranks {
            mesh,
            replica,
            pp: None,
            dp: None,
            ep: None,
        },
        Subsystems {
            kv_events: Some(publisher),
            ..Subsystems::default()
        },
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_stream_sync_error_marks_the_replica_fatal() {
    let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    let health = Arc::new(Health::new(Duration::from_secs(3), Instant::now()));
    setup.health = vec![health.clone()];
    let (mut listeners, addresses) = mesh_listeners(1);
    let mut device = fake_device(Layout::Single, 0, &setup);
    device.fail_idle_sync = true;
    let runtime = tokio::runtime::Handle::current();
    let on_receive = first_check(Some((health.clone(), runtime)));
    let result = tokio::task::spawn_blocking(move || {
        let spec = RankSpec {
            rank: 0,
            layout: Layout::Single,
            tiers: Tiers::DeviceOnly,
            config: loop_config(0, false, &setup),
            setup,
            mesh_listener: listeners.pop().unwrap(),
            addresses,
            scheduler_observer: None,
            kv_events_progress: None,
        };
        run_rank(
            spec,
            device,
            None,
            || FirstCheckFrontend {
                inner: ScriptedFrontend {
                    input: None,
                    script: vec![Vec::new(); 2].into(),
                    react: no_reaction,
                    reacted: Vec::new(),
                    replies: Arc::default(),
                    finished: Arc::default(),
                    outputs: Arc::default(),
                },
                skip_receives: 0,
                on_receive,
            },
            &AtomicBool::new(false),
        )
    })
    .await
    .unwrap();
    assert!(
        matches!(result, Err(LoopError::DataPlane(DataPlaneError(message)))
        if message == "injected idle stream error")
    );
    assert_eq!(health.snapshot().lifecycle, HealthLifecycle::Fatal);
    assert!(!health.check_forward().await);
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_without_dp_rounds_preserves_world_metadata_width() {
    for layout in [
        Layout::Tp(2),
        Layout::Pp(2),
        Layout::Dp(2),
        Layout::TpDp { tp: 2, dp: 2 },
    ] {
        let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        setup.independent_dp = true;
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        let (world, members, replicas) = layout.sizes();
        for replica in 0..replicas {
            let first = replica * members;
            assert!(
                engine.ranks[first]
                    .health
                    .as_ref()
                    .unwrap()
                    .check_forward()
                    .await
            );
            for (rank, member) in engine.ranks.iter().enumerate().skip(first).take(members) {
                assert_eq!(
                    *member.idle_metadata_widths.lock().unwrap(),
                    Some([world; 3]),
                    "{layout:?}, global rank {rank}"
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_on_peer_never_launches_idle_work_on_fatal_rank() {
    let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_millis(500));
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    engine.ranks[1].health.as_ref().unwrap().mark_fatal();
    assert!(
        !engine.ranks[0]
            .health
            .as_ref()
            .unwrap()
            .check_forward()
            .await
    );
    admission_on_every_rank(&engine).await;
    for rank in 0..2 {
        assert_eq!(engine.idle_forwards(rank), 0, "rank {rank}");
        assert_eq!(
            engine.ranks[rank]
                .idle_synchronizations
                .load(Ordering::Relaxed),
            0
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_includes_all_dp_tensor_and_pipeline_members() {
    for layout in [
        Layout::Single,
        Layout::Dp(2),
        Layout::TpDp { tp: 2, dp: 2 },
        Layout::Pp(2),
    ] {
        let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        let (_, members, replicas) = layout.sizes();
        for replica in 0..replicas {
            let owner = replica * members;
            assert!(
                engine.ranks[owner]
                    .health
                    .as_ref()
                    .unwrap()
                    .check_forward()
                    .await
            );
            admission_on_every_rank(&engine).await;
            for (rank, member) in engine.ranks.iter().enumerate() {
                assert_eq!(
                    engine.idle_forwards(rank),
                    replica + 1,
                    "{layout:?}, rank {rank}"
                );
                assert_eq!(
                    member.idle_liveness_graphs.load(Ordering::Relaxed),
                    replica + 1
                );
                assert_eq!(
                    member.idle_synchronizations.load(Ordering::Relaxed),
                    usize::from(rank / members <= replica),
                    "{layout:?}, rank {rank}"
                );
                assert!(engine.released_on(rank).is_empty());
                assert!(member
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|(_, rows, _)| rows.is_empty()));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_syncs_ordinary_padding_when_a_dp_peer_has_real_tokens() {
    let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    setup.held_forward_rank = Some(1);
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    {
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.entry(10).or_default();
        room.sent = Some(1000);
        room.sent_by.push(0);
    }
    let mut request = disaggregated("real-decode", 10, 6, 32);
    request.data_parallel_rank = Some(1);
    let stream = engine.client.generate(request).await.unwrap();
    let gate = engine.ranks[1].launch_gate.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("DP 1 must start its real decode");
    let mut check = Box::pin(engine.ranks[0].health.as_ref().unwrap().check_forward());
    tokio::select! {
        biased;
        result = &mut check => panic!("idle rank answered before synchronization: {result}"),
        () = std::future::ready(()) => {}
    }
    gate.open();
    assert!(check.await);
    assert_eq!(tokens(&collect(stream).await).len(), 32);
    assert_eq!(
        engine.ranks[0]
            .idle_synchronizations
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        engine.ranks[1]
            .idle_synchronizations
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        engine.ranks[0].idle_liveness_graphs.load(Ordering::Relaxed),
        0
    );
    assert!(engine.released_on(0).is_empty());
}

/// Route a real decode to one DP, with its bootstrap token ready on the wire.
fn ready_dp_decode(
    wire: &Mutex<Wire>,
    rid: &str,
    room_id: u64,
    dp_rank: i64,
    max_new_tokens: i64,
) -> TokenizedGenerateReqInput {
    let mut wire = wire.lock().unwrap();
    let room = wire.rooms.entry(room_id).or_default();
    room.sent = Some(1000);
    room.sent_by.push(0);
    let mut request = disaggregated(rid, room_id, 6, max_new_tokens);
    request.data_parallel_rank = Some(dp_rank);
    request
}

#[tokio::test(flavor = "multi_thread")]
async fn stale_idle_decode_syncs_padding_during_sustained_dp_peer_business() {
    let timeout = Duration::from_millis(750);
    let (setup, wire) = remote_wait_setup(Role::Decode, timeout);
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    let busy = &engine.ranks[0];
    let idle = &engine.ranks[1];
    let busy_health = busy.health.as_ref().unwrap();
    let idle_health = idle.health.as_ref().unwrap();

    let seed = ready_dp_decode(&wire, "seed-idle-rank", 21, 1, 3);
    assert_eq!(tokens(&run(&engine.client, seed).await).len(), 3);
    admission_on_every_rank(&engine).await;
    let seed_commit = idle_health.snapshot().last_business_success.unwrap();

    let request = ready_dp_decode(&wire, "sustained-decode", 22, 0, 3072);
    let _stream = engine.client.generate(request).await.unwrap();
    // Observe actual commits spanning two health windows. Elapsed wall time
    // alone would also pass if the busy rank had stalled.
    let before_probe = tokio::time::timeout(Duration::from_secs(10), async {
        let mut first_commit = None;
        loop {
            if let Some(commit) = busy_health.snapshot().last_business_success {
                let first = *first_commit.get_or_insert(commit);
                if commit.duration_since(first) >= timeout * 2 {
                    break commit;
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("DP 0 must keep committing real decode tokens");
    assert!(before_probe.duration_since(seed_commit) >= timeout * 2);
    assert!(busy_health.snapshot().no_progress_since.is_some());
    assert!(idle_health.snapshot().no_progress_since.is_none());
    assert!(!idle_health.check(Instant::now()));
    assert!(engine.idle_forwards(1) > 1);
    let padding_before = engine.idle_forwards(1);

    assert_eq!(check_health(&engine).await, [true, true]);
    admission_on_every_rank(&engine).await;
    assert!(busy_health.snapshot().last_business_success.unwrap() > before_probe);
    assert_eq!(
        idle_health.snapshot().last_business_success,
        Some(seed_commit)
    );
    assert!(engine.idle_forwards(1) > padding_before);
    assert_eq!(idle.idle_synchronizations.load(Ordering::Relaxed), 1);
    assert_eq!(busy.idle_synchronizations.load(Ordering::Relaxed), 0);
    for member in &engine.ranks {
        assert_eq!(member.idle_liveness_graphs.load(Ordering::Relaxed), 0);
    }
    assert!(engine.client.abort("sustained-decode").await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn fresh_idle_decode_peer_joins_all_idle_liveness_without_syncing() {
    let (setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(5));
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    let seed = ready_dp_decode(&wire, "recent-business", 23, 0, 3);
    assert_eq!(tokens(&run(&engine.client, seed).await).len(), 3);
    admission_on_every_rank(&engine).await;

    let fresh = &engine.ranks[0];
    let checking = &engine.ranks[1];
    let fresh_health = fresh.health.as_ref().unwrap();
    let checking_health = checking.health.as_ref().unwrap();
    let evidence = fresh_health.snapshot();
    assert!(evidence.last_business_success.is_some());
    assert!(evidence.no_progress_since.is_none());
    assert!(fresh_health.check(Instant::now()));
    assert!(checking_health.snapshot().last_business_success.is_none());
    let idle_before = [engine.idle_forwards(0), engine.idle_forwards(1)];

    // Both transports receive the check. DP 0 can answer from its real
    // commit. DP 1 alone owns the synchronized probe in the shared round.
    assert_eq!(check_health(&engine).await, [true, true]);
    admission_on_every_rank(&engine).await;
    for (rank, rounds) in idle_before.into_iter().enumerate() {
        assert_eq!(engine.idle_forwards(rank), rounds + 1);
        assert_eq!(
            engine.ranks[rank]
                .idle_liveness_graphs
                .load(Ordering::Relaxed),
            1
        );
    }
    assert_eq!(fresh.idle_synchronizations.load(Ordering::Relaxed), 0);
    assert_eq!(checking.idle_synchronizations.load(Ordering::Relaxed), 1);
    let after = fresh_health.snapshot();
    assert_eq!(after.last_business_success, evidence.last_business_success);
    assert_eq!(after.no_progress_since, evidence.no_progress_since);
    assert_eq!(after.epoch, evidence.epoch);
    assert_eq!(after.lifecycle, evidence.lifecycle);
    assert!(checking_health.snapshot().last_business_success.is_none());
}

/// Keep every physical request row in a remote-only PD wait.
async fn fill_remote_wait_rows(engine: &Engine, role: Role) -> Vec<RequestStream> {
    let capacity = admission_on_every_rank(engine).await[0].total_slots;
    let mut streams = Vec::new();
    for room in 0..capacity {
        streams.push(
            engine
                .client
                .generate(disaggregated(&format!("waiting-{room}"), room as u64, 6, 4))
                .await
                .unwrap(),
        );
    }
    let scheduler = engine.ranks[0].scheduler.lock().unwrap().clone().unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            admission_on_every_rank(engine).await;
            if let Some(scheduler) = scheduler.try_lock_for(Duration::from_millis(100)) {
                let sizes = scheduler.sizes();
                let waiting = match role {
                    Role::Decode => sizes.remote_prefilling,
                    Role::Prefill => sizes.running,
                    Role::Plain => unreachable!(),
                };
                if waiting == capacity as usize
                    && sizes.allocated_request_slots == waiting
                    && engine.ranks[0]
                        .health
                        .as_ref()
                        .unwrap()
                        .snapshot()
                        .no_progress_since
                        .is_none()
                {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("all request rows must be waiting on the other PD role");
    streams
}

fn remote_wait_setup(role: Role, timeout: Duration) -> (Setup, Arc<Mutex<Wire>>) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Default::default()
    }));
    (
        Setup {
            health_timeout: Some(timeout),
            pd: Some(Pd {
                role,
                wire: wire.clone(),
            }),
            deferred_allocation: role == Role::Prefill,
            ..Default::default()
        },
        wire,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_prefill_and_duplicate_arrivals_cannot_bypass_or_starve_a_probe() {
    let timeout = Duration::from_secs(3);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.deferred_allocation = false;
    let health = Arc::new(Health::new(timeout, Instant::now()));
    setup.health = vec![health.clone()];
    // Polling occurs after admission and before the round's idle observation.
    // The request cannot run locally until its peer grants the destination.
    let runtime = tokio::runtime::Handle::current();
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    wire.lock().unwrap().rooms.entry(1).or_default().on_poll = Some(Box::new(move || {
        let _ = tx.send(runtime.block_on(start_idle_check(health)));
    }));
    // Keep both duplicate and new remote-only requests arriving.
    let script = (0..12)
        .map(|i| vec![remote_request(1), remote_request(i + 2)])
        .collect();
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        setup,
        vec![script],
        no_reaction,
    );
    assert_eq!(ranks[0].outcome, Ok(()));
    assert!(rx.try_recv().unwrap().await);
    assert_eq!(ranks[0].forwards, 1, "only the local probe can run");
    assert_eq!(ranks[0].released.len(), 1);
    assert_ne!(ranks[0].released[0].0, "remote-1");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_of_compiling_requests_cannot_starve_a_compute_probe() {
    for role in [Role::Plain, Role::Prefill] {
        let timeout = Duration::from_secs(3);
        let health = Arc::new(Health::new(timeout, Instant::now()));
        let compiling = Gate::closed();
        let _release = ReleaseStoreGate(compiling.clone());
        let mut setup = if role == Role::Prefill {
            remote_wait_setup(role, timeout).0
        } else {
            Setup::default()
        };
        setup.health = vec![health.clone()];
        setup.grammar = true;
        setup.grammar_compiler = Some(Arc::new(HeldGrammarCompiler::new(compiling.clone())));
        let device = fake_device(Layout::Single, 0, &setup);
        let plans = device.plans.clone();
        let script = (0..12)
            .map(|i| {
                let rid = format!("compiling-{i}");
                let mut input = if role == Role::Plain {
                    request(&rid, 4, budget(6))
                } else {
                    disaggregated(&rid, i, 4, 6)
                };
                input.sampling_params.regex = Some("a(b|x)".to_owned());
                vec![EngineRequest::Add(Box::new(input))]
            })
            .collect();
        let mut check = first_check(Some((health.clone(), tokio::runtime::Handle::current())));
        let mut round = 0;
        let on_receive = Box::new(move || {
            check();
            round += 1;
            if round == 10 {
                assert!(health.snapshot().no_progress_since.is_none());
                assert!(health.snapshot().last_business_success.is_none());
                let rows = plans
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(_, rids, _)| rids.len())
                    .sum::<usize>();
                assert_eq!(rows, if role == Role::Plain { 2 } else { 1 }, "{role:?}");
                compiling.open();
            }
        });
        run_check_script(setup, device, script, 0, on_receive);
    }
}

// Submit the check in the same round as the first input. Count tokens at
// release so reusing a live data-plane key cannot look like two clean releases.
async fn checked_releases(role: Role, script: Script) -> Vec<(String, i32)> {
    let timeout = Duration::from_secs(3);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let mut setup = if role == Role::Prefill {
        remote_wait_setup(role, timeout).0
    } else {
        Setup::default()
    };
    setup.health = vec![health.clone()];
    let device = fake_device(Layout::Single, 0, &setup);
    let released = device.released.clone();
    let runtime = tokio::runtime::Handle::current();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut first = Some((tx, health));
    let on_receive = Box::new(move || {
        if let Some((tx, health)) = first.take() {
            let _ = tx.send(runtime.block_on(start_idle_check(health)));
        }
    });
    run_check_script(setup, device, script, 0, on_receive);
    assert!(rx.await.unwrap().await, "{role:?} probe failed");
    let rows = released.lock().unwrap().clone();
    rows
}

// Observe a fresh engine's first key instead of treating a prefix as private.
async fn first_probe_release(role: Role) -> (String, i32) {
    let mut rows = checked_releases(role, (0..12).map(|_| Vec::new()).collect()).await;
    assert_eq!(rows.len(), 1);
    rows.pop().unwrap()
}

async fn check_rejected_rid(role: Role) {
    let (rid, tokens) = first_probe_release(role).await;
    let mut invalid = if role == Role::Plain {
        request(&rid, 1, budget(1))
    } else {
        disaggregated(&rid, 1, 1, 1)
    };
    // Empty IDs reach the scheduler after device admission. Output state is
    // already gone when the probe starts, but the device releases at the tail.
    invalid.input_ids = Some(Vec::new());
    let mut script: Script = (0..12).map(|_| Vec::new()).collect();
    script[0].push(EngineRequest::Add(Box::new(invalid)));
    let rows = checked_releases(role, script).await;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], (rid.clone(), 0));
    assert_ne!(rows[1].0, rid);
    assert_eq!(rows[1].1, tokens);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_avoids_rid_pending_release() {
    check_rejected_rid(Role::Prefill).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_plain_avoids_rid_pending_release() {
    check_rejected_rid(Role::Plain).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_of_remote_waiter_across_tp() {
    let (rid, _) = first_probe_release(Role::Prefill).await;
    let timeout = Duration::from_secs(3);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.deferred_allocation = false;
    setup.health = (0..2)
        .map(|_| Arc::new(Health::new(timeout, Instant::now())))
        .collect();
    let health = setup.health[0].clone();
    let runtime = tokio::runtime::Handle::current();
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    wire.lock().unwrap().prefill_ranks = 2;
    wire.lock().unwrap().rooms.entry(1).or_default().on_poll = Some(Box::new(move || {
        let _ = tx.send(runtime.block_on(start_idle_check(health)));
    }));
    let mut script: Script = (0..12).map(|_| Vec::new()).collect();
    script[0].push(EngineRequest::Add(Box::new(disaggregated(&rid, 1, 6, 4))));
    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        setup,
        vec![script],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.forwards, 1);
        assert_eq!(rank.released.len(), 1);
        assert_ne!(rank.released[0].0, rid);
    }
    assert_eq!(ranks[0].released, ranks[1].released);
    assert!(rx.try_recv().unwrap().await);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_reserved_on_just_one_tp_rank() {
    let (rid, _) = first_probe_release(Role::Plain).await;
    // A pending abort may have expired on one member before the other.
    for depth in 0..=2 {
        for rank in 0..2 {
            let engine = start_ranks_with(
                Layout::Tp(2),
                depth,
                Tiers::DeviceOnly,
                Setup {
                    pending_abort: Some((rank, rid.clone())),
                    ..health_setup()
                },
            )
            .await;
            assert_eq!(check_health(&engine).await, [true]);
            let released = engine.released();
            assert_eq!(released.len(), 1);
            assert_ne!(released[0].0, rid);
            assert_eq!(released, engine.released_on(1));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_with_pending_client_abort() {
    let (rid, tokens) = first_probe_release(Role::Plain).await;
    let mut reserved = vec![rid.clone()];
    // Repeat with both the original and first fallback keys occupied.
    for _ in 0..2 {
        let mut script: Script = (0..24).map(|_| Vec::new()).collect();
        script[0].push(EngineRequest::Abort(reserved.clone()));
        // The matching business request arrives after the probe has retired.
        script[12].push(EngineRequest::Add(Box::new(request(&rid, 1, budget(7)))));
        let rows = checked_releases(Role::Plain, script).await;
        assert_eq!(rows.len(), 2);
        assert!(!reserved.contains(&rows[0].0));
        assert_eq!(rows[0].1, tokens);
        assert_eq!(
            rows[1],
            (rid.clone(), 1),
            "abort must apply on the first commit"
        );
        reserved.push(rows[0].0.clone());
    }
}

// A client Abort can overtake Add while a private probe owns the same key.
// Plain is still decoding on the next poll. Both roles also reserve the key
// after output release until the replica confirms retirement.
async fn check_abort_during_probe(role: Role, abort_round: usize) {
    let (rid, tokens) = first_probe_release(role).await;
    let timeout = Duration::from_secs(3);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let mut setup = if role == Role::Prefill {
        let (setup, wire) = remote_wait_setup(role, timeout);
        wire.lock()
            .unwrap()
            .rooms
            .entry(12)
            .or_default()
            .preallocated = Some(1);
        setup
    } else {
        Setup::default()
    };
    setup.health = vec![health.clone()];
    let device = fake_device(Layout::Single, 0, &setup);
    let released = device.released.clone();
    let mut script: Script = (0..36).map(|_| Vec::new()).collect();
    script[abort_round].push(EngineRequest::Abort(vec![rid.clone()]));
    let business = if role == Role::Plain {
        request(&rid, 1, budget(7))
    } else {
        disaggregated(&rid, 12, 6, 7)
    };
    script[12].push(EngineRequest::Add(Box::new(business)));
    let runtime = tokio::runtime::Handle::current();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut round = 0;
    let on_receive = Box::new(move || {
        if round == 24 {
            let snapshot = health.snapshot();
            assert!(snapshot.no_progress_since.is_none());
            assert!(
                snapshot.last_business_success.is_none(),
                "{role:?}, abort round {abort_round}"
            );
        }
        if round == 0 || round == 24 {
            // A cancelled business request must not bypass the second probe.
            tx.send(runtime.block_on(start_idle_check(health.clone())))
                .unwrap();
        }
        round += 1;
    });
    run_check_script(setup, device, script, 0, on_receive);
    for _ in 0..2 {
        assert!(rx.try_recv().unwrap().await);
    }
    let rows = released.lock().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], (rid.clone(), tokens));
    assert_eq!(rows[1], (rid, 1), "abort must apply on the first commit");
    assert_eq!(rows[2].1, tokens);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_plain_preserves_client_abort_during_probe() {
    for round in [1, 2] {
        check_abort_during_probe(Role::Plain, round).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_preserves_client_abort_during_probe() {
    check_abort_during_probe(Role::Prefill, 1).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_refused_add_consumes_client_abort_during_probe() {
    let (rid, tokens) = first_probe_release(Role::Plain).await;
    // The Add is refused while the key is reserved. Cancellations on
    // either side of that refusal must not leak to a later submission.
    for (abort_round, abort_first) in [(1, true), (1, false), (2, false)] {
        let mut script: Script = (0..24).map(|_| Vec::new()).collect();
        let abort = EngineRequest::Abort(vec![rid.clone(), rid.clone()]);
        let add = EngineRequest::Add(Box::new(request(&rid, 1, budget(3))));
        script[1].push(add);
        if abort_first {
            script[1].insert(0, abort);
        } else {
            script[abort_round].push(abort);
        }
        script[12].push(EngineRequest::Add(Box::new(request(&rid, 1, budget(5)))));
        let rows = checked_releases(Role::Plain, script).await;
        assert_eq!(
            rows,
            [(rid.clone(), tokens), (rid.clone(), 5)],
            "abort round {abort_round}, abort first {abort_first}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn compute_probe_yields_to_admitted_work_but_not_rejected_arrivals() {
    for role in [Role::Plain, Role::Prefill] {
        for valid in [false, true] {
            let timeout = Duration::from_secs(3);
            let health = Arc::new(Health::new(timeout, Instant::now()));
            let mut setup = if role == Role::Prefill {
                remote_wait_setup(role, timeout).0
            } else {
                Setup::default()
            };
            setup.health = vec![health.clone()];
            let device = fake_device(Layout::Single, 0, &setup);
            let plans = device.plans.clone();
            // An invalid Add arrives on every poll. Only the valid variant
            // also submits runnable work in the round that gets the check.
            let mut script: Script = (0..12)
                .map(|i| {
                    let rid = format!("invalid-{i}");
                    // Missing IDs fail ingress. An empty list reaches the
                    // scheduler and rejects the whole submission, so exercise
                    // that path separately from the valid business batch.
                    let mut invalid = if role == Role::Plain {
                        request(&rid, 1, budget(1))
                    } else {
                        disaggregated(&rid, 100 + i, 1, 1)
                    };
                    invalid.input_ids = (!valid && i % 2 == 0).then(Vec::new);
                    vec![EngineRequest::Add(Box::new(invalid))]
                })
                .collect();
            if valid {
                script[0].push(if role == Role::Plain {
                    add("business", 1, 8, 3)
                } else {
                    remote_request(1)
                });
            }
            let runtime = tokio::runtime::Handle::current();
            let (tx, rx) = tokio::sync::oneshot::channel();
            let mut first = Some((tx, health));
            let on_receive = Box::new(move || {
                if let Some((tx, health)) = first.take() {
                    let _ = tx.send(runtime.block_on(start_idle_check(health)));
                }
            });
            run_check_script(setup, device, script, 0, on_receive);
            assert!(rx.await.unwrap().await, "{role:?}, valid={valid}");
            let plans = plans.lock().unwrap();
            let rows: Vec<_> = plans.iter().flat_map(|(_, rids, _)| rids).collect();
            assert!(!rows.is_empty(), "no forward for {role:?}, valid={valid}");
            if valid {
                assert!(
                    rows.iter()
                        .all(|rid| matches!(rid.as_str(), "business" | "remote-1")),
                    "{role:?}: {rows:?}"
                );
            } else {
                assert_eq!(rows.len(), if role == Role::Plain { 2 } else { 1 });
                assert!(rows.iter().all(|rid| !rid.starts_with("invalid-")));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_remote_arrivals_cannot_starve_an_idle_probe() {
    // Query both at the first arrival and mid-stream, after preceding
    // bootstrap events have had a chance to affect the business clock.
    for skip_receives in [0, 3] {
        check_during_remote_arrivals(skip_receives);
    }
}

fn check_during_remote_arrivals(skip_receives: usize) {
    let timeout = Duration::from_secs(2);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let script = (0..8).map(|room| vec![remote_request(room)]).collect();
    let on_receive = first_check(Some((health.clone(), tokio::runtime::Handle::current())));
    run_decode_check(health, timeout, script, skip_receives, on_receive);
}

fn remote_request(room: u64) -> EngineRequest {
    EngineRequest::Add(Box::new(disaggregated(
        &format!("remote-{room}"),
        room,
        6,
        4,
    )))
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_retry_cannot_recover_while_waiting_for_a_row() {
    let timeout = Duration::from_secs(1);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let runtime = tokio::runtime::Handle::current();
    // Eight rows stay in remote prefill. Bootstrap one more request after
    // all eight have landed, then claim a retry before its first local plan.
    let mut script: Script = (0..16).map(|_| Vec::new()).collect();
    script[0] = (0..8).map(remote_request).collect();
    script[10] = vec![remote_request(8)];
    let owner = health.clone();
    let mut retry = Box::pin(async move { owner.check_forward().await });
    let mut round = 0;
    let checked = Arc::new(AtomicBool::new(false));
    let observed = checked.clone();
    let local = health.clone();
    let on_receive = Box::new(move || {
        runtime.block_on(async {
            match round {
                0 => {
                    assert!(local.snapshot().no_progress_since.is_none());
                    // Hold the loop at the claim boundary. Only the idle
                    // probe expires, never the control heartbeat.
                    let first = local.check_forward();
                    tokio::pin!(first);
                    loop {
                        tokio::select! {
                            result = &mut first => { assert!(!result); break; }
                            () = tokio::time::sleep(timeout / 4) => local.heartbeat(Instant::now()),
                        }
                    }
                    tokio::select! {
                        biased;
                        result = &mut retry => panic!("retry bypassed scheduling: {result}"),
                        () = std::future::ready(()) => {}
                    }
                }
                2 => {
                    assert!(local.snapshot().no_progress_since.is_some());
                    assert!(local.snapshot().last_business_success.is_none());
                    tokio::select! {
                        biased;
                        result = &mut retry => assert!(!result, "idle retry hid a blocked row"),
                        () = std::future::ready(()) => panic!("retry did not retire"),
                    }
                    assert!(!local.check_forward().await);
                    observed.store(true, Ordering::Relaxed);
                }
                _ => {}
            }
        });
        round += 1;
    });
    run_decode_check(health, timeout, script, 11, on_receive);
    assert!(checked.load(Ordering::Relaxed));
}

fn run_decode_check(
    health: Arc<Health>,
    timeout: Duration,
    script: Script,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
) {
    let (mut setup, _) = remote_wait_setup(Role::Decode, timeout);
    setup.health = vec![health];
    let device = fake_device(Layout::Single, 0, &setup);
    let idle = device.idle_forwards.clone();
    run_check_script(setup, device, script, skip_receives, on_receive);
    assert_eq!(*idle.lock().unwrap(), 1);
}

fn run_check_script(
    setup: Setup,
    device: FakeDevice,
    script: Script,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
) {
    let (mut listeners, addresses) = mesh_listeners(1);
    let frontend = FirstCheckFrontend {
        inner: ScriptedFrontend {
            input: None,
            script: script.into(),
            react: no_reaction,
            reacted: Vec::new(),
            replies: Arc::default(),
            finished: Arc::default(),
            outputs: Arc::default(),
        },
        skip_receives,
        on_receive,
    };
    let spec = RankSpec {
        rank: 0,
        layout: Layout::Single,
        tiers: Tiers::DeviceOnly,
        config: loop_config(0, false, &setup),
        setup,
        mesh_listener: listeners.pop().unwrap(),
        addresses,
        scheduler_observer: None,
        kv_events_progress: None,
    };
    thread::spawn(move || {
        run_rank(spec, device, None, || frontend, &AtomicBool::new(false)).unwrap()
    })
    .join()
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_with_all_rows_remote_prefilling() {
    let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(1));
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Decode).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.idle_forwards(0), 1);
    assert!(engine.released().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_cannot_recover_a_drained_business_stall() {
    let timeout = Duration::from_millis(400);
    let (setup, wire) = remote_wait_setup(Role::Decode, timeout);
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Decode).await;
    let _blocked = engine
        .client
        .generate(disaggregated("waiting-for-row", 99, 6, 4))
        .await
        .unwrap();
    let health = engine.ranks[0].health.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while health.snapshot().no_progress_since.is_none() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    assert!(engine.client.abort("waiting-for-row").await.unwrap());
    assert!(engine.client.abort("waiting-1").await.unwrap());
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.released().len() < 2 || health.snapshot().no_progress_since.is_some() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(engine.idle_forwards(0), 0);
    {
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.get_mut(&0).unwrap();
        room.sent = Some(1000);
        room.sent_by.push(0);
    }
    tokio::time::timeout(Duration::from_secs(3), async {
        while health.snapshot().last_business_success.is_none() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("the real D row must commit");
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn queued_prefill_probe_leaves_remote_wait_business_budget_idle() {
    let timeout = Duration::from_secs(1);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.held_probe_admission_rank = Some(0);
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Prefill).await;
    let health = engine.ranks[0].health.as_ref().unwrap();
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    let check = tokio::spawn({
        let health = health.clone();
        async move { health.check_forward().await }
    });
    let gate = engine.ranks[0].probe_admission_gate.as_ref().unwrap();
    tokio::time::timeout(timeout, async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("P must admit a real compute probe");
    gate.open();
    admission_on_every_rank(&engine).await;
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().no_progress_since.is_none());
    assert!(!check.is_finished());
    wire.lock().unwrap().rooms.get_mut(&0).unwrap().preallocated = Some(1);
    assert!(check.await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_after_slow_owner_handshake() {
    // Delay just one owner past the mesh operation timeout. Both its TP
    // follower and the other DP owner must wait for registration.
    for layout in [Layout::Tp(2), Layout::TpDp { tp: 2, dp: 2 }] {
        let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_millis(500));
        setup.owner_handshake_delay = Duration::from_millis(1100);
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        assert_eq!(check_health(&engine).await, vec![true; layout.sizes().2]);
        for rank in &engine.ranks {
            assert_eq!(rank.idle_synchronizations.load(Ordering::Relaxed), 1);
        }
    }
}

#[test]
fn decode_liveness_after_peer_pause() {
    let timeout = Duration::from_millis(500);
    let (mut setup, _) = remote_wait_setup(Role::Decode, timeout);
    let local = Arc::new(Health::new(timeout, Instant::now()));
    let peer = Arc::new(Health::new(timeout, Instant::now()));
    setup.health = vec![local.clone(), peer.clone()];
    let (_keep_open, input) = std::sync::mpsc::channel();
    let (tx, peer_input) = std::sync::mpsc::channel();
    let rt = tokio::runtime::Runtime::new().unwrap();
    run_scripted_live(
        Layout::Dp(2),
        0,
        Tiers::DeviceOnly,
        setup,
        vec![vec![], vec![]],
        no_reaction,
        LiveRun {
            inputs: vec![input, peer_input],
            drive: |_: &[LiveObservation], stop: &AtomicBool| {
                let transition = |request, expected| {
                    let (ack, received) = std::sync::mpsc::channel();
                    tx.send((vec![EngineRequest::Control(Box::new(request))], ack))
                        .unwrap();
                    received.recv_timeout(Duration::from_secs(5)).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while peer.snapshot().lifecycle != expected {
                        assert!(Instant::now() < deadline);
                        thread::sleep(Duration::from_millis(1));
                    }
                };
                transition(pause("keep"), HealthLifecycle::Maintenance);
                assert!(!rt.block_on(peer.check_forward()));
                let during = rt.block_on(local.check_forward());
                thread::sleep(timeout + Duration::from_millis(50));
                transition(resume(), HealthLifecycle::Serving);
                assert!(
                    rt.block_on(local.check_forward()),
                    "healthy peer stayed faulted"
                );
                assert!(rt.block_on(peer.check_forward()));
                assert!(during);
                stop.store(true, Ordering::Relaxed);
            },
        },
    );
}
