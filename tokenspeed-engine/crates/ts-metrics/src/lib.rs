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

//! The engine's metrics (`metrics/collector.py`), produced in Rust (RFC
//! 0002, "Metrics").
//!
//! Every metric keeps the name, labels and buckets the Python engine gave
//! it, and reaches the same two outputs:
//!
//! * Prometheus: each exporter owns standard real-PID multiprocess files in
//!   a private directory below `PROMETHEUS_MULTIPROC_DIR/rust` (`prom`). The
//!   engine's collector merges those files and the Python writers' root files
//!   once, preserving the standard aggregation semantics.
//! * Output plugins: each update is a `MetricEvent` for the node's relay
//!   process (`relay`), which runs the plugins; a gauge left unchanged is
//!   re-sent at most once a second.
//!
//! Metrics never fail serving: an output that errors is logged and skipped.

/// Request observations that may also be grouped by media presence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestMetricKind {
    /// Role-local first-token latency.
    Ttft,
    /// Output chunk gap per new token.
    Tpot,
    /// Input length of an ended request.
    PromptTokens,
}

const TTFT_BUCKETS: &[f64] = &[
    0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];
const TPOT_BUCKETS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
];

/// Stable classification captured from normalized request media at admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestMedia {
    /// No media items.
    Text,
    /// Non-video media, including audio; this is not an image-only label.
    /// Audio-specific classification is outside the current scope.
    Multimodal,
    /// At least one video item, including pre-extracted video frames.
    Video,
}

impl RequestMedia {
    /// Bounded label shared by Prometheus and output reporters.
    pub fn label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Multimodal => "multimodal",
            Self::Video => "video",
        }
    }
}

mod peer;
pub use peer::{PeerMetrics, QueuedPeerRead};
mod encoder;
pub use encoder::{EncoderMetrics, EncoderTransferMetrics};

mod prom;
mod relay;

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub use relay::MetricEvent;

use crate::{
    prom::{BatchWriter, PromFiles},
    relay::RelaySender,
};

/// A failure to set an output up.
#[derive(Debug, thiserror::Error)]
pub enum MetricsError {
    /// A file or thread could not be created.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The relay could not be reached.
    #[error("metrics relay: {0}")]
    Relay(#[from] zeromq::ZmqError),
}

/// Where the metrics go.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetricsConfig {
    /// `PROMETHEUS_MULTIPROC_DIR`, when the Prometheus reporter is selected.
    pub prometheus_dir: Option<PathBuf>,
    /// The node's relay endpoint, when an output plugin is selected.
    pub relay_endpoint: Option<String>,
}

#[derive(Debug)]
enum Prometheus {
    Immediate(Mutex<PromFiles>),
    Batched(BatchWriter),
}

/// One producer's outputs, shared by its metrics.
#[derive(Debug)]
pub struct Exporter {
    prom: Option<Prometheus>,
    relay: Option<RelaySender>,
}

impl Exporter {
    /// Publish immediately for callers that read a sample back after writing it.
    pub fn new(config: &MetricsConfig) -> Result<Arc<Self>, MetricsError> {
        Self::open(config, |dir| {
            Ok(Prometheus::Immediate(Mutex::new(PromFiles::new(dir))))
        })
    }

    /// Coalesce Prometheus snapshots off the serving threads. Relay events stay per update.
    pub fn for_serving(config: &MetricsConfig) -> Result<Arc<Self>, MetricsError> {
        Self::open(config, |dir| {
            BatchWriter::start(dir, Duration::from_millis(100)).map(Prometheus::Batched)
        })
    }

    fn open(
        config: &MetricsConfig,
        prometheus: impl FnOnce(PathBuf) -> std::io::Result<Prometheus>,
    ) -> Result<Arc<Self>, MetricsError> {
        let relay = match &config.relay_endpoint {
            Some(endpoint) => Some(RelaySender::connect(endpoint)?),
            None => None,
        };
        Ok(Arc::new(Self {
            prom: config.prometheus_dir.clone().map(prometheus).transpose()?,
            relay,
        }))
    }

    /// Events the relay feed dropped on a full queue.
    pub fn dropped_events(&self) -> u64 {
        self.relay.as_ref().map_or(0, RelaySender::dropped)
    }

    fn write<'a>(
        &self,
        prefix: &'static str,
        samples: impl IntoIterator<Item = (&'a Arc<str>, f64)>,
    ) {
        match &self.prom {
            None => (),
            Some(Prometheus::Batched(writer)) => writer.record(prefix, samples.into_iter()),
            Some(Prometheus::Immediate(prom)) => {
                let mut files = prom.lock().expect("metrics files lock");
                for (key, value) in samples {
                    if let Err(error) = files.write(prefix, key, value) {
                        tracing::warn!(%error, prefix, "writing a Prometheus multiprocess file failed");
                    }
                }
            }
        }
    }

    fn emit(&self, event: impl FnOnce() -> MetricEvent) {
        if let Some(relay) = &self.relay {
            relay.emit(&event());
        }
    }

    fn emits(&self) -> bool {
        self.relay.is_some()
    }
}

/// How a raw-output gauge update that changes nothing is throttled.
const GAUGE_SNAPSHOT_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Counter,
    Gauge,
    Histogram,
}

#[derive(Debug)]
struct Series {
    labels: Vec<(String, String)>,
    /// Counter total or gauge value.
    value: f64,
    /// Histogram: observations per bucket (not cumulative), the last
    /// `+Inf`; and their sum.
    buckets: Vec<f64>,
    sum: f64,
    /// Prometheus keys: the sample's, then each bucket's.
    key: Arc<str>,
    bucket_keys: Vec<Arc<str>>,
    last_gauge: Option<(f64, Instant)>,
}

/// One metric family: a counter, gauge or histogram with fixed label names.
#[derive(Debug)]
pub struct Metric {
    name: &'static str,
    /// The name its raw events carry: a counter's gains `_total`.
    event_name: String,
    help: &'static str,
    labelnames: Vec<&'static str>,
    kind: Kind,
    /// Histogram bounds, `+Inf` last.
    bounds: Vec<f64>,
    exporter: Arc<Exporter>,
    series: Mutex<HashMap<Vec<String>, Series>>,
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64)
}

impl Metric {
    fn new(
        exporter: &Arc<Exporter>,
        kind: Kind,
        name: &'static str,
        help: &'static str,
        labelnames: &[&'static str],
        bounds: &[f64],
    ) -> Self {
        let event_name = if kind == Kind::Counter && !name.ends_with("_total") {
            format!("{name}_total")
        } else {
            name.to_owned()
        };
        let mut bounds = bounds.to_vec();
        if kind == Kind::Histogram && bounds.last() != Some(&f64::INFINITY) {
            bounds.push(f64::INFINITY);
        }
        Self {
            name,
            event_name,
            help,
            labelnames: labelnames.to_vec(),
            kind,
            bounds,
            exporter: Arc::clone(exporter),
            series: Mutex::new(HashMap::new()),
        }
    }

    /// A counter (`MetricFactory.counter`).
    pub fn counter(
        exporter: &Arc<Exporter>,
        name: &'static str,
        help: &'static str,
        labelnames: &[&'static str],
    ) -> Self {
        Self::new(exporter, Kind::Counter, name, help, labelnames, &[])
    }

    /// A gauge aggregated across processes by its maximum (`livemax`, the
    /// mode every engine gauge uses).
    pub fn gauge(
        exporter: &Arc<Exporter>,
        name: &'static str,
        help: &'static str,
        labelnames: &[&'static str],
    ) -> Self {
        Self::new(exporter, Kind::Gauge, name, help, labelnames, &[])
    }

    /// A histogram over `buckets` (`+Inf` is added).
    pub fn histogram(
        exporter: &Arc<Exporter>,
        name: &'static str,
        help: &'static str,
        labelnames: &[&'static str],
        buckets: &[f64],
    ) -> Self {
        Self::new(exporter, Kind::Histogram, name, help, labelnames, buckets)
    }

    fn with_series<R>(&self, values: &[&str], update: impl FnOnce(&mut Series) -> R) -> R {
        assert_eq!(
            values.len(),
            self.labelnames.len(),
            "metric {} takes labels {:?}",
            self.name,
            self.labelnames
        );
        let mut series = self.series.lock().expect("metric series lock");
        let key: Vec<String> = values.iter().map(|&value| value.to_owned()).collect();
        let mut created = false;
        let entry = series.entry(key).or_insert_with(|| {
            created = true;
            let labels: Vec<(&str, &str)> = self
                .labelnames
                .iter()
                .copied()
                .zip(values.iter().copied())
                .collect();
            let sample = match self.kind {
                Kind::Counter => format!("{}_total", self.name),
                Kind::Gauge => self.name.to_owned(),
                Kind::Histogram => format!("{}_sum", self.name),
            };
            let bucket_keys = if self.kind == Kind::Histogram {
                let bucket = format!("{}_bucket", self.name);
                self.bounds
                    .iter()
                    .map(|&bound| {
                        let le = prom::le_label(bound);
                        let mut with_le = labels.clone();
                        with_le.push(("le", &le));
                        prom::sample_key(self.name, &bucket, &with_le, self.help).into()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Series {
                labels: labels
                    .iter()
                    .map(|&(name, value)| (name.to_owned(), value.to_owned()))
                    .collect(),
                value: 0.0,
                buckets: vec![0.0; self.bounds.len()],
                sum: 0.0,
                key: prom::sample_key(self.name, &sample, &labels, self.help).into(),
                bucket_keys,
                last_gauge: None,
            }
        });
        if created && self.kind == Kind::Histogram {
            // As `prometheus_client` does: every bucket of a new series is
            // stored, so the scrape shows the empty ones too.
            self.exporter.write(
                "histogram",
                std::iter::once(&entry.key)
                    .chain(&entry.bucket_keys)
                    .map(|key| (key, 0.0)),
            );
        }
        update(entry)
    }

    fn event(
        &self,
        operation: &'static str,
        value: f64,
        labels: &[(String, String)],
        weight: i64,
    ) -> MetricEvent {
        MetricEvent {
            timestamp_ns: now_ns(),
            metric: self.event_name.clone(),
            operation,
            value,
            labels: labels.to_vec(),
            weight,
        }
    }

    /// Add `amount` (non-negative) to a counter.
    pub fn inc(&self, labels: &[&str], amount: f64) {
        assert_eq!(self.kind, Kind::Counter, "{} is not a counter", self.name);
        assert!(amount >= 0.0, "counters cannot decrease");
        self.with_series(labels, |series| {
            series.value += amount;
            self.exporter
                .write("counter", [(&series.key, series.value)]);
            self.exporter
                .emit(|| self.event("inc", amount, &series.labels, 1));
        });
    }

    /// Set a gauge.
    pub fn set(&self, labels: &[&str], value: f64) {
        assert_eq!(self.kind, Kind::Gauge, "{} is not a gauge", self.name);
        self.with_series(labels, |series| {
            series.value = value;
            self.exporter.write("gauge_livemax", [(&series.key, value)]);
            if !self.exporter.emits() {
                return;
            }
            let now = Instant::now();
            // Idle rounds must not queue a duplicate event each.
            if let Some((last, at)) = series.last_gauge {
                if last == value && now.duration_since(at) < GAUGE_SNAPSHOT_INTERVAL {
                    return;
                }
            }
            self.exporter
                .emit(|| self.event("set", value, &series.labels, 1));
            series.last_gauge = Some((value, now));
        });
    }

    /// Record one histogram observation.
    pub fn observe(&self, labels: &[&str], value: f64) {
        self.observe_weighted(labels, value, value, 1);
    }

    /// Record a per-token interval: `interval` over `num_tokens` tokens,
    /// as `num_tokens` observations of their mean that sum to `interval`.
    pub fn observe_batched(&self, labels: &[&str], interval: f64, num_tokens: i64) {
        if num_tokens <= 0 {
            return;
        }
        self.observe_weighted(labels, interval / num_tokens as f64, interval, num_tokens);
    }

    // Only the Prometheus sum retains total exactly. Raw events carry the mean
    // and weight; reconstructing their product can introduce floating-point rounding.
    fn observe_weighted(&self, labels: &[&str], value: f64, total: f64, weight: i64) {
        assert_eq!(
            self.kind,
            Kind::Histogram,
            "{} is not a histogram",
            self.name
        );
        self.with_series(labels, |series| {
            series.sum += total;
            let bucket = self
                .bounds
                .iter()
                .position(|&bound| value <= bound)
                .map(|index| {
                    series.buckets[index] += weight as f64;
                    (&series.bucket_keys[index], series.buckets[index])
                });
            self.exporter.write(
                "histogram",
                std::iter::once((&series.key, series.sum)).chain(bucket),
            );
            self.exporter
                .emit(|| self.event("observe", value, &series.labels, weight));
        });
    }
}

/// The engine's labels: `model_name`, `app_key` and the attention-DP rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineLabels {
    /// `--served-model-name`.
    pub model_name: String,
    /// `--app-key`, empty when unset.
    pub app_key: String,
    /// The attention-DP rank.
    pub dp_rank: i64,
}

/// Committed scheduler GDS totals, independent of allocator ownership.
#[derive(Debug, Clone, Copy, Default)]
pub struct GdsStats {
    /// Normal recovery unit evictions.
    pub evicted_units: u64,
    /// Unused fresh units rejected under pressure.
    pub retention_rejections: u64,
    /// Explicitly demoted units reclaimed.
    pub demoted_units: u64,
    /// Selected units with a Host dependency.
    pub mixed_tier_units: u64,
    /// Device blocks with no recovery consumer.
    pub orphan_blocks: u64,
    /// Blocks reclaimed by the capacity fallback.
    pub fallback_blocks: u64,
    /// Recovery routes lost to the capacity fallback.
    pub fallback_units: u64,
    /// Current normal-eviction watermark.
    pub watermark: f64,
    /// Recovery identities discarded by joint retention.
    pub logical_evictions: u64,
    /// Fresh recovery identities rejected by joint retention.
    pub logical_rejections: u64,
    /// Physical Device copies released by joint plans.
    pub device_copies_released: u64,
    /// Required Host destinations reserved before Device reuse.
    pub host_copies_reserved: u64,
    /// Optional Host replicas skipped without logical loss.
    pub host_copy_rejections: u64,
    /// Host copies safely released because the same keys are already on Disk.
    pub host_clean_copies_released: u64,
    /// Routes requiring published Disk data, possibly also reserved Host data.
    pub disk_recoverable_units: u64,
    /// Routes made unavailable by Disk residency loss.
    pub disk_route_losses: u64,
    /// In-forward targets planned before allocation.
    pub checkpoint_planned: u64,
    /// Plans that acquired all extra State output blocks.
    pub checkpoint_allocated: u64,
    /// Outputs whose computed frontier reached their target.
    pub checkpoint_materialized: u64,
    /// Extra outputs whose publication committed.
    pub checkpoint_published: u64,
    /// Allocated outputs retired without publication.
    pub checkpoint_cancelled: u64,
    /// Additional State blocks allocated for in-forward outputs.
    pub checkpoint_extra_blocks: u64,
    /// Optional allocation failures handled at the same chunk-end target.
    pub checkpoint_chunk_end_fallbacks: u64,
    /// Produced checkpoints charged once on committed fresh logical rejection.
    pub checkpoint_fresh_rejected: u64,
    /// Extra State blocks paid for those rejected checkpoints.
    pub checkpoint_rejected_extra_blocks: u64,
    /// Rejected production receipts without runtime byte and GPU cost samples.
    pub checkpoint_rejected_unmeasured: u64,
    /// Selection plans committed to the cache.
    pub committed_plans: u64,
    /// CPU wall time selecting committed plans, excluding failed attempts.
    pub planning_nanoseconds: u64,
    /// Current recovery units with a ready legal route.
    pub ready_units: u64,
    /// Ready units requiring no Host load, a subset of ready_units.
    pub device_ready_units: u64,
    /// Units waiting for an already-reserved necessary migration.
    pub pending_units: u64,
    /// Registered units without a ready or promised legal route.
    pub broken_units: u64,
    /// Current registered recovery points.
    pub dependency_points: u64,
    /// Current shared dependency ranges.
    pub dependency_ranges: u64,
    /// Current component leaves of those ranges.
    pub dependency_leaves: u64,
    /// Current Host pressure-domain watermark.
    pub host_watermark: f64,
}

const ENGINE_LABELS: [&str; 3] = ["model_name", "app_key", "dp_rank"];

/// Native Ready populations at one scheduling instant. Imports include
/// requests in preparation or execution and can overlap the other states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadyCounts {
    /// Candidates still available at their landing replica.
    pub unclaimed: usize,
    /// Claimed work being prepared for this replica to run.
    pub preparing: usize,
    /// Frontend accepted, waiting for a native execution slot.
    pub accepted_waiting: usize,
    /// Outstanding imported requests on this replica.
    pub imports: usize,
    /// Bootstrapping or submitted, before receiving a native slot.
    pub pending_admission: usize,
    /// Cancelled source or destination reservations waiting for proof of write retirement.
    pub awaiting_retirement: usize,
}

/// The executor selected by an exclusive claim at the source.
pub enum ClaimExecutor {
    /// The landing replica.
    Local,
    /// A different replica.
    Remote,
}

/// Rank-local terminal observation of an actual D-to-D write job.
pub enum WriteOutcome {
    /// Every payload byte landed.
    Success,
    /// The worker failed and all access is known to have retired.
    Failed,
    /// Access may remain active; both reservations stay pinned.
    Quarantined,
}

/// Physical pool releases since startup; cache-reference removal is not a release.
#[derive(Debug, Clone, Copy)]
pub struct CacheReleaseStats {
    /// Cache group in the model's fixed cache geometry.
    pub group_id: u32,
    /// Host L2 if true, Device L1 otherwise.
    pub host: bool,
    /// Child slots whose last owning references have been released.
    pub child_slots: u64,
    /// Parents returned to the shared pool after their last child left.
    pub parents: u64,
}

/// A request-local PD phase, observed once when its ending milestone is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum PdPhase {
    /// Scheduler submission to bootstrap agreement, on either PD role.
    BootstrapWait,
    /// P bootstrap agreement to its first forward plan.
    PrefillScheduleWait,
    /// P first forward plan to its first dispatch.
    PrefillDispatchWait,
    /// P first dispatch to the final prompt chunk's commit.
    Prefill,
    /// P prompt completion to observing transfer completion.
    PrefillKvTransferTail,
    /// D bootstrap agreement to reserving remote-prefill landing pages.
    DecodeKvReserveWait,
    /// D landing admission to observing complete KV and bootstrap-token arrival.
    DecodeKvArrivalWait,
}

impl PdPhase {
    /// Every phase, in the order used by the metric collector.
    pub const ALL: [Self; 7] = [
        Self::BootstrapWait,
        Self::PrefillScheduleWait,
        Self::PrefillDispatchWait,
        Self::Prefill,
        Self::PrefillKvTransferTail,
        Self::DecodeKvReserveWait,
        Self::DecodeKvArrivalWait,
    ];

    fn definition(self) -> (&'static str, &'static str) {
        match self {
            Self::BootstrapWait => (
                "tokenspeed:pd_bootstrap_wait_seconds",
                "PD scheduler submission to bootstrap agreement, once per request.",
            ),
            Self::PrefillScheduleWait => (
                "tokenspeed:pd_prefill_schedule_wait_seconds",
                "P bootstrap agreement to its first forward plan, once per request.",
            ),
            Self::PrefillDispatchWait => (
                "tokenspeed:pd_prefill_dispatch_wait_seconds",
                "P first forward plan to first dispatch, including DP agreement, once per request.",
            ),
            Self::Prefill => (
                "tokenspeed:pd_prefill_time_seconds",
                "P first dispatch to final prompt commit, including all chunks and host waits, once per request.",
            ),
            Self::PrefillKvTransferTail => (
                "tokenspeed:pd_prefill_kv_transfer_tail_seconds",
                "P prompt completion to observing transfer completion, excluding earlier overlapping transfer, once per request.",
            ),
            Self::DecodeKvReserveWait => (
                "tokenspeed:pd_decode_kv_reserve_wait_seconds",
                "D bootstrap agreement to reserving KV landing pages, once per request.",
            ),
            Self::DecodeKvArrivalWait => (
                "tokenspeed:pd_decode_kv_arrival_wait_seconds",
                "D landing admission to complete KV and bootstrap-token arrival, including preparation and P execution, once per request.",
            ),
        }
    }
}

/// The scheduler loop's metrics (`EngineMetrics`), on the attention-TP
/// group's first rank.
#[derive(Debug)]
pub struct EngineMetrics {
    /// Logical peer metrics for this DP owner.
    pub peer: Arc<PeerMetrics>,
    labels: [String; 3],
    ready_claims: Metric,
    ready_population: Metric,
    last_ready: Option<ReadyCounts>,
    spec_decode_accept_length: Metric,
    request_spec_decode_accept_length: Metric,
    prefix_cache_hit_ratio: Metric,
    prefix_device_hit_ratio: Metric,
    prefix_host_hit_ratio: Metric,
    decode_prefix_cache_hit_ratio: Metric,
    decode_prefix_prompt_tokens: Metric,
    decode_prefix_hit_tokens: Metric,
    kv_cache_resident_usage_perc: Metric,
    num_resident_kv_tokens: Metric,
    host_cache_blocks: Metric,
    host_cache_entries: Metric,
    request_completion_tokens: Metric,

    num_requests_running: Metric,
    num_requests_inflight: Metric,
    num_requests_waiting: Metric,
    num_requests_resident: Metric,
    num_active_decode_slots: Metric,
    num_decode_ready_waiting_reqs: Metric,
    kv_cache_usage: Metric,
    iteration_tokens: Metric,
    completed_forward_batches: Metric,
    target_forward_dispatches: Metric,
    completed_forward_requests: Metric,
    computed_prefill_tokens: Metric,
    spec_decode_num_accepted_tokens: Metric,
    spec_decode_num_draft_tokens: Metric,
    spec_decode_num_drafts: Metric,
    jit_serving_compiles: Metric,
    jit_serving_compile_seconds: Metric,
    num_nan_aborted_requests: Metric,
    num_capacity_aborted_requests: Metric,
    num_preemptions: Metric,
    request_queue_time: Metric,
    decode_ready_wait: Metric,
    pd_phases: [Metric; 7],
    /// Active (non-reclaimable) KV occupancy.
    kv_token_usage: Metric,
    num_used_tokens: Metric,
    num_free_tokens: Metric,
    /// PD queues: the role-specific names fluentllm reports.
    num_prefill_prealloc_queue_reqs: Metric,
    num_prefill_inflight_queue_reqs: Metric,
    num_decode_prealloc_queue_reqs: Metric,
    num_decode_kv_wait_reqs: Metric,
    num_decode_transfer_queue_reqs: Metric,
    num_retracted_queue_reqs: Metric,
    /// Request tokens: generated, prompt, and prompt tokens served from the
    /// prefix cache.
    generation_tokens: Metric,
    prompt_tokens: Metric,
    cache_hit_tokens: Metric,
    /// Per-request latency, with the role's own boundaries.
    time_to_first_token: Metric,
    prefill_execution_time: Metric,
    prefill_execution_time_by_new_tokens: Metric,
    prefill_new_tokens_buckets: Vec<u64>,
    classified_request: [Metric; 3],
    request_time: Metric,
    decode_time: Metric,
    time_per_output_token: Metric,
    e2e_time_per_output_token: Metric,
    completion_tokens: Metric,
    /// Admissions waiting for their grammar to compile.
    grammar_queue: Metric,
    /// Cumulative prefix-cache accounting by tier.
    prefix_prompt_tokens: Metric,
    prefix_device_hit_tokens: Metric,
    prefix_host_hit_tokens: Metric,
    prefix_peer_hit_tokens: Metric,
    prefix_host_gain_tokens: Metric,
    prefix_unresumable_kv_tokens: Metric,
    prefix_l3_hit_tokens: Metric,
    gds_outcomes: Metric,
    gds_watermark: Metric,
    gds_host_watermark: Metric,
    gds_recovery_units: Metric,
    gds_dependency_metadata: Metric,
    gds_plan_seconds: Metric,
    checkpoint_events: Metric,
    exported_gds: GdsStats,
    cache_releases: Metric,
    exported_cache_releases: Vec<CacheReleaseStats>,
    /// Serving-time compile totals already exported.
    exported_compiles: u64,
    exported_compile_seconds: f64,
}

impl EngineMetrics {
    /// The metrics, exported through `exporter`.
    pub fn new(exporter: &Arc<Exporter>, labels: &EngineLabels) -> Self {
        let names = &ENGINE_LABELS;
        Self {
            peer: Arc::new(PeerMetrics::new(exporter, labels)),
            ready_claims: Metric::counter(
                exporter,
                "tokenspeed:decode_ready_claims",
                "Exclusive Ready claims confirmed by all source ranks, one per logical claim.",
                &["model_name", "app_key", "dp_rank", "executor"],
            ),
            ready_population: Metric::gauge(
                exporter,
                "tokenspeed:decode_ready_requests",
                "Native Ready request counts by state. Imports can overlap the other states.",
                &["model_name", "app_key", "dp_rank", "state"],
            ),
            last_ready: None,
            spec_decode_accept_length: Metric::histogram(
                exporter,
                "tokenspeed:spec_decode_accept_length",
                "Accepted tokens including bonus per verify request-slot.",
                names,
                &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
            ),
            request_spec_decode_accept_length: Metric::histogram(
                exporter,
                "tokenspeed:request_spec_decode_accept_length",
                "Mean output tokens per verify round, including bonus, per ended speculative request.",
                names,
                &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
            ),
            prefix_cache_hit_ratio: Metric::histogram(
                exporter,
                "tokenspeed:prefix_cache_hit_ratio",
                "Admission cache hits divided by prompt tokens, weighted by prompt tokens.",
                names,
                &[0.0, 0.25, 0.5, 0.75, 1.0],
            ),
            prefix_device_hit_ratio: Metric::histogram(
                exporter,
                "tokenspeed:prefix_device_hit_ratio",
                "Admission Device cache hits divided by prompt tokens, weighted by prompt tokens.",
                names,
                &[0.0, 0.25, 0.5, 0.75, 1.0],
            ),
            prefix_host_hit_ratio: Metric::histogram(
                exporter,
                "tokenspeed:prefix_host_hit_ratio",
                "Admission Host cache hits divided by prompt tokens, weighted by prompt tokens.",
                names,
                &[0.0, 0.25, 0.5, 0.75, 1.0],
            ),
            decode_prefix_cache_hit_ratio: Metric::histogram(
                exporter,
                "tokenspeed:decode_prefix_cache_hit_ratio",
                "Decode-local admission cache hits divided by prompt tokens, weighted by prompt tokens.",
                names,
                &[0.0, 0.25, 0.5, 0.75, 1.0],
            ),
            decode_prefix_prompt_tokens: Metric::counter(
                exporter,
                "tokenspeed:decode_prefix_prompt_tokens",
                "Prompt tokens admitted by the decode-local scheduler.",
                names,
            ),
            decode_prefix_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:decode_prefix_hit_tokens",
                "Prompt tokens served by the decode-local prefix cache at admission.",
                names,
            ),
            kv_cache_resident_usage_perc: Metric::gauge(
                exporter,
                "tokenspeed:kv_cache_resident_usage_perc",
                "Resident KV pages including reclaimable prefix entries divided by usable pages, 0-1.",
                names,
            ),
            num_resident_kv_tokens: Metric::gauge(
                exporter,
                "tokenspeed:num_resident_kv_tokens",
                "KV tokens held by resident pages including reclaimable prefix entries.",
                names,
            ),
            host_cache_blocks: Metric::gauge(
                exporter,
                "tokenspeed:host_cache_blocks",
                "Host physical LCM parent blocks by state: total or free. Occupied parents equal total minus free; partially used parents count as occupied.",
                &["model_name", "app_key", "dp_rank", "state"],
            ),
            host_cache_entries: Metric::gauge(
                exporter,
                "tokenspeed:host_cache_entries",
                "Host cache entries by state: cached or pinned. Pinned is a subset; entries are not physical LCM parents.",
                &["model_name", "app_key", "dp_rank", "state"],
            ),
            request_completion_tokens: Metric::histogram(
                exporter,
                "tokenspeed:request_completion_tokens",
                "Output tokens per ended request, including a prefill bootstrap token.",
                names,
                &[0.0, 1.0, 8.0, 32.0, 128.0, 512.0, 2048.0, 8192.0],
            ),

            labels: [
                labels.model_name.clone(),
                labels.app_key.clone(),
                labels.dp_rank.to_string(),
            ],
            num_requests_running: Metric::gauge(
                exporter,
                "tokenspeed:num_requests_running",
                "Requests in the dispatched forward batch, excluding idle padding and transfer waits.",
                names,
            ),
            num_requests_inflight: Metric::gauge(
                exporter,
                "tokenspeed:num_requests_inflight",
                "Requests admitted and not finished, including PD transfer and waiting states.",
                names,
            ),
            num_requests_waiting: Metric::gauge(
                exporter,
                "tokenspeed:num_requests_waiting",
                "Requests waiting for scheduler admission, restore, a decode execution permit, or pause resume.",
                names,
            ),
            num_requests_resident: Metric::gauge(
                exporter,
                "tokenspeed:num_requests_resident",
                "Requests holding a request-pool slot, including requests whose in-flight work is draining.",
                names,
            ),
            num_active_decode_slots: Metric::gauge(
                exporter,
                "tokenspeed:num_active_decode_slots",
                "Decode permits held by requests or their in-flight operations, including restore reservations.",
                names,
            ),
            num_decode_ready_waiting_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_decode_ready_waiting_reqs",
                "Resident requests whose KV is ready but that have no execution permit.",
                names,
            ),
            kv_cache_usage: Metric::gauge(
                exporter,
                "tokenspeed:kv_cache_usage_perc",
                "Fraction of device KV pages in use (0-1).",
                names,
            ),
            iteration_tokens: Metric::histogram(
                exporter,
                "tokenspeed:iteration_tokens_total",
                "Tokens scheduled in one scheduler forward step.",
                names,
                &[
                    0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0,
                    4096.0, 8192.0,
                ],
            ),
            completed_forward_batches: Metric::counter(
                exporter,
                "tokenspeed:completed_forward_batches",
                "Completed target-model forwards containing requests of the named phase; excludes idle padding.",
                &["model_name", "app_key", "dp_rank", "phase"],
            ),
            target_forward_dispatches: Metric::counter(
                exporter,
                "tokenspeed:target_forward_dispatches",
                "Target-model forward dispatches including idle collective participation, excluding draft forwards and cache-only work.",
                names,
            ),
            completed_forward_requests: Metric::counter(
                exporter,
                "tokenspeed:completed_forward_requests",
                "Request rows in completed target-model forwards by phase; includes recomputation.",
                &["model_name", "app_key", "dp_rank", "phase"],
            ),
            computed_prefill_tokens: Metric::counter(
                exporter,
                "tokenspeed:computed_prefill_tokens",
                "Extend input tokens in completed target-model forwards; includes recomputation and excludes cache hits.",
                names,
            ),
            spec_decode_num_accepted_tokens: Metric::counter(
                exporter,
                "tokenspeed:spec_decode_num_accepted_tokens",
                "Accepted speculative draft tokens (excludes the bonus token sampled after verify).",
                names,
            ),
            spec_decode_num_draft_tokens: Metric::counter(
                exporter,
                "tokenspeed:spec_decode_num_draft_tokens",
                "Draft tokens proposed across verify steps.",
                names,
            ),
            spec_decode_num_drafts: Metric::counter(
                exporter,
                "tokenspeed:spec_decode_num_drafts",
                "Number of speculative verify rounds (per request-slot).",
                names,
            ),
            jit_serving_compiles: Metric::counter(
                exporter,
                "tokenspeed:jit_serving_compiles",
                "Triton and CuTe DSL kernel compilations after startup; each one stalls the forward thread.",
                names,
            ),
            jit_serving_compile_seconds: Metric::counter(
                exporter,
                "tokenspeed:jit_serving_compile_seconds",
                "Wall time spent in Triton and CuTe DSL kernel compilations after startup.",
                names,
            ),
            num_nan_aborted_requests: Metric::counter(
                exporter,
                "tokenspeed:num_nan_aborted_requests",
                "Requests terminated by the NaN guard (NaN in logits or an out-of-vocab sampled \
                 token id).",
                names,
            ),
            num_capacity_aborted_requests: Metric::counter(
                exporter,
                "tokenspeed:num_capacity_aborted_requests",
                "Requests the scheduler aborted because a capacity retraction could not image its \
                 victim (retraction snapshot pool, image rows or Host L2 exhausted), or because a \
                 lone request made no progress for 4096 consecutive scheduler plans; clients may \
                 resubmit them. Forced retractions from --debug-force-retraction-interval aborted \
                 the same way count too.",
                names,
            ),
            num_preemptions: Metric::counter(
                exporter,
                "tokenspeed:num_preemptions",
                "Requests preempted by a capacity retraction: the scheduler suspended a resident \
                 request (its pages imaged to the Host snapshot pool; it later resumes by \
                 restore, nothing is recomputed) to free Device pages for a blocked admission. \
                 One increment per retraction victim per round, counted from the plan's \
                 snapshot-store ops; forced retractions from --debug-force-retraction-interval \
                 count too. A retraction whose victim cannot be imaged aborts it instead — see \
                 tokenspeed:num_capacity_aborted_requests.",
                names,
            ),
            request_queue_time: Metric::histogram(
                exporter,
                "tokenspeed:request_queue_time_seconds",
                "Wall time from submission to the scheduler's waiting queue to first dispatch \
                 into a forward batch, observed once per request. Grammar-compile, pause-hold, \
                 and EPD embedding waits precede submission and are excluded, as are \
                 frontend and IPC wait.",
                names,
                &[
                    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0,
                    60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0,
                ],
            ),
            decode_ready_wait: Metric::histogram(
                exporter,
                "tokenspeed:decode_ready_wait_seconds",
                "Wall time on the decode role from observing complete prefill KV arrival \
                 to first decode forward dispatch, observed once per request. Requests \
                 cancelled or finished before decode dispatch are excluded. This wait is \
                 part of the decode role's time to first token, not its decode time.",
                names,
                &[
                    0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.5, 1.0, 2.0, 5.0,
                    10.0, 30.0, 60.0, 120.0,
                ],
            ),
            pd_phases: PdPhase::ALL.map(|phase| {
                let (name, help) = phase.definition();
                Metric::histogram(
                    exporter,
                    name,
                    help,
                    names,
                    &[
                        0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0,
                        2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
                    ],
                )
            }),
            kv_token_usage: Metric::gauge(
                exporter,
                "tokenspeed:kv_token_usage_perc",
                "Fraction of usable KV pages held by active requests (excludes reclaimable entries), 0-1.",
                names,
            ),
            num_used_tokens: Metric::gauge(
                exporter,
                "tokenspeed:num_used_tokens",
                "KV tokens held by active requests (excludes reclaimable entries).",
                names,
            ),
            num_free_tokens: Metric::gauge(
                exporter,
                "tokenspeed:num_free_tokens",
                "KV tokens not held by active requests (empty plus evictable).",
                names,
            ),
            num_prefill_prealloc_queue_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_prefill_prealloc_queue_reqs",
                "Prefill requests waiting for their decode peer to connect.",
                names,
            ),
            num_prefill_inflight_queue_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_prefill_inflight_queue_reqs",
                "Prefill requests after their final forward result and before PD completion.",
                names,
            ),
            num_decode_prealloc_queue_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_decode_prealloc_queue_reqs",
                "Decode requests waiting for their prefill peer to connect.",
                names,
            ),
            num_decode_kv_wait_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_decode_kv_wait_reqs",
                "Decode requests waiting for the prefill peer's KV: admitted with destination pages held, with no schedulable work.",
                names,
            ),
            num_decode_transfer_queue_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_decode_transfer_queue_reqs",
                "Decode requests waiting for remote prefill KV (alias of KV wait).",
                names,
            ),
            num_retracted_queue_reqs: Metric::gauge(
                exporter,
                "tokenspeed:num_retracted_queue_reqs",
                "Requests suspended with a retraction image.",
                names,
            ),
            generation_tokens: Metric::counter(
                exporter,
                "tokenspeed:generation_tokens",
                "Generated tokens committed by decode forwards.",
                names,
            ),
            prompt_tokens: Metric::counter(
                exporter,
                "tokenspeed:prompt_tokens",
                "Prompt tokens of requests that ended, including aborted requests.",
                names,
            ),
            cache_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:cache_hit_tokens",
                "Prompt tokens of finished requests served from the prefix cache.",
                names,
            ),
            classified_request: [
                Metric::histogram(
                    exporter,
                    "tokenspeed:classified_ttft_seconds",
                    "Role-local TTFT by request media presence.",
                    &["model_name", "app_key", "dp_rank", "request_type"],
                    TTFT_BUCKETS,
                ),
                Metric::histogram(
                    exporter,
                    "tokenspeed:classified_tpot_seconds",
                    "Output chunk TPOT by request media presence.",
                    &["model_name", "app_key", "dp_rank", "request_type"],
                    TPOT_BUCKETS,
                ),
                Metric::histogram(
                    exporter,
                    "tokenspeed:classified_prompt_tokens",
                    "Prompt tokens per ended request by media presence, \
                     including aborted requests.",
                    &["model_name", "app_key", "dp_rank", "request_type"],
                    &[128.0, 1024.0, 8192.0, 65536.0],
                ),
            ],
            time_to_first_token: Metric::histogram(
                exporter,
                "tokenspeed:time_to_first_token_seconds",
                "Wall time from request creation to this role's first output token. On a \
                 decode role this is the first local decode output; a remote prefill's \
                 bootstrap token alone does not end it, except when that token ends the \
                 request, so the wait for a decode execution permit is included.",
                names,
                TTFT_BUCKETS,
            ),
            prefill_execution_time: Metric::histogram(
                exporter,
                "tokenspeed:prefill_execution_time_seconds",
                "First prefill forward dispatch to final prompt chunk commit, once per request.",
                names,
                TTFT_BUCKETS,
            ),
            prefill_execution_time_by_new_tokens: Metric::histogram(
                exporter,
                "tokenspeed:prefill_execution_time_by_new_tokens_seconds",
                "First prefill forward dispatch to final prompt chunk commit, bucketed by \
                 uncached prompt tokens (prompt_tokens - cached_tokens).",
                &["model_name", "app_key", "dp_rank", "new_tokens_bucket"],
                TTFT_BUCKETS,
            ),
            prefill_new_tokens_buckets: Vec::new(),
            request_time: Metric::histogram(
                exporter,
                "tokenspeed:request_time_seconds",
                "Wall time from request creation to its end on this role (prefill: KV \
                 transfer done; decode: generation done).",
                names,
                &[
                    0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
                ],
            ),
            decode_time: Metric::histogram(
                exporter,
                "tokenspeed:decode_time_seconds",
                "Wall time from this role's first output token to the request's end. On a \
                 decode role this starts at the first local decode output.",
                names,
                &[
                    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
                    30.0, 60.0,
                ],
            ),
            e2e_time_per_output_token: Metric::histogram(
                exporter,
                "tokenspeed:e2e_time_per_output_token_seconds",
                "Time from first emitted chunk to request end divided by tokens after the first chunk.",
                names,
                &[
                    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
                ],
            ),
            time_per_output_token: Metric::histogram(
                exporter,
                "tokenspeed:time_per_output_token_seconds",
                "Time between nonempty emitted chunks divided by tokens in the later chunk.",
                names,
                TPOT_BUCKETS,
            ),
            completion_tokens: Metric::counter(
                exporter,
                "tokenspeed:completion_tokens",
                "Output tokens of requests that ended, including a prefill role's \
                 bootstrap token.",
                names,
            ),
            grammar_queue: Metric::gauge(
                exporter,
                "tokenspeed:grammar_queue_reqs",
                "Admissions waiting for their grammar to compile.",
                names,
            ),
            prefix_prompt_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_prompt_tokens",
                "Prompt tokens of admitted requests.",
                names,
            ),
            prefix_device_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_device_hit_tokens",
                "Admitted prompt tokens served from the Device prefix cache (L1).",
                names,
            ),
            prefix_peer_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_peer_hit_tokens",
                "Additional Device peer tokens used at first prefill dispatch.",
                names,
            ),
            prefix_host_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_host_hit_tokens",
                "Admitted prompt tokens loaded from the Host cache (L2, including L3-supplied).",
                names,
            ),
            prefix_l3_hit_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_l3_hit_tokens",
                "Token spans of successful storage keys (L3), counted per cache group.",
                names,
            ),
            prefix_host_gain_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_host_gain_tokens",
                "Additional resumable tokens supplied by Host over the same probe's Device-only route.",
                names,
            ),
            prefix_unresumable_kv_tokens: Metric::counter(
                exporter,
                "tokenspeed:prefix_unresumable_kv_tokens",
                "Matched KV tokens beyond the usable recovery point; not historical missed tokens.",
                names,
            ),
            gds_outcomes: Metric::counter(
                exporter,
                "tokenspeed:gds_outcomes",
                "Committed GDS placement and retention outcomes by kind.",
                &["model_name", "app_key", "dp_rank", "outcome"],
            ),
            gds_watermark: Metric::gauge(
                exporter,
                "tokenspeed:gds_watermark",
                "Device GDS normal-eviction watermark.",
                names,
            ),
            gds_host_watermark: Metric::gauge(
                exporter,
                "tokenspeed:gds_host_watermark",
                "Host pressure logical GDS watermark.",
                names,
            ),
            exported_gds: GdsStats::default(),
            cache_releases: Metric::counter(
                exporter,
                "tokenspeed:cache_releases",
                "Actual physical pool releases, including request and transfer teardown.",
                &["model_name", "app_key", "dp_rank", "tier", "group", "unit"],
            ),
            exported_cache_releases: Vec::new(),
            checkpoint_events: Metric::counter(
                exporter,
                "tokenspeed:checkpoint_events",
                "In-forward checkpoint production lifecycle events, independent of eviction policy.",
                &["model_name", "app_key", "dp_rank", "event"],
            ),
            gds_recovery_units: Metric::gauge(
                exporter,
                "tokenspeed:gds_recovery_units",
                "Recovery availability; device_ready is a subset of ready.",
                &["model_name", "app_key", "dp_rank", "state"],
            ),
            gds_dependency_metadata: Metric::gauge(
                exporter,
                "tokenspeed:gds_dependency_metadata",
                "Resident recovery dependency metadata entries.",
                &["model_name", "app_key", "dp_rank", "kind"],
            ),
            gds_plan_seconds: Metric::counter(
                exporter,
                "tokenspeed:gds_plan_seconds",
                "CPU wall time spent selecting committed GDS plans; excludes failed attempts.",
                names,
            ),
            exported_compiles: 0,
            exported_compile_seconds: 0.0,
        }
    }

    /// Count a confirmed logical claim once, on the source DP leader.
    pub fn record_ready_claim(&self, executor: ClaimExecutor) {
        let [model, app, dp] = self.labels();
        let executor = match executor {
            ClaimExecutor::Local => "local",
            ClaimExecutor::Remote => "remote",
        };
        self.ready_claims.inc(&[model, app, dp, executor], 1.);
    }

    /// Export native populations only when at least one changes.
    pub fn record_ready_counts(&mut self, counts: ReadyCounts) {
        if self.last_ready == Some(counts) {
            return;
        }
        let [model, app, dp] = self.labels();
        for (state, count) in [
            ("unclaimed", counts.unclaimed),
            ("preparing", counts.preparing),
            ("accepted_waiting", counts.accepted_waiting),
            ("imports", counts.imports),
            ("pending_admission", counts.pending_admission),
            ("awaiting_retirement", counts.awaiting_retirement),
        ] {
            self.ready_population
                .set(&[model, app, dp, state], count as f64);
        }
        self.last_ready = Some(counts);
    }

    fn labels(&self) -> [&str; 3] {
        [&self.labels[0], &self.labels[1], &self.labels[2]]
    }

    /// One planning round's snapshot (`record_scheduler_iteration`):
    /// requests running and held, waiting, the KV pages in use, and the
    /// tokens the round forwards.
    pub fn record_scheduler_iteration(
        &self,
        running: i64,
        inflight: i64,
        waiting: i64,
        active_pages: i64,
        total_pages: i64,
        iteration_tokens: i64,
    ) {
        let labels = self.labels();
        let ratio = if total_pages > 0 {
            active_pages as f64 / total_pages as f64
        } else {
            0.0
        };
        self.num_requests_running.set(&labels, running as f64);
        self.num_requests_inflight.set(&labels, inflight as f64);
        self.num_requests_waiting.set(&labels, waiting as f64);
        self.kv_cache_usage.set(&labels, ratio);
        if iteration_tokens > 0 {
            self.iteration_tokens
                .observe(&labels, iteration_tokens as f64);
        }
    }

    /// One target-model dispatch, including an idle collective participant.
    pub fn record_target_forward_dispatch(&self) {
        self.target_forward_dispatches.inc(&self.labels(), 1.0);
    }

    /// Completed target-model work, after the data plane's completion fence.
    /// A mixed batch contributes once to each phase it actually contains.
    pub fn record_forward_completed(
        &self,
        prefill_requests: usize,
        decode_requests: usize,
        prefill_tokens: i64,
    ) {
        let labels = self.labels();
        for (phase, requests) in [("prefill", prefill_requests), ("decode", decode_requests)] {
            if requests > 0 {
                let phase_labels = [labels[0], labels[1], labels[2], phase];
                self.completed_forward_batches.inc(&phase_labels, 1.0);
                self.completed_forward_requests
                    .inc(&phase_labels, requests as f64);
            }
        }
        if prefill_tokens > 0 {
            self.computed_prefill_tokens
                .inc(&labels, prefill_tokens as f64);
        }
    }

    /// Request-slot occupancy, separate from the frontend's load counters.
    pub fn record_decode_slot_usage(&self, resident: i64, active_decode: i64, ready_waiting: i64) {
        let labels = self.labels();
        self.num_requests_resident.set(&labels, resident as f64);
        self.num_active_decode_slots
            .set(&labels, active_decode as f64);
        self.num_decode_ready_waiting_reqs
            .set(&labels, ready_waiting as f64);
    }

    /// A verify step's speculation counts over its decode slots.
    pub fn record_spec_decode_step(
        &self,
        num_decode_slots: i64,
        accepted_draft_tokens: i64,
        draft_width: i64,
    ) {
        if num_decode_slots <= 0 {
            return;
        }
        let labels = self.labels();
        self.spec_decode_num_drafts
            .inc(&labels, num_decode_slots as f64);
        self.spec_decode_num_draft_tokens
            .inc(&labels, (num_decode_slots * draft_width) as f64);
        self.spec_decode_num_accepted_tokens
            .inc(&labels, accepted_draft_tokens.max(0) as f64);
        let total = accepted_draft_tokens.max(0) as f64 + num_decode_slots as f64;
        self.spec_decode_accept_length.observe_weighted(
            &labels,
            total / num_decode_slots as f64,
            total,
            num_decode_slots,
        );
    }

    /// The data plane's serving-time compilation totals; exports what they
    /// gained since the last call.
    pub fn record_jit_compiles(&mut self, serving_compiles: u64, serving_seconds: f64) {
        if serving_compiles <= self.exported_compiles {
            return;
        }
        let labels = self.labels();
        self.jit_serving_compiles
            .inc(&labels, (serving_compiles - self.exported_compiles) as f64);
        self.jit_serving_compile_seconds.inc(
            &labels,
            (serving_seconds - self.exported_compile_seconds).max(0.0),
        );
        self.exported_compiles = serving_compiles;
        self.exported_compile_seconds = serving_seconds;
    }

    /// A request the NaN guard terminated.
    pub fn record_nan_abort(&self) {
        self.num_nan_aborted_requests.inc(&self.labels(), 1.0);
    }

    /// A request the scheduler aborted for capacity.
    pub fn record_capacity_abort(&self) {
        self.num_capacity_aborted_requests.inc(&self.labels(), 1.0);
    }

    /// A round's retraction victims.
    pub fn record_preemptions(&self, count: i64) {
        if count > 0 {
            self.num_preemptions.inc(&self.labels(), count as f64);
        }
    }

    /// A request's wait from submission to its first forward.
    pub fn observe_request_queue_time(&self, seconds: f64) {
        self.request_queue_time.observe(&self.labels(), seconds);
    }

    /// The decode role's KV-ready wait before its first decode dispatch.
    pub fn observe_decode_ready_wait(&self, seconds: f64) {
        self.decode_ready_wait.observe(&self.labels(), seconds);
    }

    /// A completed PD phase's duration in seconds, once per request and phase.
    pub fn observe_pd_phase(&self, phase: PdPhase, seconds: f64) {
        self.pd_phases[phase as usize].observe(&self.labels(), seconds);
    }

    /// Active and resident KV occupancy. `used_pages` counts active and reclaimable
    /// prefix-cache pages; `active_pages` only what running requests hold.
    pub fn record_cache_occupancy(
        &self,
        used_pages: i64,
        active_pages: i64,
        total_pages: i64,
        token_capacity: i64,
    ) {
        if total_pages <= 0 || token_capacity < 0 {
            return;
        }
        let labels = self.labels();
        let used = used_pages.clamp(0, total_pages);
        let active = active_pages.clamp(0, total_pages);
        self.kv_token_usage
            .set(&labels, active as f64 / total_pages as f64);
        self.kv_cache_resident_usage_perc
            .set(&labels, used as f64 / total_pages as f64);
        let tokens = |pages: i64| {
            (i128::from(pages) * i128::from(token_capacity) / i128::from(total_pages)) as f64
        };
        self.num_used_tokens.set(&labels, tokens(active));
        self.num_resident_kv_tokens.set(&labels, tokens(used));
        self.num_free_tokens
            .set(&labels, token_capacity as f64 - tokens(active));
    }

    /// Report physical Host parent capacity separately from per-group cache entries.
    /// Partially occupied parents count as occupied; entries may outnumber parents.
    pub fn record_host_cache_blocks(&self, total: i32, free: i32, cached: i32, pinned: i32) {
        let labels = self.labels();
        for (state, count) in [("total", total), ("free", free)] {
            self.host_cache_blocks
                .set(&[labels[0], labels[1], labels[2], state], f64::from(count));
        }
        for (state, count) in [("cached", cached), ("pinned", pinned)] {
            self.host_cache_entries
                .set(&[labels[0], labels[1], labels[2], state], f64::from(count));
        }
    }

    /// The prefill role's PD queues: waiting for a decode peer, transfer in
    /// flight, and suspended requests.
    pub fn record_prefill_queues(&self, prealloc: i64, inflight: i64, retracted: i64) {
        let labels = self.labels();
        self.num_prefill_prealloc_queue_reqs
            .set(&labels, prealloc.max(0) as f64);
        self.num_prefill_inflight_queue_reqs
            .set(&labels, inflight.max(0) as f64);
        self.num_retracted_queue_reqs
            .set(&labels, retracted.max(0) as f64);
    }

    /// The decode role's PD queues: waiting for a prefill peer to connect,
    /// waiting for its KV (also exposed as transfer queue), and suspended requests.
    pub fn record_decode_queues(&self, prealloc: i64, kv_wait: i64, transfer: i64, retracted: i64) {
        let labels = self.labels();
        self.num_decode_prealloc_queue_reqs
            .set(&labels, prealloc.max(0) as f64);
        self.num_decode_kv_wait_reqs
            .set(&labels, kv_wait.max(0) as f64);
        self.num_decode_transfer_queue_reqs
            .set(&labels, transfer.max(0) as f64);
        self.num_retracted_queue_reqs
            .set(&labels, retracted.max(0) as f64);
    }

    /// Decode tokens a round committed.
    pub fn record_generation_tokens(&self, count: u64) {
        if count > 0 {
            self.generation_tokens.inc(&self.labels(), count as f64);
        }
    }

    /// Prompt and prefix-cache tokens of requests that ended, including aborted requests.
    pub fn record_request_tokens(&self, prompt_tokens: u64, cache_hit_tokens: u64) {
        let labels = self.labels();
        if prompt_tokens > 0 {
            self.prompt_tokens.inc(&labels, prompt_tokens as f64);
        }
        if cache_hit_tokens > 0 {
            self.cache_hit_tokens.inc(&labels, cache_hit_tokens as f64);
        }
    }

    /// Observe one request sample with a bounded media-type label.
    pub fn observe_classified_request(
        &self,
        kind: RequestMetricKind,
        value: f64,
        media: RequestMedia,
    ) {
        if value.is_finite() && value >= 0.0 {
            let labels = [
                &self.labels[0][..],
                &self.labels[1][..],
                &self.labels[2][..],
                media.label(),
            ];
            self.classified_request[match kind {
                RequestMetricKind::Ttft => 0,
                RequestMetricKind::Tpot => 1,
                RequestMetricKind::PromptTokens => 2,
            }]
            .observe(&labels, value);
        }
    }

    /// Configure positive `new_tokens` upper bounds (`<= bound`, plus `> max`)
    /// for `tokenspeed:prefill_execution_time_by_new_tokens_seconds`.
    pub fn with_prefill_execution_time_new_tokens_buckets(mut self, mut buckets: Vec<u64>) -> Self {
        assert!(
            buckets.iter().all(|&bound| bound > 0),
            "prefill execution time new_tokens bucket bounds must be positive"
        );
        buckets.sort_unstable();
        buckets.dedup();
        self.prefill_new_tokens_buckets = buckets;
        self
    }

    /// One request's time to its first token on this role.
    pub fn observe_time_to_first_token(&self, seconds: f64) {
        if seconds >= 0.0 && seconds.is_finite() {
            self.time_to_first_token.observe(&self.labels(), seconds);
        }
    }

    /// One request's pure prefill execution time (first dispatch to final
    /// prompt chunk commit), plus its configured `new_tokens` bucket when set.
    pub fn observe_prefill_execution_time(&self, seconds: f64, new_tokens: u64) {
        if !seconds.is_finite() || seconds < 0.0 {
            return;
        }
        self.prefill_execution_time.observe(&self.labels(), seconds);
        if let Some(&max_bound) = self.prefill_new_tokens_buckets.last() {
            let bucket = match self
                .prefill_new_tokens_buckets
                .iter()
                .find(|&&bound| new_tokens <= bound)
            {
                Some(&bound) => format!("le_{bound}"),
                None => format!("gt_{max_bound}"),
            };
            let labels = [
                &self.labels[0][..],
                &self.labels[1][..],
                &self.labels[2][..],
                &bucket,
            ];
            self.prefill_execution_time_by_new_tokens
                .observe(&labels, seconds);
        }
    }

    /// One request's time to its role-specific end.
    pub fn observe_request_time(&self, seconds: f64) {
        if seconds >= 0.0 && seconds.is_finite() {
            self.request_time.observe(&self.labels(), seconds);
        }
    }

    /// One request's decode phase after its first token.
    pub fn observe_decode_time(&self, seconds: f64) {
        if seconds >= 0.0 && seconds.is_finite() {
            self.decode_time.observe(&self.labels(), seconds);
        }
    }

    /// One nonempty output chunk's interval per newly emitted token.
    pub fn observe_time_per_output_token(&self, seconds: f64) {
        if seconds >= 0.0 && seconds.is_finite() {
            self.time_per_output_token.observe(&self.labels(), seconds);
        }
    }

    /// One ended request's latency per token after its first emitted chunk.
    pub fn observe_e2e_time_per_output_token(&self, seconds: f64) {
        if seconds >= 0.0 && seconds.is_finite() {
            self.e2e_time_per_output_token
                .observe(&self.labels(), seconds);
        }
    }

    /// Output tokens of ended requests, including a prefill role's bootstrap
    /// token.
    pub fn record_completion_tokens(&self, count: u64) {
        if count > 0 {
            self.completion_tokens.inc(&self.labels(), count as f64);
        }
    }

    /// One ended request's output count, separate from the window token sum.
    pub fn observe_request_completion_tokens(&self, count: u64) {
        self.request_completion_tokens
            .observe(&self.labels(), count as f64);
    }

    /// One speculative request's mean output tokens per verify round, including bonus.
    pub fn observe_request_spec_decode_accept_length(&self, accept_length: f64) {
        self.request_spec_decode_accept_length
            .observe(&self.labels(), accept_length);
    }

    /// Local decode admission hits; never the remote prefill response's usage.
    pub fn record_decode_prefix_hits(&self, prompt: u64, hit: u64) {
        if prompt == 0 {
            return;
        }
        let labels = self.labels();
        self.decode_prefix_prompt_tokens.inc(&labels, prompt as f64);
        self.decode_prefix_hit_tokens.inc(&labels, hit as f64);
        self.decode_prefix_cache_hit_ratio.observe_weighted(
            &labels,
            hit as f64 / prompt as f64,
            hit as f64,
            prompt as i64,
        );
    }

    /// Admissions currently waiting for a grammar compile.
    pub fn record_grammar_queue(&self, waiting: i64) {
        self.grammar_queue
            .set(&self.labels(), waiting.max(0) as f64);
    }

    /// Publish cumulative totals once: repeated scrapes cannot count them again.
    pub fn record_gds_evictions(&mut self, stats: GdsStats) {
        let labels = self.labels();
        for (outcome, current, previous) in [
            (
                "evicted_units",
                stats.evicted_units,
                self.exported_gds.evicted_units,
            ),
            (
                "retention_rejections",
                stats.retention_rejections,
                self.exported_gds.retention_rejections,
            ),
            (
                "demoted_units",
                stats.demoted_units,
                self.exported_gds.demoted_units,
            ),
            (
                "mixed_tier_units",
                stats.mixed_tier_units,
                self.exported_gds.mixed_tier_units,
            ),
            (
                "orphan_blocks",
                stats.orphan_blocks,
                self.exported_gds.orphan_blocks,
            ),
            (
                "fallback_blocks",
                stats.fallback_blocks,
                self.exported_gds.fallback_blocks,
            ),
            (
                "fallback_units",
                stats.fallback_units,
                self.exported_gds.fallback_units,
            ),
            (
                "logical_evictions",
                stats.logical_evictions,
                self.exported_gds.logical_evictions,
            ),
            (
                "logical_rejections",
                stats.logical_rejections,
                self.exported_gds.logical_rejections,
            ),
            (
                "device_copies_released",
                stats.device_copies_released,
                self.exported_gds.device_copies_released,
            ),
            (
                "host_copies_reserved",
                stats.host_copies_reserved,
                self.exported_gds.host_copies_reserved,
            ),
            (
                "host_copy_rejections",
                stats.host_copy_rejections,
                self.exported_gds.host_copy_rejections,
            ),
            (
                "host_clean_copies_released",
                stats.host_clean_copies_released,
                self.exported_gds.host_clean_copies_released,
            ),
            (
                "disk_route_losses",
                stats.disk_route_losses,
                self.exported_gds.disk_route_losses,
            ),
        ] {
            let delta = current.saturating_sub(previous);
            if delta > 0 {
                self.gds_outcomes
                    .inc(&[labels[0], labels[1], labels[2], outcome], delta as f64);
            }
        }
        self.gds_watermark.set(&labels, stats.watermark);
        self.gds_host_watermark.set(&labels, stats.host_watermark);
        for (event, current, previous) in [
            (
                "planned",
                stats.checkpoint_planned,
                self.exported_gds.checkpoint_planned,
            ),
            (
                "allocated",
                stats.checkpoint_allocated,
                self.exported_gds.checkpoint_allocated,
            ),
            (
                "materialized",
                stats.checkpoint_materialized,
                self.exported_gds.checkpoint_materialized,
            ),
            (
                "published",
                stats.checkpoint_published,
                self.exported_gds.checkpoint_published,
            ),
            (
                "cancelled",
                stats.checkpoint_cancelled,
                self.exported_gds.checkpoint_cancelled,
            ),
            (
                "extra_blocks",
                stats.checkpoint_extra_blocks,
                self.exported_gds.checkpoint_extra_blocks,
            ),
            (
                "chunk_end_fallbacks",
                stats.checkpoint_chunk_end_fallbacks,
                self.exported_gds.checkpoint_chunk_end_fallbacks,
            ),
            (
                "fresh_rejected",
                stats.checkpoint_fresh_rejected,
                self.exported_gds.checkpoint_fresh_rejected,
            ),
            (
                "rejected_extra_blocks",
                stats.checkpoint_rejected_extra_blocks,
                self.exported_gds.checkpoint_rejected_extra_blocks,
            ),
            (
                "rejected_unmeasured",
                stats.checkpoint_rejected_unmeasured,
                self.exported_gds.checkpoint_rejected_unmeasured,
            ),
        ] {
            let delta = current.saturating_sub(previous);
            if delta > 0 {
                self.checkpoint_events
                    .inc(&[labels[0], labels[1], labels[2], event], delta as f64);
            }
        }
        for (state, count) in [
            ("ready", stats.ready_units),
            ("device_ready", stats.device_ready_units),
            ("pending", stats.pending_units),
            ("disk_recoverable", stats.disk_recoverable_units),
            ("broken", stats.broken_units),
        ] {
            self.gds_recovery_units
                .set(&[labels[0], labels[1], labels[2], state], count as f64);
        }
        for (kind, count) in [
            ("points", stats.dependency_points),
            ("ranges", stats.dependency_ranges),
            ("leaves", stats.dependency_leaves),
        ] {
            self.gds_dependency_metadata
                .set(&[labels[0], labels[1], labels[2], kind], count as f64);
        }
        let plans = stats
            .committed_plans
            .saturating_sub(self.exported_gds.committed_plans);
        if plans > 0 {
            self.gds_outcomes.inc(
                &[labels[0], labels[1], labels[2], "committed_plans"],
                plans as f64,
            );
            self.gds_plan_seconds.inc(
                &labels,
                stats
                    .planning_nanoseconds
                    .saturating_sub(self.exported_gds.planning_nanoseconds) as f64
                    / 1e9,
            );
        }
        self.exported_gds = stats;
    }

    /// Export physical release growth once, without confusing refs with slots.
    pub fn record_cache_releases(&mut self, stats: Vec<CacheReleaseStats>) {
        let labels = self.labels();
        for sample in &stats {
            let previous = self
                .exported_cache_releases
                .iter()
                .find(|old| old.group_id == sample.group_id && old.host == sample.host);
            let group = sample.group_id.to_string();
            let tier = if sample.host { "host" } else { "device" };
            for (unit, current, before) in [
                (
                    "child_slots",
                    sample.child_slots,
                    previous.map_or(0, |old| old.child_slots),
                ),
                (
                    "parents",
                    sample.parents,
                    previous.map_or(0, |old| old.parents),
                ),
            ] {
                let delta = current.saturating_sub(before);
                if delta > 0 {
                    self.cache_releases.inc(
                        &[labels[0], labels[1], labels[2], tier, &group, unit],
                        delta as f64,
                    );
                }
            }
        }
        self.exported_cache_releases = stats;
    }

    /// Dependency-aware recovery gains since the previous scheduler snapshot.
    pub fn record_prefix_recovery(&self, host_gain: u64, unresumable_kv: u64) {
        let labels = self.labels();
        if host_gain > 0 {
            self.prefix_host_gain_tokens.inc(&labels, host_gain as f64);
        }
        if unresumable_kv > 0 {
            self.prefix_unresumable_kv_tokens
                .inc(&labels, unresumable_kv as f64);
        }
    }

    /// Prefix-cache counters gained since the last report.
    pub fn record_prefix_hits(
        &self,
        prompt_tokens: u64,
        device_hit_tokens: u64,
        host_hit_tokens: u64,
        l3_hit_tokens: u64,
    ) {
        self.record_prefix_hits_with_peer(
            prompt_tokens,
            device_hit_tokens,
            host_hit_tokens,
            l3_hit_tokens,
            0,
        );
    }

    /// Report local tier hits and additional Device peer hits against the same prompt count.
    pub fn record_prefix_hits_with_peer(
        &self,
        prompt_tokens: u64,
        device_hit_tokens: u64,
        host_hit_tokens: u64,
        l3_hit_tokens: u64,
        peer_hit_tokens: u64,
    ) {
        let labels = self.labels();
        if peer_hit_tokens > 0 {
            self.prefix_peer_hit_tokens
                .inc(&labels, peer_hit_tokens as f64);
        }
        if prompt_tokens > 0 {
            self.prefix_prompt_tokens.inc(&labels, prompt_tokens as f64);
            // One weighted event keeps numerator and denominator atomic.
            for (metric, hit) in [
                (
                    &self.prefix_cache_hit_ratio,
                    device_hit_tokens + host_hit_tokens + peer_hit_tokens,
                ),
                (&self.prefix_device_hit_ratio, device_hit_tokens),
                (&self.prefix_host_hit_ratio, host_hit_tokens),
            ] {
                metric.observe_weighted(
                    &labels,
                    hit as f64 / prompt_tokens as f64,
                    hit as f64,
                    prompt_tokens as i64,
                );
            }
        }
        if device_hit_tokens > 0 {
            self.prefix_device_hit_tokens
                .inc(&labels, device_hit_tokens as f64);
        }
        if host_hit_tokens > 0 {
            self.prefix_host_hit_tokens
                .inc(&labels, host_hit_tokens as f64);
        }
        if l3_hit_tokens > 0 {
            self.prefix_l3_hit_tokens.inc(&labels, l3_hit_tokens as f64);
        }
    }
}

/// PD transfer metrics (`KVTransferMetrics`), on every rank of a
/// disaggregated engine.
#[derive(Debug)]
pub struct KvTransferMetrics {
    ready_writes: Metric,
    ready_write_bytes: Metric,
    ready_quarantined_bytes: Metric,
    ready_write_seconds: Metric,
    labels: [String; 2],
    latency: Metric,
    handoffs: Metric,
    prefill_handoff: Metric,
    decode_wait: Metric,
    size_bytes: Metric,
    request_size_bytes: Metric,
    timeouts: Metric,
    failures: Metric,
    retirement_errors: Metric,
    decode_kv_timeout_releases: Metric,
}

impl KvTransferMetrics {
    /// The metrics for `model_name` / `app_key`, exported through `exporter`.
    pub fn new(exporter: &Arc<Exporter>, model_name: &str, app_key: &str) -> Self {
        let names = ["model_name", "app_key"];
        let handoff_duration = |name, help| {
            Metric::histogram(
                exporter,
                name,
                help,
                &names,
                &[
                    0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0,
                ],
            )
        };
        Self {
            ready_writes: Metric::counter(
                exporter,
                "tokenspeed:decode_ready_shard_writes",
                "Submitted D-to-D native write jobs observed by the source, per TP shard.",
                &["model_name", "app_key", "outcome"],
            ),
            ready_write_bytes: Metric::counter(
                exporter,
                "tokenspeed:decode_ready_written_bytes",
                "KV payload bytes of successful D-to-D writes summed over source shards.",
                &names,
            ),
            ready_quarantined_bytes: Metric::counter(
                exporter,
                "tokenspeed:decode_ready_quarantined_bytes",
                "Source shard bytes quarantined after a write job lacked retirement evidence.",
                &names,
            ),
            ready_write_seconds: Metric::histogram(
                exporter,
                "tokenspeed:decode_ready_shard_write_seconds",
                "Seconds from shard write submission to terminal observation, including nonce check and polling.",
                &["model_name", "app_key", "outcome"],
                &[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 60.0],
            ),
            labels: [model_name.to_owned(), app_key.to_owned()],
            handoffs: Metric::counter(
                exporter,
                "tokenspeed:kv_handoffs",
                "Registered prefill rooms reaching a replica-agreed terminal state, once per request.",
                &["model_name", "app_key", "outcome"],
            ),
            prefill_handoff: handoff_duration(
                "tokenspeed:prefill_kv_handoff_seconds",
                "Final prompt handoff on prefill to replica-agreed successful transfer retirement.",
            ),
            decode_wait: handoff_duration(
                "tokenspeed:decode_kv_wait_seconds",
                "Decode landing manifest submission to replica-agreed complete KV arrival.",
            ),
            latency: Metric::histogram(
                exporter,
                "tokenspeed:kv_transfer_latency_seconds",
                "Wall time of one KV cache transfer send to a peer.",
                &names,
                &[
                    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
                    30.0, 60.0,
                ],
            ),
            request_size_bytes: Metric::histogram(
                exporter,
                "tokenspeed:kv_transfer_request_size_bytes",
                "Bytes moved by one KV transfer send.",
                &names,
                &[0.0, 1024.0, 1048576.0, 1073741824.0],
            ),
            size_bytes: Metric::counter(
                exporter,
                "tokenspeed:kv_transfer_size_bytes",
                "Bytes one KV cache transfer send moved to a peer.",
                &names,
            ),
            timeouts: Metric::counter(
                exporter,
                "tokenspeed:kv_transfer_timeouts",
                "KV transfers that timed out, by transfer stage.",
                &["model_name", "app_key", "stage"],
            ),
            retirement_errors: Metric::counter(
                exporter,
                "tokenspeed:transfer_retirement_errors",
                "Failed deregistration attempts or periodic stalled-retirement reports, per rank.",
                &["model_name", "app_key", "protocol", "stage", "rank"],
            ),
            decode_kv_timeout_releases: Metric::counter(
                exporter,
                "tokenspeed:decode_kv_timeout_releases",
                "Decode rooms released on timeout without a confirmed remote-write fence.",
                &["model_name", "app_key", "protocol"],
            ),
            failures: Metric::counter(
                exporter,
                "tokenspeed:kv_transfer_failures",
                "KV transfers aborted on failure: send failures on the prefill node, and rooms \
                 failed on prefill-node loss on the decode node. Timeouts are counted separately.",
                &names,
            ),
        }
    }

    /// One physical job, including a failed nonce check. Control retries
    /// that replay its receipt must not count it twice.
    pub fn record_ready_write(&self, outcome: WriteOutcome, planned_bytes: u64, seconds: f64) {
        let base = [self.labels[0].as_str(), self.labels[1].as_str()];
        let label = match outcome {
            WriteOutcome::Success => {
                self.ready_write_bytes.inc(&base, planned_bytes as f64);
                "success"
            }
            WriteOutcome::Failed => "failed",
            WriteOutcome::Quarantined => {
                self.ready_quarantined_bytes
                    .inc(&base, planned_bytes as f64);
                "quarantined"
            }
        };
        let labels = [base[0], base[1], label];
        self.ready_writes.inc(&labels, 1.);
        self.ready_write_seconds.observe(&labels, seconds);
    }

    /// One failed cleanup attempt or one throttled stall report, not a request count.
    pub fn record_retirement_error(&self, protocol: &str, stage: &str, rank: i64) {
        self.retirement_errors.inc(
            &[
                &self.labels[0],
                &self.labels[1],
                protocol,
                stage,
                &rank.to_string(),
            ],
            1.0,
        );
    }

    /// One timeout release decision, emitted by the decode replica's first member.
    pub fn record_decode_kv_timeout_release(&self, protocol: &str) {
        self.decode_kv_timeout_releases
            .inc(&[&self.labels[0], &self.labels[1], protocol], 1.0);
    }

    /// One terminal handoff, emitted by the prefill replica's first member.
    pub fn record_handoff(&self, outcome: &'static str) {
        self.handoffs
            .inc(&[&self.labels[0], &self.labels[1], outcome], 1.0);
    }

    /// Successful handoff duration, excluding compute before the final chunk.
    pub fn observe_prefill_handoff(&self, seconds: f64) {
        self.prefill_handoff
            .observe(&[&self.labels[0], &self.labels[1]], seconds);
    }

    /// Wait for a request's complete KV after decode issued its manifest.
    pub fn observe_decode_kv_wait(&self, seconds: f64) {
        self.decode_wait
            .observe(&[&self.labels[0], &self.labels[1]], seconds);
    }

    /// One send's wall time.
    pub fn observe_latency(&self, seconds: f64) {
        self.latency
            .observe(&[&self.labels[0], &self.labels[1]], seconds);
    }

    /// A transfer that timed out in `stage`: on the prefill node
    /// `bootstrapping` while waiting for destination allocation; on the
    /// decode node `waiting_for_admission` before its manifest went out, then
    /// `waiting_for_input`.
    pub fn record_timeout(&self, stage: &str) {
        self.timeouts
            .inc(&[&self.labels[0], &self.labels[1], stage], 1.0);
    }

    /// A transfer aborted on failure.
    pub fn record_failure(&self) {
        self.failures.inc(&[&self.labels[0], &self.labels[1]], 1.0);
    }

    /// Bytes one send moved.
    pub fn record_size(&self, bytes: u64) {
        self.request_size_bytes
            .observe(&[&self.labels[0], &self.labels[1]], bytes as f64);
        if bytes > 0 {
            self.size_bytes
                .inc(&[&self.labels[0], &self.labels[1]], bytes as f64);
        }
    }
}

/// A cumulative total's growth since `exported` last saw it, recording it; a
/// total that went backwards restarted, and counts in full.
fn counter_growth(
    exported: &mut HashMap<(&'static str, Vec<String>), f64>,
    counter: &'static str,
    value: f64,
    extra: &[&str],
) -> f64 {
    let key = (
        counter,
        extra.iter().map(|&label| label.to_owned()).collect(),
    );
    let previous = exported.insert(key, value).unwrap_or(0.0);
    if value >= previous {
        value - previous
    } else {
        value
    }
}

/// The L3 metrics' labels: the engine's, plus the attention-TP rank and the
/// engine's role (`--disaggregation-mode`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L3Labels {
    /// `--served-model-name`.
    pub model_name: String,
    /// `--app-key`, empty when unset.
    pub app_key: String,
    /// The attention-DP rank.
    pub dp_rank: i64,
    /// The attention-TP rank.
    pub tp_rank: i64,
    /// `null`, `prefill` or `decode`.
    pub engine_role: String,
}

const L3_LABELS: [&str; 5] = ["model_name", "app_key", "dp_rank", "tp_rank", "engine_role"];

/// One operation kind's counters in an L3 executor snapshot
/// (`OperationSnapshot`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct L3OperationSnapshot {
    /// `query`, `get`, `put` or `cancel`.
    pub kind: String,
    /// Cumulative event counts, by event.
    pub events: Vec<(String, f64)>,
    /// Keys reported successful, cumulative.
    pub success_keys: f64,
    /// Keys reported failed, cumulative.
    pub failed_keys: f64,
    /// Successful adapter bytes, cumulative.
    pub success_bytes: f64,
    /// Queue time, cumulative seconds.
    pub queue_seconds: f64,
    /// Adapter call time, cumulative seconds.
    pub backend_seconds: f64,
    /// Jobs now, by state.
    pub operations: Vec<(String, f64)>,
    /// Job bytes now, by state.
    pub bytes: Vec<(String, f64)>,
}

/// An L3 executor snapshot (`ExecutorSnapshot`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct L3ExecutorSnapshot {
    /// Per operation kind.
    pub operations: Vec<L3OperationSnapshot>,
    /// Backend health: `healthy`, `open` or `half_open`.
    pub health_state: String,
    /// The backend health epoch.
    pub health_epoch: f64,
    /// Historical native retirement is unproven; shutdown must retain registration.
    pub unsafe_io: bool,
    /// The active namespace needs isolation from unsafe I/O before new native work.
    /// Backend cooldown and operation/Host credit pressure are separate states.
    pub io_blocked: bool,
}

/// The scheduler's storage observations (`StorageStats`), mirrored on every
/// rank of a replica.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct L3SchedulerStats {
    /// Storage operations the scheduler has in flight.
    pub operations: f64,
    /// Host blocks storage operations hold.
    pub held_blocks: f64,
    /// Old-generation tickets still charged to the global operation limit.
    pub retained_operations: f64,
    /// Host references retained by old-generation tickets.
    pub retained_host_blocks: f64,
    /// A global operation or Host-reference limit is full with retained work.
    pub retained_capacity_exhausted: bool,
    /// Warnings on transitions into retained capacity exhaustion, cumulative.
    pub retained_capacity_warnings: f64,
    /// Host blocks quarantined after unproven retirement.
    pub quarantined: f64,
    /// Keys known to be absent from the store.
    pub negative_keys: f64,
    /// Published blocks waiting to be backed up.
    pub backup_candidates: f64,
    /// Requests waiting on their storage preparation.
    pub waiting_requests: f64,
    /// Requests whose preparation is ready.
    pub ready_requests: f64,
    /// Preparations that timed out waiting, cumulative.
    pub wait_timeouts: f64,
    /// Ready preparations that expired, cumulative.
    pub ready_expirations: f64,
    /// The pressure gate is closed.
    pub pressure_gate_closed: bool,
    /// Preparations bypassed by pressure, cumulative.
    pub pressure_bypasses: f64,
    /// Backup candidates dropped by pressure, cumulative.
    pub pressure_dropped_backup_keys: f64,
    /// Backup candidates dropped on overflow, cumulative.
    pub overflow_dropped_backup_keys: f64,
    /// Backup candidates dropped with Host memory unavailable, cumulative.
    pub unavailable_dropped_backup_keys: f64,
    /// Backup candidates dropped with writes disabled, cumulative.
    pub disabled_dropped_backup_keys: f64,
    /// Backup candidates dropped on cleanup, cumulative.
    pub cleanup_dropped_backup_keys: f64,
}

/// The L3 storage tier's metrics (`L3Metrics`), on every rank with L3 and
/// `--enable-metrics`. Snapshots carry cumulative counters; each export adds
/// only what grew since the last one.
#[derive(Debug)]
pub struct L3Metrics {
    labels: [String; 5],
    events: Metric,
    keys: Metric,
    bytes: Metric,
    seconds: Metric,
    operations: Metric,
    held_bytes: Metric,
    health: Metric,
    epoch: Metric,
    unsafe_io: Metric,
    io_blocked: Metric,
    resources: Metric,
    retained_capacity_warnings: Metric,
    expirations: Metric,
    pressure_bypasses: Metric,
    pressure_drops: Metric,
    backup_drops: Metric,
    /// Counter totals already exported, by counter and extra labels.
    exported: HashMap<(&'static str, Vec<String>), f64>,
}

impl L3Metrics {
    /// The metrics, exported through `exporter`.
    pub fn new(exporter: &Arc<Exporter>, labels: &L3Labels) -> Self {
        let with = |extra: &[&'static str]| -> Vec<&'static str> {
            L3_LABELS.iter().chain(extra).copied().collect()
        };
        Self {
            labels: [
                labels.model_name.clone(),
                labels.app_key.clone(),
                labels.dp_rank.to_string(),
                labels.tp_rank.to_string(),
                labels.engine_role.clone(),
            ],
            events: Metric::counter(
                exporter,
                "tokenspeed:l3_io_events",
                "Local executor events; backend_calls counts adapter invocations, not native \
                 transfers.",
                &with(&["kind", "event"]),
            ),
            keys: Metric::counter(
                exporter,
                "tokenspeed:l3_io_keys",
                "Reported per-key outcomes, including query misses and rejected/cancelled jobs.",
                &with(&["kind", "result"]),
            ),
            bytes: Metric::counter(
                exporter,
                "tokenspeed:l3_io_adapter_bytes",
                "Successful adapter bytes, including existing PUT objects; not network bytes.",
                &with(&["kind"]),
            ),
            seconds: Metric::counter(
                exporter,
                "tokenspeed:l3_io_seconds",
                "Cumulative local queue and adapter call durations.",
                &with(&["kind", "stage"]),
            ),
            operations: Metric::gauge(
                exporter,
                "tokenspeed:l3_io_operations",
                "Local jobs, including completed facts not yet polled.",
                &with(&["kind", "state"]),
            ),
            held_bytes: Metric::gauge(
                exporter,
                "tokenspeed:l3_io_buffer_bytes",
                "Job byte ranges; excludes C++ Ready and quarantined ownership after poll.",
                &with(&["kind", "state"]),
            ),
            health: Metric::gauge(
                exporter,
                "tokenspeed:l3_backend_state",
                "Backend health: healthy=0, open=1, half_open=2. Quarantine is separate.",
                &L3_LABELS,
            ),
            epoch: Metric::gauge(
                exporter,
                "tokenspeed:l3_backend_epoch",
                "Local backend health epoch.",
                &L3_LABELS,
            ),
            unsafe_io: Metric::gauge(
                exporter,
                "tokenspeed:l3_io_quarantined",
                "Historical local native retirement unproven; shutdown retains registration; new cache generations may run.",
                &L3_LABELS,
            ),
            io_blocked: Metric::gauge(
                exporter,
                "tokenspeed:l3_io_blocked",
                "Active namespace needs unsafe I/O isolation; excludes backend cooldown and capacity pressure.",
                &L3_LABELS,
            ),
            resources: Metric::gauge(
                exporter,
                "tokenspeed:l3_scheduler_resources",
                "Mirrored C++ resource counts; do not sum across TP ranks.",
                &with(&["resource"]),
            ),
            retained_capacity_warnings: Metric::counter(
                exporter,
                "tokenspeed:l3_retained_capacity_warnings",
                "Mirrored transitions into full storage capacity with retained I/O; do not sum TP ranks.",
                &L3_LABELS,
            ),
            expirations: Metric::counter(
                exporter,
                "tokenspeed:l3_preparation_expirations",
                "Mirrored scheduler deadline expirations; do not sum across TP ranks.",
                &with(&["phase"]),
            ),
            pressure_bypasses: Metric::counter(
                exporter,
                "tokenspeed:l3_pressure_bypasses",
                "Mirrored preparation attempts bypassed by pressure; do not sum TP ranks.",
                &L3_LABELS,
            ),
            pressure_drops: Metric::counter(
                exporter,
                "tokenspeed:l3_pressure_dropped_backup_keys",
                "Mirrored backup candidates dropped by pressure; do not sum TP ranks.",
                &L3_LABELS,
            ),
            backup_drops: Metric::counter(
                exporter,
                "tokenspeed:l3_dropped_backup_keys",
                "Mirrored backup candidates discarded by reason; do not sum TP ranks.",
                &with(&["reason"]),
            ),
            exported: HashMap::new(),
        }
    }

    fn label_values<'a>(&'a self, extra: &[&'a str]) -> Vec<&'a str> {
        self.labels
            .iter()
            .map(String::as_str)
            .chain(extra.iter().copied())
            .collect()
    }

    /// Export a cumulative counter's growth since its last export.
    fn increment(&mut self, counter: &'static str, value: f64, extra: &[&str]) {
        let delta = counter_growth(&mut self.exported, counter, value, extra);
        if delta > 0.0 {
            let metric = match counter {
                "events" => &self.events,
                "keys" => &self.keys,
                "bytes" => &self.bytes,
                "seconds" => &self.seconds,
                "expirations" => &self.expirations,
                "pressure_bypasses" => &self.pressure_bypasses,
                "pressure_drops" => &self.pressure_drops,
                "backup_drops" => &self.backup_drops,
                "retained_capacity_warnings" => &self.retained_capacity_warnings,
                _ => unreachable!("an L3 counter"),
            };
            metric.inc(&self.label_values(extra), delta);
        }
    }

    /// Export one snapshot and the scheduler's observations; no request or
    /// key identifier becomes a label.
    pub fn record(&mut self, io: &L3ExecutorSnapshot, scheduler: &L3SchedulerStats) {
        for row in &io.operations {
            let kind = row.kind.as_str();
            for (event, value) in &row.events {
                self.increment("events", *value, &[kind, event.as_str()]);
            }
            self.increment("keys", row.success_keys, &[kind, "success"]);
            self.increment("keys", row.failed_keys, &[kind, "failure"]);
            self.increment("bytes", row.success_bytes, &[kind]);
            self.increment("seconds", row.queue_seconds, &[kind, "queue"]);
            self.increment("seconds", row.backend_seconds, &[kind, "backend"]);
            for (state, value) in &row.operations {
                self.operations
                    .set(&self.label_values(&[kind, state.as_str()]), *value);
            }
            for (state, value) in &row.bytes {
                self.held_bytes
                    .set(&self.label_values(&[kind, state.as_str()]), *value);
            }
        }
        let health = match io.health_state.as_str() {
            "healthy" => 0.0,
            "open" => 1.0,
            _ => 2.0,
        };
        self.health.set(&self.label_values(&[]), health);
        self.epoch.set(&self.label_values(&[]), io.health_epoch);
        self.unsafe_io
            .set(&self.label_values(&[]), f64::from(u8::from(io.unsafe_io)));
        self.io_blocked
            .set(&self.label_values(&[]), f64::from(u8::from(io.io_blocked)));
        for (resource, value) in [
            ("operations", scheduler.operations),
            ("held_blocks", scheduler.held_blocks),
            ("retained_operations", scheduler.retained_operations),
            ("retained_host_blocks", scheduler.retained_host_blocks),
            (
                "retained_capacity_exhausted",
                f64::from(u8::from(scheduler.retained_capacity_exhausted)),
            ),
            ("quarantined", scheduler.quarantined),
            ("negative_keys", scheduler.negative_keys),
            ("backup_candidates", scheduler.backup_candidates),
            ("waiting_requests", scheduler.waiting_requests),
            ("ready_requests", scheduler.ready_requests),
            (
                "pressure_gate_closed",
                f64::from(u8::from(scheduler.pressure_gate_closed)),
            ),
        ] {
            self.resources.set(&self.label_values(&[resource]), value);
        }
        self.increment("expirations", scheduler.wait_timeouts, &["waiting"]);
        self.increment("expirations", scheduler.ready_expirations, &["ready"]);
        self.increment("pressure_bypasses", scheduler.pressure_bypasses, &[]);
        self.increment(
            "retained_capacity_warnings",
            scheduler.retained_capacity_warnings,
            &[],
        );
        self.increment(
            "pressure_drops",
            scheduler.pressure_dropped_backup_keys,
            &[],
        );
        for (reason, count) in [
            ("pressure", scheduler.pressure_dropped_backup_keys),
            ("overflow", scheduler.overflow_dropped_backup_keys),
            (
                "host_unavailable",
                scheduler.unavailable_dropped_backup_keys,
            ),
            ("write_disabled", scheduler.disabled_dropped_backup_keys),
            ("cleanup", scheduler.cleanup_dropped_backup_keys),
        ] {
            self.increment("backup_drops", count, &[reason]);
        }
    }
}

/// The Disk tier's scheduler observations (`DiskStats`), as gauges and
/// cumulative totals.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DiskSchedulerStats {
    /// Disk operations in flight or holding a request's Host blocks.
    pub operations: f64,
    /// Host blocks Disk operations hold.
    pub held_host_blocks: f64,
    /// Host entries waiting to be written to Disk.
    pub queued_cleanings: f64,
    /// Requests waiting for their Disk read.
    pub waiting_requests: f64,
    /// Requests holding a finished read for their admission.
    pub ready_requests: f64,
    /// Disk entries.
    pub disk_blocks: f64,
    /// Empty Disk parents.
    pub free_disk_parents: f64,
    /// Blocks written to Disk, cumulative.
    pub written_blocks: f64,
    /// Blocks read from Disk, cumulative.
    pub read_blocks: f64,
    /// Failed reads, cumulative.
    pub failed_reads: f64,
    /// Failed writes, cumulative.
    pub failed_writes: f64,
    /// Host entries skipped instead of written, cumulative.
    pub dropped_cleanings: f64,
    /// Reads that timed out waiting, cumulative.
    pub wait_timeouts: f64,
    /// Finished reads their requests did not take in time, cumulative.
    pub ready_expirations: f64,
}

/// This rank's Disk executor (`ts-disk`): its queues and cumulative totals.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DiskExecutorStats {
    /// Read bytes waiting to be issued.
    pub queued_read_bytes: f64,
    /// Write bytes waiting for the write budget or to be issued.
    pub queued_write_bytes: f64,
    /// Bytes the kernel has.
    pub inflight_bytes: f64,
    /// Bytes read, cumulative.
    pub read_bytes: f64,
    /// Bytes written, cumulative.
    pub write_bytes: f64,
    /// Jobs that failed, cumulative.
    pub failed_jobs: f64,
    /// Bytes copied through bounce buffers, cumulative.
    pub actual_bounce_io_bytes_total: f64,
}

/// Each Disk executor job's time on this rank, with the L3 metrics' labels.
/// The executor's threads observe it as each job reports.
pub struct DiskJobMetrics {
    labels: [String; 5],
    seconds: Metric,
}

impl DiskJobMetrics {
    /// One job of a Disk operation: its `direction` (`read` or `write`),
    /// whether it succeeded, how long it `queued` before its first request
    /// went to the kernel (None if none did) and its whole time.
    pub fn observe(
        &self,
        direction: &str,
        succeeded: bool,
        queued: Option<std::time::Duration>,
        elapsed: std::time::Duration,
    ) {
        let outcome = if succeeded { "success" } else { "failure" };
        let labels = |stage| -> Vec<&str> {
            self.labels
                .iter()
                .map(String::as_str)
                .chain([direction, stage, outcome])
                .collect()
        };
        if let Some(queued) = queued {
            self.seconds
                .observe(&labels("queued"), queued.as_secs_f64());
        }
        self.seconds
            .observe(&labels("total"), elapsed.as_secs_f64());
    }
}

/// The Disk tier's metrics (`docs/rfcs/0006-disk-tier.md`), with the L3
/// metrics' labels.
pub struct DiskMetrics {
    labels: [String; 5],
    jobs: Arc<DiskJobMetrics>,
    resources: Metric,
    blocks: Metric,
    expirations: Metric,
    io_bytes: Metric,
    queued_bytes: Metric,
    failed_jobs: Metric,
    bounce_bytes: Metric,
    /// Counter totals already exported, by counter and extra labels.
    exported: HashMap<(&'static str, Vec<String>), f64>,
}

impl DiskMetrics {
    /// The metrics, exported through `exporter`.
    pub fn new(exporter: &Arc<Exporter>, labels: &L3Labels) -> Self {
        let with = |extra: &[&'static str]| -> Vec<&'static str> {
            L3_LABELS.iter().chain(extra).copied().collect()
        };
        let label_values = [
            labels.model_name.clone(),
            labels.app_key.clone(),
            labels.dp_rank.to_string(),
            labels.tp_rank.to_string(),
            labels.engine_role.clone(),
        ];
        Self {
            jobs: Arc::new(DiskJobMetrics {
                labels: label_values.clone(),
                seconds: Metric::histogram(
                    exporter,
                    "tokenspeed:disk_job_seconds",
                    "Time of this rank's Disk executor jobs, by direction: queued until the \
                     first request reached the kernel, and total until the job reported.",
                    &with(&["direction", "stage", "outcome"]),
                    &[
                        0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
                        1., 2.5, 5., 10.,
                    ],
                ),
            }),
            labels: label_values,
            resources: Metric::gauge(
                exporter,
                "tokenspeed:disk_scheduler_resources",
                "Mirrored Disk tier counts; do not sum across TP ranks.",
                &with(&["resource"]),
            ),
            blocks: Metric::counter(
                exporter,
                "tokenspeed:disk_blocks",
                "Mirrored blocks moved, failed or skipped, by direction and result; do not sum \
                 across TP ranks.",
                &with(&["direction", "result"]),
            ),
            expirations: Metric::counter(
                exporter,
                "tokenspeed:disk_read_expirations",
                "Mirrored read deadline expirations; do not sum across TP ranks.",
                &with(&["phase"]),
            ),
            io_bytes: Metric::counter(
                exporter,
                "tokenspeed:disk_io_bytes",
                "Bytes this rank's executor moved to and from its file.",
                &with(&["direction"]),
            ),
            queued_bytes: Metric::gauge(
                exporter,
                "tokenspeed:disk_io_queued_bytes",
                "Bytes this rank's executor has queued or in the kernel.",
                &with(&["state"]),
            ),
            failed_jobs: Metric::counter(
                exporter,
                "tokenspeed:disk_io_failed_jobs",
                "Executor jobs that failed on this rank.",
                &L3_LABELS,
            ),
            bounce_bytes: Metric::counter(
                exporter,
                "tokenspeed:disk_actual_bounce_io_bytes",
                "Bytes this rank copied between caller memory and bounce buffers.",
                &L3_LABELS,
            ),
            exported: HashMap::new(),
        }
    }

    fn label_values<'a>(&'a self, extra: &[&'a str]) -> Vec<&'a str> {
        self.labels
            .iter()
            .map(String::as_str)
            .chain(extra.iter().copied())
            .collect()
    }

    /// The job histogram, which the Disk tier's executor callbacks observe.
    pub fn jobs(&self) -> Arc<DiskJobMetrics> {
        Arc::clone(&self.jobs)
    }

    /// Export a cumulative counter's growth since its last export.
    fn increment(&mut self, counter: &'static str, value: f64, extra: &[&str]) {
        let first_export =
            counter == "bounce_bytes" && !self.exported.contains_key(&(counter, Vec::new()));
        let delta = counter_growth(&mut self.exported, counter, value, extra);
        if delta > 0.0 || first_export {
            let metric = match counter {
                "blocks" => &self.blocks,
                "expirations" => &self.expirations,
                "io_bytes" => &self.io_bytes,
                "failed_jobs" => &self.failed_jobs,
                "bounce_bytes" => &self.bounce_bytes,
                _ => unreachable!("a Disk counter"),
            };
            metric.inc(&self.label_values(extra), delta);
        }
    }

    /// Export the scheduler's observations and the executor's.
    pub fn record(&mut self, scheduler: &DiskSchedulerStats, io: &DiskExecutorStats) {
        for (resource, value) in [
            ("operations", scheduler.operations),
            ("held_host_blocks", scheduler.held_host_blocks),
            ("queued_cleanings", scheduler.queued_cleanings),
            ("waiting_requests", scheduler.waiting_requests),
            ("ready_requests", scheduler.ready_requests),
            ("disk_blocks", scheduler.disk_blocks),
            ("free_disk_parents", scheduler.free_disk_parents),
        ] {
            self.resources.set(&self.label_values(&[resource]), value);
        }
        for (direction, result, value) in [
            ("write", "success", scheduler.written_blocks),
            ("write", "failure", scheduler.failed_writes),
            ("write", "skipped", scheduler.dropped_cleanings),
            ("read", "success", scheduler.read_blocks),
            ("read", "failure", scheduler.failed_reads),
        ] {
            self.increment("blocks", value, &[direction, result]);
        }
        self.increment("expirations", scheduler.wait_timeouts, &["waiting"]);
        self.increment("expirations", scheduler.ready_expirations, &["ready"]);
        self.increment("io_bytes", io.read_bytes, &["read"]);
        self.increment("io_bytes", io.write_bytes, &["write"]);
        self.increment("failed_jobs", io.failed_jobs, &[]);
        self.increment("bounce_bytes", io.actual_bounce_io_bytes_total, &[]);
        for (state, value) in [
            ("queued_read", io.queued_read_bytes),
            ("queued_write", io.queued_write_bytes),
            ("inflight", io.inflight_bytes),
        ] {
            self.queued_bytes.set(&self.label_values(&[state]), value);
        }
    }
}
