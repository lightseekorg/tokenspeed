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

//! Encode-only EPD observations, exported through the engine's standard outputs.
use crate::{EngineLabels, Exporter, Metric};
use std::sync::Arc;
const ENCODE_LABELS: [&str; 3] = ["model_name", "app_key", "dp_rank"];
const TRANSFER_LABELS: [&str; 3] = ["model_name", "app_key", "tp_rank"];
const SECONDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0,
];
const COUNTS: &[f64] = &[
    1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0,
];

/// Logical encode-loop observations owned by the first attention-TP rank.
#[derive(Debug)]
pub struct EncoderMetrics {
    labels: [String; 3],
    arrivals: Metric,
    invalid: Metric,
    overloaded: Metric,
    pending_items: Metric,
    pending_bytes: Metric,
    duplicates: Metric,
    encoded: Metric,
    failed: Metric,
    queue: Metric,
    running: Metric,
    sending: Metric,
    oldest: Metric,
    queue_time: Metric,
    execution_time: Metric,
    request_time: Metric,
    batch_tokens: Metric,
    batch_items: Metric,
    images: Metric,
    cache_lookups: Metric,
    cache_hits: Metric,
    l2_hits: Metric,
    l3_hits: Metric,
    l3_fallbacks: Metric,
    l3_lookup_time: Metric,
}
impl EncoderMetrics {
    /// Create logical encode metrics using the standard engine labels.
    pub fn new(exporter: &Arc<Exporter>, labels: &EngineLabels) -> Self {
        let values = [
            labels.model_name.clone(),
            labels.app_key.clone(),
            labels.dp_rank.to_string(),
        ];
        let counter = |name, help| Metric::counter(exporter, name, help, &ENCODE_LABELS);
        let gauge = |name, help| Metric::gauge(exporter, name, help, &ENCODE_LABELS);
        let histogram =
            |name, help, buckets| Metric::histogram(exporter, name, help, &ENCODE_LABELS, buckets);
        Self {
            labels: values,
            arrivals: counter(
                "tokenspeed:encoder_requests",
                "Encode wire requests received by TP0.",
            ),
            invalid: counter(
                "tokenspeed:encoder_invalid_requests",
                "Malformed or invalid encode requests.",
            ),
            overloaded: counter(
                "tokenspeed:encoder_overloaded_requests",
                "Encode requests refused by the pending input budget.",
            ),
            pending_items: gauge(
                "tokenspeed:encoder_pending_items",
                "Media items still charged to the encoder input budget.",
            ),
            pending_bytes: gauge(
                "tokenspeed:encoder_pending_bytes",
                "Input bytes held on the first encoder TP rank.",
            ),
            duplicates: counter(
                "tokenspeed:encoder_duplicate_requests",
                "Encode requests whose room is already owned.",
            ),
            encoded: counter(
                "tokenspeed:encoder_encoded_requests",
                "Items whose embeddings reached their send slots.",
            ),
            failed: counter(
                "tokenspeed:encoder_failed_requests",
                "Items that failed vision encoding or ring-slot copy.",
            ),
            queue: gauge(
                "tokenspeed:encoder_queue_length",
                "Items waiting for a send slot or encoder batch.",
            ),
            running: gauge(
                "tokenspeed:encoder_running_requests",
                "Items submitted to the data plane and not copy-complete.",
            ),
            sending: gauge(
                "tokenspeed:encoder_sending_requests",
                "Items handed to the sender and retaining a ring slot.",
            ),
            oldest: gauge(
                "tokenspeed:encoder_queue_oldest_seconds",
                "Age of the oldest item in either FIFO queue.",
            ),
            queue_time: histogram(
                "tokenspeed:encoder_queue_time_seconds",
                "Time waiting in the encoder queues before batch submission.",
                SECONDS,
            ),
            execution_time: histogram(
                "tokenspeed:encoder_execution_time_seconds",
                "Data-plane submission through observed device-copy completion.",
                SECONDS,
            ),
            request_time: histogram(
                "tokenspeed:encoder_request_time_seconds",
                "Request receipt through observed device-copy completion.",
                SECONDS,
            ),
            batch_tokens: histogram(
                "tokenspeed:encoder_batch_tokens",
                "Vision tokens in a dispatched batch.",
                COUNTS,
            ),
            batch_items: histogram(
                "tokenspeed:encoder_batch_items",
                "Items in a dispatched batch.",
                COUNTS,
            ),
            images: histogram(
                "tokenspeed:encoder_image_count",
                "Image items in one decoded encode request.",
                COUNTS,
            ),
            cache_lookups: counter(
                "tokenspeed:encoder_cache_lookups",
                "Whole-item embedding cache lookups.",
            ),
            l2_hits: counter(
                "tokenspeed:encoder_l2_hits",
                "Local hits requiring a Host copy on at least one encode rank.",
            ),
            l3_fallbacks: Metric::counter(
                exporter,
                "tokenspeed:encoder_l3_fallbacks",
                "Cacheable items dispatched to the tower after an L3 miss or bypass.",
                &["model_name", "app_key", "dp_rank", "reason"],
            ),
            l3_lookup_time: histogram(
                "tokenspeed:encoder_l3_lookup_seconds",
                "Time from starting a shared lookup to its first TP decision, before send-slot wait.",
                &[0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0],
            ),
            l3_hits: counter(
                "tokenspeed:encoder_l3_hits",
                "Items dispatched after every encode rank restored the embedding from L3.",
            ),
            cache_hits: counter(
                "tokenspeed:encoder_cache_hits",
                "Whole-item embedding cache hits.",
            ),
        }
    }
    fn labels(&self) -> [&str; 3] {
        [&self.labels[0], &self.labels[1], &self.labels[2]]
    }
    /// Record one encode wire call received by TP0.
    pub fn arrival(&self) {
        self.arrivals.inc(&self.labels(), 1.0);
    }
    /// Record one malformed or invalid encode call.
    pub fn invalid(&self) {
        self.invalid.inc(&self.labels(), 1.0);
    }
    /// Record an input refused by the encoder budget.
    pub fn overloaded(&self) {
        self.overloaded.inc(&self.labels(), 1.0);
    }

    /// Report inputs retained through data-plane completion.
    pub fn pending_inputs(&self, items: usize, bytes: u64) {
        self.pending_items.set(&self.labels(), items as f64);
        self.pending_bytes.set(&self.labels(), bytes as f64);
    }

    /// Record one duplicate room call, separately from item success or failure.
    pub fn duplicate(&self) {
        self.duplicates.inc(&self.labels(), 1.0);
    }
    /// Record one local dispatch that needs L2 on any rank.
    pub fn l2_hit(&self) {
        self.l2_hits.inc(&self.labels(), 1.0);
    }
    /// Record one logical lookup, including any wait for peer reads.
    pub fn l3_lookup(&self, seconds: f64) {
        self.l3_lookup_time.observe(&self.labels(), seconds);
    }
    /// Record the agreed reason a dispatched item fell back to the tower.
    pub fn l3_fallback(&self, reason: &'static str) {
        let [model, app, dp] = self.labels();
        self.l3_fallbacks.inc(&[model, app, dp, reason], 1.0);
    }
    /// Record a dispatch that used shared embedding storage.
    pub fn l3_hit(&self) {
        self.l3_hits.inc(&self.labels(), 1.0);
    }
    /// Record a whole-item embedding cache lookup and, when `hit` is true, a hit.
    pub fn cache_lookup(&self, hit: bool) {
        self.cache_lookups.inc(&self.labels(), 1.0);
        if hit {
            self.cache_hits.inc(&self.labels(), 1.0);
        }
    }
    /// Observe the image item count in a decoded encode request, after any packing.
    pub fn image_count(&self, count: usize) {
        self.images.observe(&self.labels(), count as f64);
    }
    /// Update queued, running, and sending item counts and the oldest queue age in seconds.
    pub fn snapshot(&self, queued: usize, running: usize, sending: usize, oldest: f64) {
        let labels = self.labels();
        self.queue.set(&labels, queued as f64);
        self.running.set(&labels, running as f64);
        self.sending.set(&labels, sending as f64);
        self.oldest.set(&labels, oldest);
    }
    /// Observe the time in seconds from item admission to data-plane submission.
    pub fn dispatched(&self, seconds: f64) {
        self.queue_time.observe(&self.labels(), seconds);
    }
    /// Observe dispatched item and visual token counts, clamping negative tokens to zero.
    pub fn batch(&self, items: usize, tokens: i64) {
        let labels = self.labels();
        self.batch_items.observe(&labels, items as f64);
        self.batch_tokens.observe(&labels, tokens.max(0) as f64);
    }
    /// Record an item outcome at encoding or device-copy completion.
    ///
    /// `execution` is seconds since submission and `total` is seconds since admission.
    /// `success` indicates copy completion; these durations exclude transfer to prefill.
    pub fn finished(&self, execution: f64, total: f64, success: bool) {
        let labels = self.labels();
        self.execution_time.observe(&labels, execution);
        self.request_time.observe(&labels, total);
        if success {
            self.encoded.inc(&labels, 1.0);
        } else {
            self.failed.inc(&labels, 1.0);
        }
    }
}

/// Physical embedding writes, owned separately by every encode TP rank.
#[derive(Debug)]
pub struct EncoderTransferMetrics {
    labels: [String; 3],
    completed: Metric,
    failures: Metric,
    timeouts: Metric,
    latency: Metric,
    bytes: Metric,
}
impl EncoderTransferMetrics {
    /// Create physical transfer metrics labeled by model, application, and TP rank.
    pub fn new(exporter: &Arc<Exporter>, model_name: &str, app_key: &str, tp_rank: usize) -> Self {
        let labels = [
            model_name.to_owned(),
            app_key.to_owned(),
            tp_rank.to_string(),
        ];
        let counter = |name, help| Metric::counter(exporter, name, help, &TRANSFER_LABELS);
        Self {
            labels,
            completed: counter(
                "tokenspeed:encoder_transfer_completed",
                "Embedding rooms written to their complete prefill fanout.",
            ),
            failures: counter(
                "tokenspeed:encoder_transfer_failures",
                "Rooms that failed at the physical transfer boundary.",
            ),
            timeouts: counter(
                "tokenspeed:encoder_transfer_timeouts",
                "Rooms that timed out waiting for the prefill fanout.",
            ),
            latency: Metric::histogram(
                exporter,
                "tokenspeed:encoder_transfer_seconds",
                "Successful physical room-write wall time.",
                &TRANSFER_LABELS,
                SECONDS,
            ),
            bytes: counter(
                "tokenspeed:encoder_transfer_size_bytes",
                "Successfully written embedding bytes including fanout.",
            ),
        }
    }
    fn labels(&self) -> [&str; 3] {
        [&self.labels[0], &self.labels[1], &self.labels[2]]
    }
    /// Record a room written to its complete prefill fanout by this TP rank.
    ///
    /// `seconds` is write wall time excluding fanout waiting; `bytes` includes fanout.
    pub fn completed(&self, seconds: f64, bytes: u64) {
        let labels = self.labels();
        self.completed.inc(&labels, 1.0);
        self.latency.observe(&labels, seconds);
        self.bytes.inc(&labels, bytes as f64);
    }
    /// Record a physical room transfer failure, also counting a timeout when `timeout` is true.
    pub fn failed(&self, timeout: bool) {
        let labels = self.labels();
        self.failures.inc(&labels, 1.0);
        if timeout {
            self.timeouts.inc(&labels, 1.0);
        }
    }
}
