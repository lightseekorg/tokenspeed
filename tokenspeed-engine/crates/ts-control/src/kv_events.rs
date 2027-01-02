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

//! KV cache event publishing (`pd/kv_events.py`). Each scheduler drain
//! batches prefix-cache changes since the previous publication, including
//! publications during forward waits. A ZMQ PUB socket sends each
//! `KVEventBatch` and an optional ROUTER socket replays missed batches.
//!
//! The wire, unchanged from the Python publisher's: `[topic, seq, payload]`
//! frames, the sequence number 8 bytes big-endian, the payload the msgpack
//! array of the batch; a replay request is `[client, "", start_seq]`,
//! answered with every buffered batch from `start_seq` and an end marker of
//! sequence -1.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    hash::{BuildHasher, Hasher},
    ops::ControlFlow,
    sync::{mpsc as std_mpsc, Arc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use parking_lot::Mutex;
use ts_scheduler::{
    profile, KvEvent, KvEventBatch, KvEventColumns, KvEventMedium, KvEventSpecKind,
    NO_KV_EVENT_GROUP,
};
use zeromq::{PubSocket, RouterSocket, Socket, SocketRecv, SocketSend, ZmqError, ZmqMessage};

mod stats;
use stats::PendingBatch;
pub use stats::{KvEventProgress, KvEventStats};

/// How long shutdown waits for queued batches to go out
/// (`ZmqEventPublisher.SHUTDOWN_TIMEOUT`).
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);

/// Portion of [`SHUTDOWN_TIMEOUT`] reserved for graceful queue draining before
/// cancelling an in-flight stalled PUB send so socket/runtime teardown still
/// completes inside the 1s shutdown budget.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_millis(750);

/// Minimum grace window given to `ts-kv-replay` teardown during `Drop` even if
/// a stalled PUB peer consumed the entire [`SHUTDOWN_TIMEOUT`] budget.
const REPLAY_JOIN_MIN_GRACE: Duration = Duration::from_millis(50);

/// The replay stream's end marker.
const END_SEQ: [u8; 8] = (-1i64).to_be_bytes();

/// Per-frame send timeout on the dedicated replay thread so a stalled replay
/// client cannot hold up queued replay requests indefinitely.
const REPLAY_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// Total wall-clock budget per replay request so a slowly draining peer cannot
/// keep resetting the per-frame timeout and starve healthy replay clients.
const REPLAY_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Initial backoff after a `RouterSocket::recv` error on `ts-kv-replay` so a
/// persistently failing socket cannot spin at 100% CPU or flood logs.
const REPLAY_RECV_ERROR_BACKOFF_INITIAL: Duration = Duration::from_millis(10);

/// Upper bound on exponential backoff between consecutive replay `recv` errors.
const REPLAY_RECV_ERROR_BACKOFF_MAX: Duration = Duration::from_millis(200);

/// A publisher that could not start.
#[derive(Debug, thiserror::Error)]
pub enum KvEventsError {
    /// A socket failed to bind or connect.
    #[error("KV event publisher: {0}")]
    Zmq(#[from] ZmqError),
    /// The publisher thread did not start.
    #[error("KV event publisher: {0}")]
    Io(#[from] std::io::Error),
    /// The endpoint is not one this publisher serves.
    #[error("KV event publisher: unsupported endpoint {0}")]
    Endpoint(String),
    /// An environment-configured KV event knob is malformed or out of range.
    #[error("KV event publisher configuration: {0}")]
    Config(String),
}

/// `KVEventsConfig`'s publishing fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvEventsConfig {
    /// The PUB address: bound when it is a wildcard or IPC address, else
    /// connected. With attention DP each rank adds its rank to the port.
    pub endpoint: String,
    /// The ROUTER address replay requests arrive on, if any.
    pub replay_endpoint: Option<String>,
    /// Batches kept for replay.
    pub buffer_steps: usize,
    /// Batches queued for the publisher thread before `publish` waits.
    pub max_queue_size: usize,
    /// The topic frame every batch carries.
    pub topic: String,
    /// Whether per-group hybrid-attention KV events are enabled.
    pub per_group_events: bool,
}

/// `offset_endpoint_port`: a DP rank's endpoint, its TCP port moved by the
/// rank.
pub fn offset_endpoint_port(endpoint: &str, dp_rank: i64) -> Result<String, KvEventsError> {
    if dp_rank == 0 {
        return Ok(endpoint.to_owned());
    }
    if !endpoint.contains("tcp") {
        return Err(KvEventsError::Endpoint(endpoint.to_owned()));
    }
    match endpoint.rsplit_once(':') {
        Some((base, port)) => {
            let port: i64 = port
                .parse()
                .map_err(|_| KvEventsError::Endpoint(endpoint.to_owned()))?;
            Ok(format!("{base}:{}", port + dp_rank))
        }
        None => Ok(endpoint.to_owned()),
    }
}

/// The medium of a Host event, as vLLM's events name the pinned Host cache.
#[cfg(test)]
const MEDIUM_HOST: &str = "CPU_PINNED";
/// The medium of a Disk tier event, as routers name local disk.
#[cfg(test)]
const MEDIUM_DISK: &str = "DISK";

/// Pre-encoded msgpack fixstr tags matching `Encoder::str` byte for byte.
const TAG_BLOCK_STORED: &[u8] = b"\xabBlockStored";
const TAG_BLOCK_REMOVED: &[u8] = b"\xacBlockRemoved";
const TAG_MEDIUM_HOST: &[u8] = b"\xaaCPU_PINNED";
const TAG_MEDIUM_DISK: &[u8] = b"\xa4DISK";
const TAG_KIND_FULL_ATTENTION: &[u8] = b"\xaefull_attention";
const TAG_KIND_MLA_ATTENTION: &[u8] = b"\xadmla_attention";
const TAG_KIND_SLIDING_WINDOW: &[u8] = b"\xaesliding_window";
const TAG_KIND_SLIDING_WINDOW_MLA: &[u8] = b"\xb2sliding_window_mla";
const TAG_KIND_MAMBA: &[u8] = b"\xa5mamba";

/// Default maximum blocks merged into one wire `BlockStored` or `BlockRemoved`
/// event (aligned with Dynamo's `DEFAULT_MAX_BATCH_BLOCKS = 128`).
///
/// Override via `TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS` (`0` or `1` disables
/// coalescing; valid range `0..=1024`).
pub const DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS: usize = 128;
const MAX_KV_EVENT_COALESCE_MAX_BLOCKS: usize = 1024;

fn parse_kv_event_coalesce_max_blocks_value(raw: &str) -> Result<usize, String> {
    let parsed = raw.trim().parse::<usize>().map_err(|_| {
        format!(
            "TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS must be an integer in 0..={MAX_KV_EVENT_COALESCE_MAX_BLOCKS} (0 or 1 disables coalescing), got {raw:?}"
        )
    })?;
    if parsed > MAX_KV_EVENT_COALESCE_MAX_BLOCKS {
        return Err(format!(
            "TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS must be an integer in 0..={MAX_KV_EVENT_COALESCE_MAX_BLOCKS} (0 or 1 disables coalescing), got {parsed}"
        ));
    }
    Ok(parsed.max(1))
}

fn kv_event_coalesce_max_blocks_from_env() -> Result<usize, KvEventsError> {
    match std::env::var("TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS") {
        Ok(raw) => parse_kv_event_coalesce_max_blocks_value(&raw).map_err(KvEventsError::Config),
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS),
        Err(error) => Err(KvEventsError::Config(format!(
            "TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS: {error}"
        ))),
    }
}

#[inline]
fn encode_medium(encoder: &mut ts_wire::msgpack::Encoder, medium: KvEventMedium) {
    // vLLM's layout: nil is the GPU cache.
    match medium {
        KvEventMedium::Device => encoder.nil(),
        KvEventMedium::Host => encoder.raw_bytes(TAG_MEDIUM_HOST),
        KvEventMedium::Disk => encoder.raw_bytes(TAG_MEDIUM_DISK),
    }
}

#[inline]
fn encode_spec_kind(encoder: &mut ts_wire::msgpack::Encoder, kind: KvEventSpecKind) {
    match kind {
        KvEventSpecKind::None => encoder.nil(),
        KvEventSpecKind::FullAttention => encoder.raw_bytes(TAG_KIND_FULL_ATTENTION),
        KvEventSpecKind::MlaAttention => encoder.raw_bytes(TAG_KIND_MLA_ATTENTION),
        KvEventSpecKind::SlidingWindow => encoder.raw_bytes(TAG_KIND_SLIDING_WINDOW),
        KvEventSpecKind::SlidingWindowMla => encoder.raw_bytes(TAG_KIND_SLIDING_WINDOW_MLA),
        KvEventSpecKind::Mamba => encoder.raw_bytes(TAG_KIND_MAMBA),
    }
}

const NUM_KV_EVENT_MEDIA: usize = 3;

/// Fixed emission order for non-empty `BlockRemoved` buckets within a removal
/// phase (`Disk -> Host -> Device`, matching `medium DESC`). In
/// `tokenspeed-scheduler/csrc/scheduler/kv_cache_events.cpp`, `Device` blocks
/// require a `Device` parent while `Host`/`Disk` blocks may attach to a parent
/// visible on any tier. Emitting lower tiers first guarantees a `Device` parent
/// is never removed ahead of its `Host`/`Disk` children (and a `Host` parent is
/// never removed ahead of its `Disk` children); the one unprotected cross-tier
/// case—a Disk-only-visible parent whose `Removed(Disk)` is emitted before a
/// child's `Removed(Host)` in the same phase—is safe because subscribers apply
/// removals independently per `(medium, hash)`.
const REMOVED_MEDIUM_ORDER: [KvEventMedium; NUM_KV_EVENT_MEDIA] = [
    KvEventMedium::Disk,
    KvEventMedium::Host,
    KvEventMedium::Device,
];

#[inline]
fn medium_slot(medium: KvEventMedium) -> u8 {
    match medium {
        KvEventMedium::Device => 0,
        KvEventMedium::Host => 1,
        KvEventMedium::Disk => 2,
    }
}

/// Fast non-cryptographic hasher for internal `(medium_slot, u64_hash)` and
/// `u64` lookup tables. Keys still compare by exact equality.
#[derive(Default)]
struct FastHash(u64);

impl Hasher for FastHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(value);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(value);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        let mut x = value ^ self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        self.0 = x;
    }
}

#[derive(Default, Clone, Copy)]
struct BuildFastHash;

impl BuildHasher for BuildFastHash {
    type Hasher = FastHash;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHash(0)
    }
}

trait EventSource<'a> {
    fn len(&self) -> usize;
    fn has_groups(&self) -> bool;
    fn is_stored(&self, index: usize) -> bool;
    fn get(&self, index: usize) -> KvEvent<'a>;
}

impl<'a> EventSource<'a> for KvEventColumns<'a> {
    #[inline]
    fn len(&self) -> usize {
        KvEventColumns::len(self)
    }

    #[inline]
    fn has_groups(&self) -> bool {
        KvEventColumns::has_groups(self)
    }

    #[inline]
    fn is_stored(&self, index: usize) -> bool {
        KvEventColumns::is_stored(self, index)
    }

    #[inline]
    fn get(&self, index: usize) -> KvEvent<'a> {
        KvEventColumns::get(self, index)
    }
}

#[cfg(test)]
impl<'a> EventSource<'a> for [KvEvent<'a>] {
    #[inline]
    fn len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn has_groups(&self) -> bool {
        self.iter().any(|ev| ev.group_idx.is_some())
    }

    #[inline]
    fn is_stored(&self, index: usize) -> bool {
        self[index].stored
    }

    #[inline]
    fn get(&self, index: usize) -> KvEvent<'a> {
        self[index]
    }
}

#[cfg(test)]
enum WireEvent {
    Removed {
        medium: KvEventMedium,
        group_idx: Option<u32>,
        hashes: Vec<u64>,
    },
    Stored {
        medium: KvEventMedium,
        group_idx: Option<u32>,
        spec_kind: KvEventSpecKind,
        sliding_window: Option<u32>,
        parent: Option<u64>,
        hashes: Vec<u64>,
        total_tokens: usize,
    },
}

/// Chain length at which duplicate-hash tracking promotes from linear scan over
/// linked events to a pooled `HashSet<u64>`, avoiding per-chain heap
/// allocations for standalone and short chains.
const STORED_CHAIN_SEEN_SET_THRESHOLD: usize = 16;

const NO_NEXT: u32 = u32::MAX;
const NO_SEEN_SET: u32 = u32::MAX;
const NO_GROUP_BUCKET: u32 = u32::MAX;

#[derive(Clone, Copy)]
enum WireEventRef {
    Removed {
        medium: KvEventMedium,
        group_idx: u32,
        /// `NO_GROUP_BUCKET` indexes `removed_hashes[medium_slot(medium)]`;
        /// otherwise indexes `grouped_removed_bufs[grouped_bucket]`.
        grouped_bucket: u32,
        start: usize,
        len: usize,
    },
    Stored {
        chain_idx: u32,
    },
}

#[derive(Clone, Copy)]
struct StoredChainMeta {
    medium: KvEventMedium,
    group_idx: u32,
    spec_kind: KvEventSpecKind,
    sliding_window: u32,
    wire_idx: u32,
    has_parent: bool,
    parent: u64,
    block_size: i32,
    head_ev: u32,
    tail_ev: u32,
    hash_count: usize,
    token_count: usize,
    seen_pool_idx: u32,
}

/// Reusable scratch buffers for zero-per-chain-allocation per-round coalescing.
#[derive(Default)]
struct CoalesceScratch {
    wire_events: Vec<WireEventRef>,
    /// Per-medium reusable hash buffers indexed by [`medium_slot`]
    /// (`0 = Device`, `1 = Host`, `2 = Disk`) for flat batches.
    removed_hashes: [Vec<u64>; NUM_KV_EVENT_MEDIA],
    /// Per-`(medium, group_idx)` reusable hash buffers for grouped batches.
    grouped_removed_bufs: Vec<Vec<u64>>,
    grouped_removed_keys: Vec<(KvEventMedium, u32)>,
    grouped_removed_used: usize,
    grouped_removed_map: HashMap<(u8, u32), usize, BuildFastHash>,
    grouped_seg_gen: Vec<u32>,
    grouped_seg_starts: Vec<usize>,
    grouped_seg_order: Vec<usize>,
    grouped_seg_groups: Vec<u32>,
    grouped_seg_round: u32,
    chains: Vec<StoredChainMeta>,
    next_ev: Vec<u32>,
    open_tail: HashMap<(u8, u32, u64), u32, BuildFastHash>,
    /// Latest (maximum) wire index of each hash stored by a main group in the
    /// current `Stored` segment, preventing a non-main chain started earlier
    /// from hoisting a shared hash ahead of any same-round main store (across
    /// media or multiple main groups).
    main_stored_wire_idx: HashMap<u64, u32, BuildFastHash>,
    seen_pool: Vec<HashSet<u64, BuildFastHash>>,
    seen_free: Vec<u32>,
    seen_used: usize,
    multi_hash_seen: HashSet<u64, BuildFastHash>,
}

impl CoalesceScratch {
    fn reset_seen_pool(&mut self) {
        for set in &mut self.seen_pool[..self.seen_used] {
            set.clear();
        }
        self.seen_free.clear();
        self.seen_used = 0;
    }

    fn alloc_seen_set(&mut self, capacity: usize) -> u32 {
        if let Some(idx) = self.seen_free.pop() {
            let set = &mut self.seen_pool[idx as usize];
            set.clear();
            if set.capacity() < capacity {
                set.reserve(capacity);
            }
            return idx;
        }
        let idx = self.seen_used;
        self.seen_used += 1;
        if idx == self.seen_pool.len() {
            self.seen_pool
                .push(HashSet::with_capacity_and_hasher(capacity, BuildFastHash));
        } else {
            let set = &mut self.seen_pool[idx];
            set.clear();
            if set.capacity() < capacity {
                set.reserve(capacity);
            }
        }
        idx as u32
    }

    #[inline]
    fn release_seen_set(&mut self, chain_idx: usize) {
        let seen_idx = self.chains[chain_idx].seen_pool_idx;
        if seen_idx != NO_SEEN_SET {
            self.chains[chain_idx].seen_pool_idx = NO_SEEN_SET;
            self.seen_free.push(seen_idx);
        }
    }

    fn has_unique_store_hashes(&mut self, parent: Option<u64>, block_hashes: &[u64]) -> bool {
        if let [h] = block_hashes {
            return parent != Some(*h);
        }
        self.multi_hash_seen.clear();
        if let Some(p) = parent {
            self.multi_hash_seen.insert(p);
        }
        block_hashes.iter().all(|&h| self.multi_hash_seen.insert(h))
    }

    fn is_coalesceable_store(&mut self, event: &KvEvent<'_>) -> bool {
        let Ok(block_size) = usize::try_from(event.block_size) else {
            return false;
        };
        if block_size == 0 || event.block_hashes.is_empty() {
            return false;
        }
        if event.block_hashes.len().checked_mul(block_size) != Some(event.token_ids.len()) {
            return false;
        }
        let parent = event.has_parent.then_some(event.parent_block_hash);
        self.has_unique_store_hashes(parent, event.block_hashes)
    }

    fn chain_contains_hash_linear<'a, S: EventSource<'a> + ?Sized>(
        next_ev: &[u32],
        chain: &StoredChainMeta,
        raw: &S,
        hash: u64,
    ) -> bool {
        if chain.has_parent && chain.parent == hash {
            return true;
        }
        let mut cur = chain.head_ev;
        while cur != NO_NEXT {
            if raw.get(cur as usize).block_hashes.contains(&hash) {
                return true;
            }
            cur = next_ev[cur as usize];
        }
        false
    }

    fn promote_seen_set<'a, S: EventSource<'a> + ?Sized>(
        &mut self,
        chain_idx: usize,
        raw: &S,
        max_blocks: usize,
    ) {
        let hash_count = self.chains[chain_idx].hash_count;
        if hash_count < STORED_CHAIN_SEEN_SET_THRESHOLD {
            return;
        }
        let has_parent = self.chains[chain_idx].has_parent;
        let parent = self.chains[chain_idx].parent;
        let head_ev = self.chains[chain_idx].head_ev;
        let target_cap = (max_blocks.min(1024) + usize::from(has_parent))
            .max(hash_count + usize::from(has_parent));
        let new_idx = self.alloc_seen_set(target_cap);
        let set = &mut self.seen_pool[new_idx as usize];
        if has_parent {
            set.insert(parent);
        }
        let mut cur = head_ev;
        while cur != NO_NEXT {
            set.extend(raw.get(cur as usize).block_hashes.iter().copied());
            cur = self.next_ev[cur as usize];
        }
        self.chains[chain_idx].seen_pool_idx = new_idx;
    }

    fn flush_removed_buckets(
        &mut self,
        starts: &mut [usize; NUM_KV_EVENT_MEDIA],
        max_merge_blocks: usize,
    ) {
        for medium in REMOVED_MEDIUM_ORDER {
            let slot = medium_slot(medium) as usize;
            let mut pos = starts[slot];
            let end = self.removed_hashes[slot].len();
            while pos < end {
                let chunk_len = (end - pos).min(max_merge_blocks);
                self.wire_events.push(WireEventRef::Removed {
                    medium,
                    group_idx: NO_KV_EVENT_GROUP,
                    grouped_bucket: NO_GROUP_BUCKET,
                    start: pos,
                    len: chunk_len,
                });
                pos += chunk_len;
            }
            starts[slot] = end;
        }
    }

    fn reset_grouped_removed(&mut self) {
        for buf in &mut self.grouped_removed_bufs[..self.grouped_removed_used] {
            buf.clear();
        }
        self.grouped_removed_used = 0;
        self.grouped_removed_keys.clear();
        self.grouped_removed_map.clear();
        self.grouped_seg_order.clear();
        self.grouped_seg_groups.clear();
    }

    fn next_grouped_seg_round(&mut self) -> u32 {
        if self.grouped_seg_round == u32::MAX {
            self.grouped_seg_gen.fill(0);
            self.grouped_seg_round = 0;
        }
        self.grouped_seg_round += 1;
        self.grouped_seg_round
    }

    fn flush_grouped_removed_buckets(&mut self, max_merge_blocks: usize) {
        if self.grouped_seg_groups.is_empty() {
            return;
        }
        // Emit groups in first-seen order (preserving non-main-before-main
        // withdrawal from `PerGroupKvEventView`), and within each group emit
        // `Disk -> Host -> Device` so lower-tier children precede Device parents.
        for i in 0..self.grouped_seg_groups.len() {
            let target_group = self.grouped_seg_groups[i];
            for target_medium in REMOVED_MEDIUM_ORDER {
                let Some(&bucket_idx) = self
                    .grouped_removed_map
                    .get(&(medium_slot(target_medium), target_group))
                else {
                    continue;
                };
                if self.grouped_seg_gen[bucket_idx] != self.grouped_seg_round {
                    continue;
                }
                let mut pos = self.grouped_seg_starts[bucket_idx];
                let end = self.grouped_removed_bufs[bucket_idx].len();
                while pos < end {
                    let chunk_len = (end - pos).min(max_merge_blocks);
                    self.wire_events.push(WireEventRef::Removed {
                        medium: target_medium,
                        group_idx: target_group,
                        grouped_bucket: bucket_idx as u32,
                        start: pos,
                        len: chunk_len,
                    });
                    pos += chunk_len;
                }
                self.grouped_seg_starts[bucket_idx] = end;
            }
        }
        self.grouped_seg_order.clear();
        self.grouped_seg_groups.clear();
        self.next_grouped_seg_round();
    }

    /// Coalesces one round's KV cache mutations into bounded multi-block wire
    /// event descriptors in `self.wire_events` without per-chain heap
    /// allocations.
    ///
    /// Strict invariants preserved:
    /// - Never reorders across contiguous `Removed` / `Stored` phase boundaries.
    /// - Within a contiguous `Removed` phase:
    ///   - Flat (ungrouped) batches bucket non-empty removals by `medium` and
    ///     emit them in fixed `Disk -> Host -> Device` order (chunked to
    ///     `max_merge_blocks`), preserving native leaf-first order per medium.
    ///   - Grouped batches bucket non-empty removals by `(medium, group_idx)`
    ///     and emit group-outer in first-seen `group_idx` order (with
    ///     `Disk -> Host -> Device` within each group), flushing buffered
    ///     buckets whenever a later removal returns to an earlier buffered
    ///     group after an intervening group so cross-group parent-child and
    ///     non-main-before-main withdrawal order is never inverted.
    /// - Within a contiguous `Stored` phase, scans in native order and emits
    ///   same-`(medium, group_idx)` linear `parent -> child` chains ordered by
    ///   each chain's first event's native index. Never merges blocks from
    ///   different cache groups, spec kinds, or sliding windows, and never
    ///   hoists a non-main store ahead of any same-round main store of the
    ///   same hash.
    fn plan<'a, S: EventSource<'a> + ?Sized>(&mut self, raw: &S, max_blocks: usize) {
        debug_assert!(
            max_blocks > 1,
            "CoalesceScratch::plan should only be called when coalescing is enabled (max_blocks > 1)"
        );
        let max_blocks = max_blocks.max(1);
        let max_merge_blocks = max_blocks.min(u32::MAX as usize);
        let total = raw.len();
        let has_groups = raw.has_groups();
        assert!(
            total < NO_NEXT as usize,
            "KV event batch length {total} exceeds coalescer index limit"
        );
        self.wire_events.clear();
        if has_groups {
            self.reset_grouped_removed();
        } else {
            for buf in &mut self.removed_hashes {
                buf.clear();
            }
        }
        self.chains.clear();
        self.next_ev.clear();
        self.next_ev.resize(total, NO_NEXT);

        let mut idx = 0;
        while idx < total {
            let is_stored = raw.is_stored(idx);
            let seg_start = idx;
            while idx < total && raw.is_stored(idx) == is_stored {
                idx += 1;
            }
            let seg_end = idx;

            if !is_stored {
                if !has_groups {
                    let mut starts: [usize; NUM_KV_EVENT_MEDIA] =
                        std::array::from_fn(|i| self.removed_hashes[i].len());
                    let mut has_buffered = false;

                    for ev_idx in seg_start..seg_end {
                        let ev = raw.get(ev_idx);
                        if ev.block_hashes.is_empty() {
                            if has_buffered {
                                self.flush_removed_buckets(&mut starts, max_merge_blocks);
                                has_buffered = false;
                            }
                            self.wire_events.push(WireEventRef::Removed {
                                medium: ev.medium,
                                group_idx: NO_KV_EVENT_GROUP,
                                grouped_bucket: NO_GROUP_BUCKET,
                                start: 0,
                                len: 0,
                            });
                            continue;
                        }
                        let slot = medium_slot(ev.medium) as usize;
                        self.removed_hashes[slot].extend_from_slice(ev.block_hashes);
                        has_buffered = true;
                    }

                    if has_buffered {
                        self.flush_removed_buckets(&mut starts, max_merge_blocks);
                    }
                    continue;
                }

                let mut seg_round = self.next_grouped_seg_round();
                for ev_idx in seg_start..seg_end {
                    let ev = raw.get(ev_idx);
                    let group_idx = ev.group_idx.unwrap_or(NO_KV_EVENT_GROUP);
                    if ev.block_hashes.is_empty() {
                        if !self.grouped_seg_groups.is_empty() {
                            self.flush_grouped_removed_buckets(max_merge_blocks);
                            seg_round = self.grouped_seg_round;
                        }
                        self.wire_events.push(WireEventRef::Removed {
                            medium: ev.medium,
                            group_idx,
                            grouped_bucket: NO_GROUP_BUCKET,
                            start: 0,
                            len: 0,
                        });
                        continue;
                    }
                    // Flush before returning to an earlier buffered group after
                    // an intervening group so alternating removals (e.g.
                    // `SWA(d2) -> State(d1) -> SWA(d0)`) never hoist a
                    // shallower removal ahead of an intervening group's child.
                    if self.grouped_seg_groups.last() != Some(&group_idx) {
                        if self.grouped_seg_groups.contains(&group_idx) {
                            self.flush_grouped_removed_buckets(max_merge_blocks);
                            seg_round = self.grouped_seg_round;
                        }
                        self.grouped_seg_groups.push(group_idx);
                    }
                    let slot = medium_slot(ev.medium);
                    let bucket_idx =
                        if let Some(&existing) = self.grouped_removed_map.get(&(slot, group_idx)) {
                            existing
                        } else {
                            let new_idx = self.grouped_removed_used;
                            self.grouped_removed_used += 1;
                            if new_idx == self.grouped_removed_bufs.len() {
                                self.grouped_removed_bufs.push(Vec::new());
                                self.grouped_seg_gen.push(0);
                                self.grouped_seg_starts.push(0);
                            } else {
                                self.grouped_removed_bufs[new_idx].clear();
                                self.grouped_seg_gen[new_idx] = 0;
                                self.grouped_seg_starts[new_idx] = 0;
                            }
                            self.grouped_removed_keys.push((ev.medium, group_idx));
                            self.grouped_removed_map.insert((slot, group_idx), new_idx);
                            new_idx
                        };
                    if self.grouped_seg_gen[bucket_idx] != seg_round {
                        self.grouped_seg_gen[bucket_idx] = seg_round;
                        self.grouped_seg_starts[bucket_idx] =
                            self.grouped_removed_bufs[bucket_idx].len();
                        self.grouped_seg_order.push(bucket_idx);
                    }
                    self.grouped_removed_bufs[bucket_idx].extend_from_slice(ev.block_hashes);
                }
                self.flush_grouped_removed_buckets(max_merge_blocks);
                continue;
            }

            self.open_tail.clear();
            if has_groups {
                self.main_stored_wire_idx.clear();
            }
            self.reset_seen_pool();
            let seg_len = seg_end - seg_start;
            if self.chains.capacity() < self.chains.len() + (seg_len / max_blocks).max(1) {
                self.chains.reserve((seg_len / max_blocks).max(1));
            }

            for ev_idx in seg_start..seg_end {
                let ev = raw.get(ev_idx);
                let slot = medium_slot(ev.medium);
                let group_idx = ev.group_idx.unwrap_or(NO_KV_EVENT_GROUP);
                let sliding_window = ev.sliding_window.unwrap_or(0);
                let is_main = matches!(
                    ev.spec_kind,
                    KvEventSpecKind::FullAttention | KvEventSpecKind::MlaAttention
                );
                let is_non_main = has_groups && !is_main && ev.spec_kind != KvEventSpecKind::None;
                let coalesceable = self.is_coalesceable_store(&ev);
                let mut merged_chain: Option<u32> = None;

                if coalesceable && ev.has_parent {
                    let parent_key = (slot, group_idx, ev.parent_block_hash);
                    if let std::collections::hash_map::Entry::Occupied(occ) =
                        self.open_tail.entry(parent_key)
                    {
                        let chain_idx_u32 = *occ.get();
                        let chain_idx = chain_idx_u32 as usize;
                        let chain = self.chains[chain_idx];
                        let main_order_ok = !is_non_main
                            || ev.block_hashes.iter().all(|h| {
                                self.main_stored_wire_idx
                                    .get(h)
                                    .is_none_or(|&main_wire_idx| main_wire_idx < chain.wire_idx)
                            });
                        let fits = main_order_ok
                            && chain.block_size == ev.block_size
                            && chain.spec_kind == ev.spec_kind
                            && chain.sliding_window == sliding_window
                            && chain
                                .hash_count
                                .checked_add(ev.block_hashes.len())
                                .is_some_and(|n| n <= max_merge_blocks)
                            && chain
                                .token_count
                                .checked_add(ev.token_ids.len())
                                .is_some_and(|n| n <= u32::MAX as usize);
                        if fits {
                            let accepted = if chain.seen_pool_idx != NO_SEEN_SET {
                                if let [h] = ev.block_hashes {
                                    // Single-probe uniqueness check + record for the 1-block hot path.
                                    self.seen_pool[chain.seen_pool_idx as usize].insert(*h)
                                } else {
                                    let set = &mut self.seen_pool[chain.seen_pool_idx as usize];
                                    if ev.block_hashes.iter().all(|h| !set.contains(h)) {
                                        set.extend(ev.block_hashes.iter().copied());
                                        true
                                    } else {
                                        false
                                    }
                                }
                            } else {
                                let next_ev = &self.next_ev;
                                ev.block_hashes.iter().all(|&h| {
                                    !Self::chain_contains_hash_linear(next_ev, &chain, raw, h)
                                })
                            };
                            if accepted {
                                occ.remove();
                                merged_chain = Some(chain_idx_u32);
                            }
                        }
                    }
                }

                let emitted_wire_idx = if let Some(chain_idx_u32) = merged_chain {
                    let chain_idx = chain_idx_u32 as usize;
                    let wire_idx = self.chains[chain_idx].wire_idx;
                    let prev_tail = self.chains[chain_idx].tail_ev as usize;
                    self.next_ev[prev_tail] = ev_idx as u32;
                    let chain = &mut self.chains[chain_idx];
                    chain.tail_ev = ev_idx as u32;
                    chain.hash_count += ev.block_hashes.len();
                    chain.token_count += ev.token_ids.len();
                    let new_len = chain.hash_count;
                    if new_len < max_merge_blocks {
                        if chain.seen_pool_idx == NO_SEEN_SET {
                            self.promote_seen_set(chain_idx, raw, max_merge_blocks);
                        }
                        let new_tail = *ev.block_hashes.last().expect("non-empty chain");
                        self.open_tail
                            .entry((slot, group_idx, new_tail))
                            .or_insert(chain_idx_u32);
                    } else {
                        // Chain is closed forever; recycle its seen set immediately.
                        self.release_seen_set(chain_idx);
                    }
                    wire_idx
                } else {
                    let wire_idx = self.wire_events.len() as u32;
                    let chain_idx_u32 = self.chains.len() as u32;
                    self.chains.push(StoredChainMeta {
                        medium: ev.medium,
                        group_idx,
                        spec_kind: ev.spec_kind,
                        sliding_window,
                        wire_idx,
                        has_parent: ev.has_parent,
                        parent: ev.parent_block_hash,
                        block_size: ev.block_size,
                        head_ev: ev_idx as u32,
                        tail_ev: ev_idx as u32,
                        hash_count: ev.block_hashes.len(),
                        token_count: ev.token_ids.len(),
                        seen_pool_idx: NO_SEEN_SET,
                    });
                    self.wire_events.push(WireEventRef::Stored {
                        chain_idx: chain_idx_u32,
                    });
                    if coalesceable
                        && ev.block_hashes.len() < max_merge_blocks
                        && ev.token_ids.len() <= u32::MAX as usize
                    {
                        let tail = *ev.block_hashes.last().expect("non-empty store");
                        self.open_tail
                            .entry((slot, group_idx, tail))
                            .or_insert(chain_idx_u32);
                    }
                    wire_idx
                };
                if has_groups && is_main {
                    for &h in ev.block_hashes {
                        self.main_stored_wire_idx
                            .entry(h)
                            .and_modify(|idx| *idx = (*idx).max(emitted_wire_idx))
                            .or_insert(emitted_wire_idx);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn coalesce_wire_events(raw: &[KvEvent<'_>], max_blocks: usize) -> Vec<WireEvent> {
    if max_blocks <= 1 {
        return raw
            .iter()
            .map(|ev| {
                if ev.stored {
                    WireEvent::Stored {
                        medium: ev.medium,
                        group_idx: ev.group_idx,
                        spec_kind: ev.spec_kind,
                        sliding_window: ev.sliding_window,
                        parent: ev.has_parent.then_some(ev.parent_block_hash),
                        hashes: ev.block_hashes.to_vec(),
                        total_tokens: ev.token_ids.len(),
                    }
                } else {
                    WireEvent::Removed {
                        medium: ev.medium,
                        group_idx: ev.group_idx,
                        hashes: ev.block_hashes.to_vec(),
                    }
                }
            })
            .collect();
    }
    let mut scratch = CoalesceScratch::default();
    scratch.plan(raw, max_blocks);
    let mut out = Vec::with_capacity(scratch.wire_events.len());
    for &item in &scratch.wire_events {
        match item {
            WireEventRef::Removed {
                medium,
                group_idx,
                grouped_bucket,
                start,
                len,
            } => {
                let slice = if len == 0 {
                    &[][..]
                } else if grouped_bucket == NO_GROUP_BUCKET {
                    let slot = medium_slot(medium) as usize;
                    &scratch.removed_hashes[slot][start..start + len]
                } else {
                    &scratch.grouped_removed_bufs[grouped_bucket as usize][start..start + len]
                };
                out.push(WireEvent::Removed {
                    medium,
                    group_idx: (group_idx != NO_KV_EVENT_GROUP).then_some(group_idx),
                    hashes: slice.to_vec(),
                });
            }
            WireEventRef::Stored { chain_idx } => {
                let chain = scratch.chains[chain_idx as usize];
                let mut hashes = Vec::with_capacity(chain.hash_count);
                let mut cur = chain.head_ev;
                while cur != NO_NEXT {
                    let ev = raw[cur as usize];
                    hashes.extend_from_slice(ev.block_hashes);
                    cur = scratch.next_ev[cur as usize];
                }
                out.push(WireEvent::Stored {
                    medium: chain.medium,
                    group_idx: (chain.group_idx != NO_KV_EVENT_GROUP).then_some(chain.group_idx),
                    spec_kind: chain.spec_kind,
                    sliding_window: (chain.sliding_window > 0).then_some(chain.sliding_window),
                    parent: chain.has_parent.then_some(chain.parent),
                    hashes,
                    total_tokens: chain.token_count,
                });
            }
        }
    }
    out
}

#[inline]
fn estimate_encoded_bytes(wire_events: usize, total_hashes: usize, total_tokens: usize) -> usize {
    total_tokens
        .saturating_mul(4)
        .saturating_add(total_hashes.saturating_mul(9))
        .saturating_add(wire_events.saturating_mul(48))
        .saturating_add(32)
}

#[inline]
fn encode_grouped_store_tail(
    encoder: &mut ts_wire::msgpack::Encoder,
    group_idx: u32,
    spec_kind: KvEventSpecKind,
    sliding_window: Option<u32>,
) {
    // vLLM / SMG positional slots 7..=11:
    // lora_name (nil), extra_keys (nil), group_idx, kv_cache_spec_kind,
    // kv_cache_spec_sliding_window.
    encoder.nil();
    encoder.nil();
    encoder.uint(u64::from(group_idx));
    encode_spec_kind(encoder, spec_kind);
    match sliding_window {
        Some(window) => encoder.uint(u64::from(window)),
        None => encoder.nil(),
    }
}

/// One round's events as the publisher's payload (`KVEventBatch`): the
/// time, the events and this rank's attention-DP rank.
pub fn encode_batch(timestamp: f64, events: &KvEventBatch, dp_rank: i64) -> Vec<u8> {
    let cols = events.columns();
    let mut encoder = ts_wire::msgpack::Encoder::with_capacity(estimate_encoded_bytes(
        cols.len(),
        cols.total_hashes(),
        cols.total_tokens(),
    ));
    encoder.array_len(3);
    encoder.float(timestamp);
    encoder.array_len(cols.len());
    for i in 0..cols.len() {
        let event = cols.get(i);
        // vLLM's layout: flat events use 7-slot BlockStored / 3-slot BlockRemoved
        // (lora_id nil, medium nil for GPU); grouped hybrid events append
        // lora_name (nil), extra_keys (nil), group_idx, kv_cache_spec_kind, and
        // kv_cache_spec_sliding_window (12-slot BlockStored / 4-slot BlockRemoved).
        if event.stored {
            if let Some(group_idx) = event.group_idx {
                encoder.array_len(12);
                encoder.raw_bytes(TAG_BLOCK_STORED);
                hashes(&mut encoder, event.block_hashes);
                if event.has_parent {
                    encoder.uint(event.parent_block_hash);
                } else {
                    encoder.nil();
                }
                encoder.array_len(event.token_ids.len());
                encoder.write_i32_elements(event.token_ids);
                encoder.int(i64::from(event.block_size));
                encoder.nil();
                encode_medium(&mut encoder, event.medium);
                encode_grouped_store_tail(
                    &mut encoder,
                    group_idx,
                    event.spec_kind,
                    event.sliding_window,
                );
            } else {
                encoder.array_len(7);
                encoder.raw_bytes(TAG_BLOCK_STORED);
                hashes(&mut encoder, event.block_hashes);
                if event.has_parent {
                    encoder.uint(event.parent_block_hash);
                } else {
                    encoder.nil();
                }
                encoder.array_len(event.token_ids.len());
                encoder.write_i32_elements(event.token_ids);
                encoder.int(i64::from(event.block_size));
                encoder.nil();
                encode_medium(&mut encoder, event.medium);
            }
        } else if let Some(group_idx) = event.group_idx {
            encoder.array_len(4);
            encoder.raw_bytes(TAG_BLOCK_REMOVED);
            hashes(&mut encoder, event.block_hashes);
            encode_medium(&mut encoder, event.medium);
            encoder.uint(u64::from(group_idx));
        } else {
            encoder.array_len(3);
            encoder.raw_bytes(TAG_BLOCK_REMOVED);
            hashes(&mut encoder, event.block_hashes);
            encode_medium(&mut encoder, event.medium);
        }
    }
    encoder.int(dp_rank);
    encoder.into_single_frame()
}

fn encode_coalesced_batch_with_scratch(
    timestamp: f64,
    events: &KvEventBatch,
    dp_rank: i64,
    max_blocks: usize,
    scratch: &mut CoalesceScratch,
) -> Vec<u8> {
    if max_blocks <= 1 || events.is_empty() {
        return encode_batch(timestamp, events, dp_rank);
    }
    let cols = events.columns();
    if cols.len() == 1 {
        let ev = cols.get(0);
        if ev.stored || ev.block_hashes.len() <= max_blocks.min(u32::MAX as usize) {
            return encode_batch(timestamp, events, dp_rank);
        }
    }
    scratch.plan(&cols, max_blocks);

    let mut encoder = ts_wire::msgpack::Encoder::with_capacity(estimate_encoded_bytes(
        scratch.wire_events.len(),
        cols.total_hashes(),
        cols.total_tokens(),
    ));
    encoder.array_len(3);
    encoder.float(timestamp);
    encoder.array_len(scratch.wire_events.len());
    for &event in &scratch.wire_events {
        match event {
            WireEventRef::Stored { chain_idx } => {
                let chain = scratch.chains[chain_idx as usize];
                let grouped = chain.group_idx != NO_KV_EVENT_GROUP;
                encoder.array_len(if grouped { 12 } else { 7 });
                encoder.raw_bytes(TAG_BLOCK_STORED);
                if chain.head_ev == chain.tail_ev {
                    let ev = cols.get(chain.head_ev as usize);
                    hashes(&mut encoder, ev.block_hashes);
                    if chain.has_parent {
                        encoder.uint(chain.parent);
                    } else {
                        encoder.nil();
                    }
                    encoder.array_len(ev.token_ids.len());
                    encoder.write_i32_elements(ev.token_ids);
                } else {
                    encoder.array_len(chain.hash_count);
                    let mut cur = chain.head_ev;
                    while cur != NO_NEXT {
                        encoder.write_u64_elements(cols.get(cur as usize).block_hashes);
                        cur = scratch.next_ev[cur as usize];
                    }
                    if chain.has_parent {
                        encoder.uint(chain.parent);
                    } else {
                        encoder.nil();
                    }
                    encoder.array_len(chain.token_count);
                    let mut cur = chain.head_ev;
                    while cur != NO_NEXT {
                        encoder.write_i32_elements(cols.get(cur as usize).token_ids);
                        cur = scratch.next_ev[cur as usize];
                    }
                }
                encoder.int(i64::from(chain.block_size));
                encoder.nil();
                encode_medium(&mut encoder, chain.medium);
                if grouped {
                    encode_grouped_store_tail(
                        &mut encoder,
                        chain.group_idx,
                        chain.spec_kind,
                        (chain.sliding_window > 0).then_some(chain.sliding_window),
                    );
                }
            }
            WireEventRef::Removed {
                medium,
                group_idx,
                grouped_bucket,
                start,
                len,
            } => {
                let slice = if len == 0 {
                    &[][..]
                } else if grouped_bucket == NO_GROUP_BUCKET {
                    let slot = medium_slot(medium) as usize;
                    &scratch.removed_hashes[slot][start..start + len]
                } else {
                    &scratch.grouped_removed_bufs[grouped_bucket as usize][start..start + len]
                };
                if group_idx != NO_KV_EVENT_GROUP {
                    encoder.array_len(4);
                    encoder.raw_bytes(TAG_BLOCK_REMOVED);
                    hashes(&mut encoder, slice);
                    encode_medium(&mut encoder, medium);
                    encoder.uint(u64::from(group_idx));
                } else {
                    encoder.array_len(3);
                    encoder.raw_bytes(TAG_BLOCK_REMOVED);
                    hashes(&mut encoder, slice);
                    encode_medium(&mut encoder, medium);
                }
            }
        }
    }
    encoder.int(dp_rank);
    encoder.into_single_frame()
}

/// Encodes one round's events after per-round coalescing into multi-block
/// `BlockStored` / `BlockRemoved` wire events. Merged events carry at most
/// `max_blocks` blocks, while an individual raw `BlockStored` event already
/// exceeding `max_blocks` passes through unsplit. Passing `max_blocks <= 1`
/// produces the exact raw encoding of [`encode_batch`].
pub fn encode_coalesced_batch(
    timestamp: f64,
    events: &KvEventBatch,
    dp_rank: i64,
    max_blocks: usize,
) -> Vec<u8> {
    let mut scratch = CoalesceScratch::default();
    encode_coalesced_batch_with_scratch(timestamp, events, dp_rank, max_blocks, &mut scratch)
}

#[inline]
fn hashes(encoder: &mut ts_wire::msgpack::Encoder, hashes: &[u64]) {
    encoder.array_len(hashes.len());
    encoder.write_u64_elements(hashes);
}

/// Bind addresses as libzmq reads them: `*` is every interface.
pub(crate) fn bind_address(endpoint: &str) -> String {
    endpoint.replace("://*:", "://0.0.0.0:")
}

struct Publication {
    timestamp: f64,
    events: KvEventBatch,
}

struct ReplayRing {
    entries: VecDeque<(u64, Bytes)>,
    max_steps: usize,
}

impl ReplayRing {
    fn new(max_steps: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            max_steps,
        }
    }

    fn push(&mut self, seq: u64, payload: Bytes) {
        if self.max_steps == 0 {
            return;
        }
        self.entries.push_back((seq, payload));
        while self.entries.len() > self.max_steps {
            self.entries.pop_front();
        }
    }

    fn snapshot_from(&self, start_seq: u64) -> Vec<(u64, Bytes)> {
        let first_idx = self.entries.partition_point(|(seq, _)| *seq < start_seq);
        self.entries.iter().skip(first_idx).cloned().collect()
    }
}

struct ReplayThread {
    shutdown: tokio::sync::watch::Sender<bool>,
    done: std_mpsc::Receiver<()>,
    handle: Option<thread::JoinHandle<()>>,
}

/// Reclaims material excess allocation slack (such as the 4-byte-per-token
/// MsgPack pre-reservation when tokens encode smaller) before retaining a
/// payload inside the replay ring.
#[inline]
fn compact_for_replay(buf: &mut Vec<u8>) {
    if buf.capacity() > buf.len().saturating_mul(2) && buf.capacity() - buf.len() >= 1024 {
        buf.shrink_to_fit();
    }
}

/// One rank's publisher; dropping it sends what is queued, for up to a
/// second.
pub struct KvEventPublisher {
    queue: Option<tokio::sync::mpsc::Sender<PendingBatch<Publication>>>,
    pub_shutdown: Option<tokio::sync::watch::Sender<bool>>,
    progress: KvEventProgress,
    done: std_mpsc::Receiver<()>,
    worker: Option<thread::JoinHandle<()>>,
    replay: Option<ReplayThread>,
}

impl KvEventPublisher {
    /// Start publishing for attention-DP rank `dp_rank`.
    pub fn start(config: &KvEventsConfig, dp_rank: i64) -> Result<Self, KvEventsError> {
        let coalesce_max_blocks = kv_event_coalesce_max_blocks_from_env()?;
        let endpoint = offset_endpoint_port(&config.endpoint, dp_rank)?;
        let replay_endpoint = config
            .replay_endpoint
            .as_deref()
            .map(|endpoint| offset_endpoint_port(endpoint, dp_rank))
            .transpose()?;
        if endpoint.starts_with("inproc://") {
            return Err(KvEventsError::Endpoint(endpoint));
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let mut publisher = PubSocket::new();
        let binds =
            endpoint.contains('*') || endpoint.contains("::") || endpoint.starts_with("ipc://");
        runtime.block_on(async {
            if binds {
                publisher.bind(&bind_address(&endpoint)).await.map(drop)
            } else {
                publisher.connect(&endpoint).await
            }
        })?;
        // Bind the optional replay ROUTER synchronously on its own runtime
        // before spawning either thread so bind errors propagate cleanly and
        // live PUB stays isolated from replay peers.
        let (replay_setup, publisher_replay_ring) = match &replay_endpoint {
            Some(address) => {
                let replay_runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let mut router = RouterSocket::new();
                replay_runtime.block_on(router.bind(&bind_address(address)))?;
                let ring = Arc::new(Mutex::new(ReplayRing::new(config.buffer_steps)));
                let publisher_ring = (config.buffer_steps > 0).then(|| Arc::clone(&ring));
                (Some((replay_runtime, router, ring)), publisher_ring)
            }
            None => (None, None),
        };
        tracing::info!(
            endpoint,
            replay = ?replay_endpoint,
            per_group = config.per_group_events,
            "publishing KV cache events"
        );
        let (queue, batches) =
            tokio::sync::mpsc::channel::<PendingBatch<Publication>>(config.max_queue_size.max(1));
        let (done_tx, done) = std_mpsc::channel();
        let (pub_shutdown_tx, pub_shutdown_rx) = tokio::sync::watch::channel(false);
        let state = PublisherState {
            publisher,
            replay_ring: publisher_replay_ring,
            topic: Bytes::from(config.topic.clone().into_bytes()),
            dp_rank,
            next_seq: 0,
            coalesce_max_blocks,
            scratch: CoalesceScratch::default(),
        };
        let worker = thread::Builder::new()
            .name("ts-kv-events".to_owned())
            .spawn(move || {
                runtime.block_on(state.run(batches, pub_shutdown_rx));
                drop(runtime);
                let _ = done_tx.send(());
            })?;
        let mut this = Self {
            queue: Some(queue),
            pub_shutdown: Some(pub_shutdown_tx),
            progress: KvEventProgress::default(),
            done,
            worker: Some(worker),
            replay: None,
        };
        if let Some((replay_runtime, router, replay_ring)) = replay_setup {
            let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
            let (replay_done_tx, replay_done) = std_mpsc::channel();
            let replay_handle = thread::Builder::new()
                .name("ts-kv-replay".to_owned())
                .spawn(move || {
                    replay_runtime.block_on(run_replay(router, replay_ring, shutdown_rx));
                    drop(replay_runtime);
                    let _ = replay_done_tx.send(());
                })?;
            this.replay = Some(ReplayThread {
                shutdown: shutdown_tx,
                done: replay_done,
                handle: Some(replay_handle),
            });
        }
        Ok(this)
    }

    /// Observe queued and in-flight data without extending worker lifetime.
    pub fn progress(&self) -> KvEventProgress {
        self.progress.clone()
    }

    /// Move one round's independent snapshot to the publisher. Encoding and
    /// snapshot destruction run on its thread. This call still waits when the
    /// bounded queue is full: accepted events retain FIFO/replay semantics.
    pub fn publish(&self, events: KvEventBatch) {
        if events.is_empty() {
            return;
        }
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_secs_f64());
        if let Some(queue) = &self.queue {
            let bytes = events.byte_size();
            let pending = self
                .progress
                .track(Publication { timestamp, events }, bytes);
            match queue.try_send(pending) {
                Ok(()) => {}
                Err(tokio::sync::mpsc::error::TrySendError::Full(pending)) => {
                    let start = Instant::now();
                    let result = queue.blocking_send(pending);
                    self.progress.enqueued(start.elapsed());
                    if result.is_err() {
                        tracing::warn!("the KV event publisher stopped; dropping a batch");
                    }
                }
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                    tracing::warn!("the KV event publisher stopped; dropping a batch");
                }
            }
        }
    }
}

impl Drop for KvEventPublisher {
    fn drop(&mut self) {
        // Close the publish queue so `ts-kv-events` drains queued batches, and
        // wake `ts-kv-replay` concurrently so shutdown never waits on idle recv
        // or a stalled replay peer.
        self.queue = None;
        if let Some(replay) = &self.replay {
            let _ = replay.shutdown.send(true);
        }
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        match self.done.recv_timeout(SHUTDOWN_DRAIN_TIMEOUT) {
            Ok(()) => {
                if let Some(handle) = self.worker.take() {
                    let _ = handle.join();
                }
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                tracing::warn!(
                    "KV event batches still queued at shutdown; cancelling in-flight PUB send"
                );
                if let Some(pub_shutdown) = &self.pub_shutdown {
                    let _ = pub_shutdown.send(true);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                match self.done.recv_timeout(remaining) {
                    Ok(()) => {
                        if let Some(handle) = self.worker.take() {
                            let _ = handle.join();
                        }
                    }
                    Err(std_mpsc::RecvTimeoutError::Timeout) => {
                        tracing::warn!(
                            "KV event publisher thread did not stop before shutdown timeout"
                        );
                    }
                    Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                        tracing::warn!(
                            "KV event publisher thread exited unexpectedly before shutdown"
                        );
                        if let Some(handle) = self.worker.take() {
                            let _ = handle.join();
                        }
                    }
                }
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                tracing::warn!("KV event publisher thread exited unexpectedly before shutdown");
                if let Some(handle) = self.worker.take() {
                    let _ = handle.join();
                }
            }
        }
        if let Some(mut replay) = self.replay.take() {
            let done = match replay.done.try_recv() {
                Ok(()) => Ok(()),
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    Err(std_mpsc::RecvTimeoutError::Disconnected)
                }
                Err(std_mpsc::TryRecvError::Empty) => {
                    let wait = deadline
                        .saturating_duration_since(Instant::now())
                        .max(REPLAY_JOIN_MIN_GRACE);
                    replay.done.recv_timeout(wait)
                }
            };
            match done {
                Ok(()) => {
                    if let Some(handle) = replay.handle.take() {
                        let _ = handle.join();
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    tracing::warn!("KV event replay thread did not stop before shutdown timeout");
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    tracing::warn!("KV event replay thread exited unexpectedly before shutdown");
                    if let Some(handle) = replay.handle.take() {
                        let _ = handle.join();
                    }
                }
            }
        }
    }
}

struct PublisherState {
    publisher: PubSocket,
    replay_ring: Option<Arc<Mutex<ReplayRing>>>,
    topic: Bytes,
    dp_rank: i64,
    next_seq: u64,
    coalesce_max_blocks: usize,
    scratch: CoalesceScratch,
}

impl PublisherState {
    async fn run(
        mut self,
        mut batches: tokio::sync::mpsc::Receiver<PendingBatch<Publication>>,
        mut shutdown: tokio::sync::watch::Receiver<bool>,
    ) {
        loop {
            let next = tokio::select! {
                biased;
                () = wait_shutdown(&mut shutdown) => break,
                next = batches.recv() => next,
            };
            let Some(PendingBatch { payload, lease }) = next else {
                break;
            };
            let Publication { timestamp, events } = payload;
            let encoded = {
                let _span = profile::span("KvEvents::encode");
                encode_coalesced_batch_with_scratch(
                    timestamp,
                    &events,
                    self.dp_rank,
                    self.coalesce_max_blocks,
                    &mut self.scratch,
                )
            };
            {
                let _span = profile::span("KvEvents::releaseBatch");
                drop(events);
            }
            let flow = {
                let _span = profile::span("KvEvents::send");
                self.send(encoded, &mut shutdown).await
            };
            lease.complete();
            if flow.is_break() {
                break;
            }
        }
    }

    async fn send(
        &mut self,
        mut payload: Vec<u8>,
        shutdown: &mut tokio::sync::watch::Receiver<bool>,
    ) -> ControlFlow<()> {
        let seq = self.next_seq;
        self.next_seq += 1;
        if self.replay_ring.is_some() {
            compact_for_replay(&mut payload);
        }
        let payload = Bytes::from(payload);
        let mut message = ZmqMessage::from(self.topic.clone());
        message.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
        if let Some(replay_ring) = &self.replay_ring {
            // Commit to the replay ring before publishing on PUB so a fast
            // subscriber observing `seq` while PUB is still flushing to slower
            // peers can never race ahead of the replay buffer.
            replay_ring.lock().push(seq, payload.clone());
        }
        message.push_back(payload);
        tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => {
                tracing::warn!("cancelling in-flight KV event PUB send for shutdown");
                ControlFlow::Break(())
            }
            result = self.publisher.send(message) => {
                if let Err(error) = result {
                    tracing::warn!(%error, "publishing a KV event batch failed");
                }
                ControlFlow::Continue(())
            }
        }
    }
}

async fn wait_shutdown(shutdown: &mut tokio::sync::watch::Receiver<bool>) {
    if *shutdown.borrow() {
        return;
    }
    while shutdown.changed().await.is_ok() {
        if *shutdown.borrow() {
            return;
        }
    }
}

fn replay_recv_error_backoff(consecutive_errors: u32) -> Duration {
    let shift = consecutive_errors.saturating_sub(1).min(16);
    REPLAY_RECV_ERROR_BACKOFF_INITIAL
        .saturating_mul(1u32 << shift)
        .min(REPLAY_RECV_ERROR_BACKOFF_MAX)
}

async fn wait_replay_recv_backoff(
    delay: Duration,
    shutdown: &mut tokio::sync::watch::Receiver<bool>,
) -> ControlFlow<()> {
    tokio::select! {
        biased;
        () = wait_shutdown(shutdown) => ControlFlow::Break(()),
        () = tokio::time::sleep(delay) => ControlFlow::Continue(()),
    }
}

/// Serves replay requests sequentially on an unsplit `RouterSocket` inside its
/// own single-threaded runtime. Keeping `recv()` and `send()` strictly
/// sequential avoids `zeromq 0.6`'s `RouterSendHalf::send` / `peer_disconnected`
/// lock inversion on disconnect during backpressure while keeping queued valid
/// requests in ZMQ's receive buffer instead of dropping them.
async fn run_replay(
    mut router: RouterSocket,
    replay_ring: Arc<Mutex<ReplayRing>>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) {
    let mut consecutive_errors: u32 = 0;
    loop {
        let request = tokio::select! {
            biased;
            () = wait_shutdown(&mut shutdown) => break,
            request = router.recv() => request,
        };
        match request {
            Ok(request) => {
                consecutive_errors = 0;
                if handle_replay(
                    &mut router,
                    &replay_ring,
                    request,
                    &mut shutdown,
                    REPLAY_SEND_TIMEOUT,
                    REPLAY_REQUEST_TIMEOUT,
                )
                .await
                .is_break()
                {
                    break;
                }
            }
            Err(error) => {
                consecutive_errors = consecutive_errors.saturating_add(1);
                let backoff = replay_recv_error_backoff(consecutive_errors);
                tracing::warn!(
                    %error,
                    consecutive_errors,
                    backoff_ms = backoff.as_millis() as u64,
                    "KV event replay socket failed"
                );
                if wait_replay_recv_backoff(backoff, &mut shutdown)
                    .await
                    .is_break()
                {
                    break;
                }
            }
        }
    }
}

/// Drops a replay peer from `zeromq 0.6.0`'s router backend after a timed-out
/// or failed `RouterSocket::send` (whose future has already been dropped).
/// Cancelling `send` leaves any unflushed partial frame bytes in the peer's
/// `asynchronous_codec::FramedWrite` write buffer; tearing down the peer closes
/// its socket so a retrying client reconnects on a clean stream instead of
/// receiving stale bytes ahead of its retry's replies.
fn disconnect_replay_peer(router: &RouterSocket, client: &Bytes) {
    if client.is_empty() {
        return;
    }
    if let Ok(peer_id) = zeromq::util::PeerIdentity::try_from(client.clone()) {
        router.backend().peer_disconnected(&peer_id);
    }
}

async fn handle_replay(
    router: &mut RouterSocket,
    replay_ring: &Mutex<ReplayRing>,
    request: ZmqMessage,
    shutdown: &mut tokio::sync::watch::Receiver<bool>,
    send_timeout: Duration,
    request_timeout: Duration,
) -> ControlFlow<()> {
    let frames = request.into_vec();
    let [client, _, start] = frames.as_slice() else {
        tracing::warn!(frames = frames.len(), "invalid KV event replay request");
        return ControlFlow::Continue(());
    };
    let mut start_seq = [0u8; 8];
    let tail = start.len().min(8);
    start_seq[8 - tail..].copy_from_slice(&start[start.len() - tail..]);
    let start_seq = u64::from_be_bytes(start_seq);
    let client = client.clone();
    let snapshot = replay_ring.lock().snapshot_from(start_seq);
    let request_deadline = tokio::time::Instant::now() + request_timeout;

    let reply = |seq: Bytes, payload: Bytes| {
        let mut message = ZmqMessage::from(client.clone());
        message.push_back(Bytes::new());
        message.push_back(seq);
        message.push_back(payload);
        message
    };

    for (seq, payload) in snapshot {
        let remaining = request_deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            tracing::warn!("KV event replay request exceeded total duration budget");
            disconnect_replay_peer(router, &client);
            return ControlFlow::Continue(());
        }
        let frame_timeout = send_timeout.min(remaining);
        let message = reply(Bytes::copy_from_slice(&seq.to_be_bytes()), payload);
        let send_res = tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => return ControlFlow::Break(()),
            res = tokio::time::timeout(frame_timeout, router.send(message)) => res,
        };
        match send_res {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::warn!(%error, "replaying KV event batches failed");
                disconnect_replay_peer(router, &client);
                return ControlFlow::Continue(());
            }
            Err(_) => {
                tracing::warn!("replaying KV event batches timed out");
                disconnect_replay_peer(router, &client);
                return ControlFlow::Continue(());
            }
        }
    }

    let remaining = request_deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        tracing::warn!("KV event replay request exceeded total duration budget before end marker");
        disconnect_replay_peer(router, &client);
        return ControlFlow::Continue(());
    }
    let end_timeout = send_timeout.min(remaining);
    let end_msg = reply(Bytes::copy_from_slice(&END_SEQ), Bytes::new());
    tokio::select! {
        biased;
        () = wait_shutdown(shutdown) => return ControlFlow::Break(()),
        res = tokio::time::timeout(end_timeout, router.send(end_msg)) => {
            match res {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    tracing::warn!(%error, "sending KV event replay end marker failed");
                    disconnect_replay_peer(router, &client);
                }
                Err(_) => {
                    tracing::warn!("sending KV event replay end marker timed out");
                    disconnect_replay_peer(router, &client);
                }
            }
        }
    }
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dp_rank_moves_the_tcp_port() {
        assert_eq!(
            offset_endpoint_port("tcp://*:5557", 0).unwrap(),
            "tcp://*:5557"
        );
        assert_eq!(
            offset_endpoint_port("tcp://*:5557", 2).unwrap(),
            "tcp://*:5559"
        );
        assert!(offset_endpoint_port("ipc:///tmp/x", 1).is_err());
    }

    #[test]
    fn each_medium_encodes_as_routers_name_it() {
        use ts_scheduler::KvEventView;
        let removal = |medium| {
            let batch = KvEventBatch::from_events(&[KvEventView {
                stored: false,
                block_hashes: vec![7],
                medium,
                ..Default::default()
            }]);
            encode_batch(1.0, &batch, 0)
        };
        let contains =
            |bytes: &[u8], text: &[u8]| bytes.windows(text.len()).any(|window| window == text);
        assert!(!contains(&removal(0), b"CPU_PINNED") && !contains(&removal(0), b"DISK"));
        assert!(contains(&removal(1), MEDIUM_HOST.as_bytes()));
        assert!(contains(&removal(2), MEDIUM_DISK.as_bytes()));
    }

    #[test]
    fn a_full_queue_blocks_until_capacity_returns_and_preserves_owned_batches() {
        use std::sync::mpsc::TryRecvError;
        use ts_scheduler::KvEventView;
        let batch = |hash| {
            KvEventBatch::from_events(&[KvEventView {
                stored: false,
                block_hashes: vec![hash],
                medium: 0,
                ..Default::default()
            }])
        };
        let (queue, mut receiver) = tokio::sync::mpsc::channel(1);
        let (done_tx, done) = std_mpsc::channel();
        let publisher = KvEventPublisher {
            queue: Some(queue),
            pub_shutdown: None,
            progress: KvEventProgress::default(),
            done,
            worker: None,
            replay: None,
        };
        let progress = publisher.progress();
        publisher.publish(batch(11));
        let (returned_tx, returned_rx) = std_mpsc::channel();
        let sender = thread::spawn(move || {
            publisher.publish(batch(29));
            returned_tx.send(()).unwrap();
            publisher
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while progress.snapshot().pending_batches != 2 {
            assert!(
                Instant::now() < deadline,
                "second publication never entered the queue"
            );
            thread::yield_now();
        }
        assert_eq!(returned_rx.try_recv(), Err(TryRecvError::Empty));
        let first = receiver.blocking_recv().unwrap();
        assert_eq!(
            first.payload.events.iter().next().unwrap().block_hashes,
            [11]
        );
        returned_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let second = receiver.blocking_recv().unwrap();
        assert_eq!(
            second.payload.events.iter().next().unwrap().block_hashes,
            [29]
        );
        drop(first);
        drop(second);
        assert_eq!(progress.snapshot().pending_batches, 0);
        assert_eq!(progress.snapshot().peak_pending_batches, 2);
        done_tx.send(()).unwrap();
        drop(sender.join().unwrap());
    }

    #[test]
    fn coalesces_long_linear_chains_into_bounded_chunks() {
        use ts_scheduler::KvEventView;
        let mut views = Vec::new();
        for i in 1..=300u64 {
            views.push(KvEventView {
                stored: true,
                block_hashes: vec![i],
                has_parent: i > 1,
                parent_block_hash: i.saturating_sub(1),
                token_ids: vec![(i * 2) as i32, (i * 2 + 1) as i32],
                block_size: 2,
                medium: 0,
                ..Default::default()
            });
        }
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);
        assert_eq!(coalesced.len(), 3);
        let lens: Vec<usize> = coalesced
            .iter()
            .map(|e| match e {
                WireEvent::Stored { hashes, .. } => hashes.len(),
                WireEvent::Removed { .. } => panic!("expected stored"),
            })
            .collect();
        assert_eq!(lens, [128, 128, 44]);
        let parents: Vec<Option<u64>> = coalesced
            .iter()
            .map(|e| match e {
                WireEvent::Stored { parent, .. } => *parent,
                WireEvent::Removed { .. } => unreachable!(),
            })
            .collect();
        assert_eq!(parents, [None, Some(128), Some(256)]);

        // max_blocks = 0 or 1 disables coalescing safely and matches encode_batch byte-for-byte.
        assert_eq!(coalesce_wire_events(&raw, 0).len(), 300);
        assert_eq!(
            encode_coalesced_batch(1.5, &batch, 0, 0),
            encode_batch(1.5, &batch, 0)
        );
        assert_eq!(
            encode_coalesced_batch(1.5, &batch, 0, 1),
            encode_batch(1.5, &batch, 0)
        );
    }

    #[test]
    fn coalesces_depth_interleaved_multi_request_and_multi_tier_events() {
        use ts_scheduler::KvEventView;
        let store = |h, parent: Option<u64>, medium| KvEventView {
            stored: true,
            block_hashes: vec![h],
            has_parent: parent.is_some(),
            parent_block_hash: parent.unwrap_or(0),
            token_ids: vec![h as i32, (h + 1000) as i32],
            block_size: 2,
            medium,
            ..Default::default()
        };
        let remove = |h, medium| KvEventView {
            stored: false,
            block_hashes: vec![h],
            medium,
            ..Default::default()
        };
        // Mimics KvEventPrefixView::ApplyMutations output:
        // Removed sorted (depth DESC, medium DESC), then Stored sorted (depth ASC, medium ASC)
        // across two concurrent chains (10->11->12 and 20->21) plus a branch (11->32).
        let views = vec![
            remove(92, 2),
            remove(92, 1),
            remove(91, 2),
            remove(91, 1),
            remove(90, 0),
            store(10, None, 0),
            store(10, None, 1),
            store(20, None, 0),
            store(11, Some(10), 0),
            store(11, Some(10), 1),
            store(21, Some(20), 0),
            store(12, Some(11), 0),
            store(12, Some(11), 2),
            store(32, Some(11), 0),
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        // Expect 3 per-medium coalesced Removed events in fixed Disk -> Host -> Device order
        // (preserving exact leaf-first depth ordering within each medium:
        //   Disk:   [92, 91],
        //   Host:   [92, 91],
        //   Device: [90])
        // + 5 Stored chains in first-event native order:
        //   Device: [10,11,12] (parent=None),
        //   Host:   [10,11] (parent=None),
        //   Device: [20,21] (parent=None),
        //   Disk:   [12] (parent=11),
        //   Device: [32] (parent=11).
        assert_eq!(coalesced.len(), 8);
        assert!(matches!(
            &coalesced[0],
            WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[92, 91]
        ));
        assert!(matches!(
            &coalesced[1],
            WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[92, 91]
        ));
        assert!(matches!(
            &coalesced[2],
            WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes == &[90]
        ));
        match &coalesced[3] {
            WireEvent::Stored {
                medium,
                parent,
                hashes,
                total_tokens,
                ..
            } => {
                assert_eq!(*medium, KvEventMedium::Device);
                assert_eq!(*parent, None);
                assert_eq!(hashes, &[10, 11, 12]);
                assert_eq!(*total_tokens, 6);
            }
            _ => panic!("expected Device chain 1"),
        }
        match &coalesced[4] {
            WireEvent::Stored {
                medium,
                parent,
                hashes,
                ..
            } => {
                assert_eq!(*medium, KvEventMedium::Host);
                assert_eq!(*parent, None);
                assert_eq!(hashes, &[10, 11]);
            }
            _ => panic!("expected Host chain"),
        }
        match &coalesced[5] {
            WireEvent::Stored {
                medium,
                parent,
                hashes,
                ..
            } => {
                assert_eq!(*medium, KvEventMedium::Device);
                assert_eq!(*parent, None);
                assert_eq!(hashes, &[20, 21]);
            }
            _ => panic!("expected Device chain 2"),
        }
        match &coalesced[6] {
            WireEvent::Stored {
                medium,
                parent,
                hashes,
                ..
            } => {
                assert_eq!(*medium, KvEventMedium::Disk);
                assert_eq!(*parent, Some(11));
                assert_eq!(hashes, &[12]);
            }
            _ => panic!("expected Disk continuation"),
        }
        match &coalesced[7] {
            WireEvent::Stored {
                medium,
                parent,
                hashes,
                ..
            } => {
                assert_eq!(*medium, KvEventMedium::Device);
                assert_eq!(*parent, Some(11));
                assert_eq!(hashes, &[32]);
            }
            _ => panic!("expected Device branch after parent chain"),
        }
    }

    #[test]
    fn coalesces_interleaved_three_tier_removed_evictions_by_medium() {
        use ts_scheduler::KvEventView;
        let remove = |h, medium| KvEventView {
            stored: false,
            block_hashes: vec![h],
            medium,
            ..Default::default()
        };
        // 256 depths interleaved across Disk(2), Host(1), Device(0) in (depth DESC, medium DESC)
        // order: 768 raw single-block Removed events -> must collapse 128x into 6 wire events.
        let mut views = Vec::with_capacity(256 * 3);
        for depth in (0u64..256).rev() {
            views.push(remove(10_000 + depth, 2));
            views.push(remove(20_000 + depth, 1));
            views.push(remove(30_000 + depth, 0));
        }
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        assert_eq!(coalesced.len(), 6);
        let expected_disk_0: Vec<u64> = (128u64..256).rev().map(|d| 10_000 + d).collect();
        let expected_disk_1: Vec<u64> = (0u64..128).rev().map(|d| 10_000 + d).collect();
        let expected_host_0: Vec<u64> = (128u64..256).rev().map(|d| 20_000 + d).collect();
        let expected_host_1: Vec<u64> = (0u64..128).rev().map(|d| 20_000 + d).collect();
        let expected_dev_0: Vec<u64> = (128u64..256).rev().map(|d| 30_000 + d).collect();
        let expected_dev_1: Vec<u64> = (0u64..128).rev().map(|d| 30_000 + d).collect();

        assert!(
            matches!(&coalesced[0], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &expected_disk_0)
        );
        assert!(
            matches!(&coalesced[1], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &expected_disk_1)
        );
        assert!(
            matches!(&coalesced[2], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &expected_host_0)
        );
        assert!(
            matches!(&coalesced[3], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &expected_host_1)
        );
        assert!(
            matches!(&coalesced[4], WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes == &expected_dev_0)
        );
        assert!(
            matches!(&coalesced[5], WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes == &expected_dev_1)
        );

        // max_blocks = 0 or 1 disables coalescing and preserves exact raw order/bytes.
        let uncoalesced_0 = coalesce_wire_events(&raw, 0);
        let uncoalesced_1 = coalesce_wire_events(&raw, 1);
        assert_eq!(uncoalesced_0.len(), 768);
        assert_eq!(uncoalesced_1.len(), 768);
        assert!(matches!(
            &uncoalesced_0[0],
            WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[10_255]
        ));
        assert!(matches!(
            &uncoalesced_0[1],
            WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[20_255]
        ));
        assert!(matches!(
            &uncoalesced_0[2],
            WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes == &[30_255]
        ));
        assert_eq!(
            encode_coalesced_batch(1.5, &batch, 0, 0),
            encode_batch(1.5, &batch, 0)
        );
        assert_eq!(
            encode_coalesced_batch(1.5, &batch, 0, 1),
            encode_batch(1.5, &batch, 0)
        );
    }

    #[test]
    fn removed_per_medium_coalescing_never_crosses_stored_phase_boundary() {
        use ts_scheduler::KvEventView;
        let remove = |h, medium| KvEventView {
            stored: false,
            block_hashes: vec![h],
            medium,
            ..Default::default()
        };
        let store = |h, medium| KvEventView {
            stored: true,
            block_hashes: vec![h],
            token_ids: vec![h as i32, (h + 1) as i32],
            block_size: 2,
            medium,
            ..Default::default()
        };
        let views = vec![
            remove(102, 2),
            remove(102, 1),
            remove(101, 2),
            store(200, 1),
            remove(100, 2),
            remove(100, 1),
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        assert_eq!(coalesced.len(), 5);
        assert!(
            matches!(&coalesced[0], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[102, 101])
        );
        assert!(
            matches!(&coalesced[1], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[102])
        );
        assert!(
            matches!(&coalesced[2], WireEvent::Stored { medium: KvEventMedium::Host, hashes, .. } if hashes == &[200])
        );
        assert!(
            matches!(&coalesced[3], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[100])
        );
        assert!(
            matches!(&coalesced[4], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[100])
        );
    }

    #[test]
    fn empty_removed_event_flushes_earlier_removals_without_reordering() {
        use ts_scheduler::KvEventView;
        let remove_many = |hashes: Vec<u64>, medium| KvEventView {
            stored: false,
            block_hashes: hashes,
            medium,
            ..Default::default()
        };
        let views = vec![
            // Leading empty Removed: nothing buffered yet, emitted in place.
            remove_many(Vec::new(), 1),
            remove_many(vec![103], 2),
            remove_many(vec![203], 1),
            remove_many(vec![102], 2),
            // Back-to-back middle empty Removed events: flush prior buffered removals once,
            // then emit both empty barriers in order.
            remove_many(Vec::new(), 0),
            remove_many(Vec::new(), 2),
            remove_many(vec![101], 2),
            remove_many(vec![201], 1),
            remove_many(vec![100], 2),
            // Trailing empty Removed: flush prior buffered removals before final empty event.
            remove_many(Vec::new(), 0),
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        assert_eq!(coalesced.len(), 8);
        assert!(
            matches!(&coalesced[0], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes.is_empty())
        );
        assert!(
            matches!(&coalesced[1], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[103, 102])
        );
        assert!(
            matches!(&coalesced[2], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[203])
        );
        assert!(
            matches!(&coalesced[3], WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes.is_empty())
        );
        assert!(
            matches!(&coalesced[4], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes.is_empty())
        );
        assert!(
            matches!(&coalesced[5], WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[101, 100])
        );
        assert!(
            matches!(&coalesced[6], WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[201])
        );
        assert!(
            matches!(&coalesced[7], WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes.is_empty())
        );

        let mut scratch = CoalesceScratch::default();
        assert_eq!(
            encode_coalesced_batch_with_scratch(2.0, &batch, 0, 128, &mut scratch),
            encode_coalesced_batch(2.0, &batch, 0, 128)
        );
    }

    #[test]
    fn preserves_multi_tier_stored_parent_first_and_per_medium_removed_ordering() {
        use ts_scheduler::KvEventView;
        let store = |h, parent: Option<u64>, medium| KvEventView {
            stored: true,
            block_hashes: vec![h],
            has_parent: parent.is_some(),
            parent_block_hash: parent.unwrap_or(0),
            token_ids: vec![h as i32, (h + 1000) as i32],
            block_size: 2,
            medium,
            ..Default::default()
        };
        let remove = |h, medium| KvEventView {
            stored: false,
            block_hashes: vec![h],
            medium,
            ..Default::default()
        };

        // Regression test for multi-tier ordering invariants:
        // 1) Removed (fixed Disk -> Host -> Device order, per-medium leaf-first):
        //    Even when a deeper unrelated Device branch (999, depth=10) appears first
        //    ahead of Disk child (202, depth=7), Host child (201, depth=6), and their
        //    Device parent (200, depth=5), fixed Disk -> Host -> Device emission
        //    guarantees lower-tier children precede Device parent 200 while preserving
        //    Device's own leaf-first order [999, 200].
        // 2) Stored (cross-medium parent-first): Device grandparent G(100) -> Disk-only
        //    parent P(101, parent=100) -> Host-only children C1(102, parent=101) ->
        //    C2(103, parent=102). P(Disk) MUST precede [C1, C2](Host) while C1->C2 merges.
        let views = vec![
            remove(999, 0),
            remove(202, 2),
            remove(201, 1),
            remove(200, 0),
            store(100, None, 0),
            store(101, Some(100), 2),
            store(102, Some(101), 1),
            store(103, Some(102), 1),
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        assert_eq!(coalesced.len(), 6);
        assert!(matches!(
            &coalesced[0],
            WireEvent::Removed { medium: KvEventMedium::Disk, hashes, .. } if hashes == &[202]
        ));
        assert!(matches!(
            &coalesced[1],
            WireEvent::Removed { medium: KvEventMedium::Host, hashes, .. } if hashes == &[201]
        ));
        assert!(matches!(
            &coalesced[2],
            WireEvent::Removed { medium: KvEventMedium::Device, hashes, .. } if hashes == &[999, 200]
        ));
        assert!(matches!(
            &coalesced[3],
            WireEvent::Stored { medium: KvEventMedium::Device, parent: None, hashes, .. }
                if hashes == &[100]
        ));
        assert!(matches!(
            &coalesced[4],
            WireEvent::Stored { medium: KvEventMedium::Disk, parent: Some(100), hashes, .. }
                if hashes == &[101]
        ));
        assert!(matches!(
            &coalesced[5],
            WireEvent::Stored { medium: KvEventMedium::Host, parent: Some(101), hashes, .. }
                if hashes == &[102, 103]
        ));

        // Verify sequential consumer invariant: every stored event's parent is already known.
        let mut known = HashSet::new();
        for ev in &coalesced {
            if let WireEvent::Stored { parent, hashes, .. } = ev {
                if let Some(p) = parent {
                    assert!(
                        known.contains(p),
                        "parent {p} must be stored before child {:?}",
                        hashes
                    );
                }
                known.extend(hashes.iter().copied());
            }
        }
    }

    #[test]
    fn never_merges_short_tails_duplicate_hashes_or_across_phases() {
        use ts_scheduler::KvEventView;
        let views = vec![
            KvEventView {
                stored: true,
                block_hashes: vec![1],
                token_ids: vec![10, 11],
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
            // Short tail (1 token vs block_size=2): must stay standalone.
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![12],
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
            // Phase boundary: Remove after Store must NOT be hoisted before Store.
            KvEventView {
                stored: false,
                block_hashes: vec![2],
                medium: 0,
                ..Default::default()
            },
            // Self-referencing / duplicate hash chain must not merge into itself.
            KvEventView {
                stored: true,
                block_hashes: vec![5],
                token_ids: vec![50, 51],
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
            KvEventView {
                stored: true,
                block_hashes: vec![5],
                has_parent: true,
                parent_block_hash: 5,
                token_ids: vec![50, 51],
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);
        assert_eq!(coalesced.len(), 5);
        assert!(matches!(coalesced[0], WireEvent::Stored { ref hashes, .. } if hashes == &[1]));
        assert!(
            matches!(coalesced[1], WireEvent::Stored { ref hashes, total_tokens: 1, .. } if hashes == &[2])
        );
        assert!(matches!(coalesced[2], WireEvent::Removed { ref hashes, .. } if hashes == &[2]));
        assert!(matches!(coalesced[3], WireEvent::Stored { ref hashes, .. } if hashes == &[5]));
        assert!(matches!(coalesced[4], WireEvent::Stored { ref hashes, .. } if hashes == &[5]));
    }

    #[test]
    fn kv_event_coalesce_env_parser_validates_bounds_and_zero_disable() {
        assert_eq!(parse_kv_event_coalesce_max_blocks_value("0").unwrap(), 1);
        assert_eq!(parse_kv_event_coalesce_max_blocks_value("1").unwrap(), 1);
        assert_eq!(
            parse_kv_event_coalesce_max_blocks_value("128").unwrap(),
            128
        );
        assert_eq!(
            parse_kv_event_coalesce_max_blocks_value("1024").unwrap(),
            1024
        );
        assert!(parse_kv_event_coalesce_max_blocks_value("").is_err());
        assert!(parse_kv_event_coalesce_max_blocks_value("abc").is_err());
        assert!(parse_kv_event_coalesce_max_blocks_value("-1").is_err());
        assert!(parse_kv_event_coalesce_max_blocks_value("1025").is_err());
    }

    #[test]
    fn send_skips_replay_buffer_retention_when_replay_is_disabled() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let (_shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
            let mut state = PublisherState {
                publisher: PubSocket::new(),
                replay_ring: None,
                topic: Bytes::from_static(b"kv"),
                dp_rank: 0,
                next_seq: 0,
                coalesce_max_blocks: DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
                scratch: CoalesceScratch::default(),
            };
            for i in 0..16u8 {
                assert!(state
                    .send(vec![i; 1024], &mut shutdown_rx)
                    .await
                    .is_continue());
            }
            assert_eq!(state.next_seq, 16);
            assert!(
                state.replay_ring.is_none(),
                "replay buffer must stay disabled when replay_endpoint is None"
            );

            // With a replay ring present, it retains up to max_steps.
            let ring = Arc::new(Mutex::new(ReplayRing::new(4)));
            state.replay_ring = Some(Arc::clone(&ring));
            for i in 0..10u8 {
                assert!(state
                    .send(vec![i; 64], &mut shutdown_rx)
                    .await
                    .is_continue());
            }
            let guard = ring.lock();
            assert_eq!(guard.entries.len(), 4);
            let seqs: Vec<u64> = guard.entries.iter().map(|(seq, _)| *seq).collect();
            assert_eq!(seqs, [22, 23, 24, 25]);
        });
    }

    #[test]
    fn reused_coalesce_scratch_matches_fresh_encoding_across_mixed_batches() {
        use ts_scheduler::KvEventView;
        let long_chain: Vec<KvEventView> = (1..=40u64)
            .map(|i| KvEventView {
                stored: true,
                block_hashes: vec![i],
                has_parent: i > 1,
                parent_block_hash: i.saturating_sub(1),
                token_ids: vec![(i * 4) as i32, (i * 4 + 1) as i32],
                block_size: 2,
                medium: 0,
                ..Default::default()
            })
            .collect();
        let mixed: Vec<KvEventView> = vec![
            KvEventView {
                stored: false,
                block_hashes: vec![100, 101],
                medium: 1,
                ..Default::default()
            },
            KvEventView {
                stored: false,
                block_hashes: vec![102],
                medium: 1,
                ..Default::default()
            },
            KvEventView {
                stored: true,
                block_hashes: vec![200],
                token_ids: vec![300, 301],
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
            KvEventView {
                stored: true,
                block_hashes: vec![201],
                has_parent: true,
                parent_block_hash: 200,
                token_ids: vec![302], // short tail: must not merge
                block_size: 2,
                medium: 0,
                ..Default::default()
            },
        ];
        let mut multi_phase_interleaved: Vec<KvEventView> = Vec::new();
        for d in (0u64..25).rev() {
            multi_phase_interleaved.push(KvEventView {
                stored: false,
                block_hashes: vec![10_000 + d],
                medium: 2,
                ..Default::default()
            });
            multi_phase_interleaved.push(KvEventView {
                stored: false,
                block_hashes: vec![20_000 + d],
                medium: 1,
                ..Default::default()
            });
        }
        multi_phase_interleaved.push(KvEventView {
            stored: true,
            block_hashes: vec![500],
            token_ids: vec![500, 501],
            block_size: 2,
            medium: 0,
            ..Default::default()
        });
        for d in (0u64..25).rev() {
            multi_phase_interleaved.push(KvEventView {
                stored: false,
                block_hashes: vec![30_000 + d],
                medium: 1,
                ..Default::default()
            });
            multi_phase_interleaved.push(KvEventView {
                stored: false,
                block_hashes: vec![40_000 + d],
                medium: 2,
                ..Default::default()
            });
        }
        let batches = [
            KvEventBatch::from_events(&long_chain),
            KvEventBatch::from_events(&mixed),
            KvEventBatch::from_events(&multi_phase_interleaved),
            KvEventBatch::from_events(&long_chain),
            KvEventBatch::from_events(&multi_phase_interleaved),
        ];
        let mut scratch = CoalesceScratch::default();
        for (step, batch) in batches.iter().enumerate() {
            let reused =
                encode_coalesced_batch_with_scratch(step as f64, batch, 1, 20, &mut scratch);
            let fresh = encode_coalesced_batch(step as f64, batch, 1, 20);
            assert_eq!(reused, fresh, "reused scratch diverged at step {step}");
        }
        // Long chain promoted one seen set and reused it rather than growing unboundedly.
        assert!(
            scratch.seen_pool.len() <= 2,
            "expected pooled seen sets to be reused, got {}",
            scratch.seen_pool.len()
        );
    }

    #[test]
    fn alloc_seen_set_reserves_requested_capacity_after_clear() {
        let mut scratch = CoalesceScratch::default();
        let idx = scratch.alloc_seen_set(4);
        assert!(scratch.seen_pool[idx as usize].capacity() >= 4);
        scratch.seen_free.push(idx);

        // Request a slightly larger capacity than current capacity; reserving
        // `capacity` after `clear()` must grow to at least `requested`.
        let prev_cap = scratch.seen_pool[idx as usize].capacity();
        let requested = prev_cap + 1;
        let reused_idx = scratch.alloc_seen_set(requested);
        assert_eq!(reused_idx, idx);
        assert!(
            scratch.seen_pool[reused_idx as usize].capacity() >= requested,
            "seen_free branch under-reserved: cap={} < requested={requested}",
            scratch.seen_pool[reused_idx as usize].capacity()
        );

        // Same check for the reset-pool (`seen_used` reuse) branch.
        scratch.reset_seen_pool();
        let prev_cap2 = scratch.seen_pool[0].capacity();
        let requested2 = prev_cap2 + 1;
        let reused_idx2 = scratch.alloc_seen_set(requested2);
        assert_eq!(reused_idx2, 0);
        assert!(
            scratch.seen_pool[0].capacity() >= requested2,
            "seen_pool reuse branch under-reserved: cap={} < requested={requested2}",
            scratch.seen_pool[0].capacity()
        );
    }

    #[test]
    fn publisher_commits_seq_to_replay_ring_before_pub_send_completes() {
        use zeromq::SubSocket;

        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let mut publisher = PubSocket::new();
            publisher
                .bind(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();
            let mut slow_sub = SubSocket::new();
            slow_sub
                .connect(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();
            slow_sub.subscribe("").await.unwrap();

            let ring = Arc::new(Mutex::new(ReplayRing::new(256)));
            let mut state = PublisherState {
                publisher,
                replay_ring: Some(Arc::clone(&ring)),
                topic: Bytes::from_static(b"kv"),
                dp_rank: 0,
                next_seq: 0,
                coalesce_max_blocks: DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
                scratch: CoalesceScratch::default(),
            };

            let (_shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
            // Wait for ZMQ subscription propagation before filling TCP buffers.
            loop {
                assert!(state
                    .send(b"handshake".to_vec(), &mut shutdown_rx)
                    .await
                    .is_continue());
                if tokio::time::timeout(Duration::from_millis(50), slow_sub.recv())
                    .await
                    .is_ok()
                {
                    break;
                }
            }

            // Send large payloads without reading from `slow_sub` until PUB
            // blocks on TCP backpressure. While `state.send()` is still pending,
            // the sequence number MUST already be visible in `replay_ring`.
            let chunk = vec![0xABu8; 256 * 1024];
            let mut observed_pending_in_ring = false;
            for _ in 0..256 {
                let target_seq = state.next_seq;
                let mut send_fut = std::pin::pin!(state.send(chunk.clone(), &mut shutdown_rx));
                tokio::select! {
                    biased;
                    _ = &mut send_fut => {}
                    () = tokio::time::sleep(Duration::from_millis(50)) => {
                        let snapshot = ring.lock().snapshot_from(target_seq);
                        assert_eq!(
                            snapshot.len(),
                            1,
                            "seq {target_seq} must be in replay_ring before PUB send completes"
                        );
                        assert_eq!(snapshot[0].0, target_seq);
                        assert_eq!(snapshot[0].1.len(), chunk.len());
                        observed_pending_in_ring = true;
                        break;
                    }
                }
            }
            assert!(
                observed_pending_in_ring,
                "expected slow_sub TCP buffer to backpressure PUB send"
            );
        });
    }

    #[test]
    fn replay_timeout_disconnects_stalled_peer_without_affecting_healthy_peers() {
        use zeromq::DealerSocket;

        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let mut router = RouterSocket::new();
            router
                .bind(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();

            let mut ring = ReplayRing::new(128);
            let payload = Bytes::from(vec![0xCDu8; 160 * 1024]);
            for seq in 0..120u64 {
                ring.push(seq, payload.clone());
            }
            let ring = Mutex::new(ring);
            let (_shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

            let mut stalled_client = DealerSocket::new();
            stalled_client
                .connect(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();
            let mut req_msg = ZmqMessage::from(Bytes::new());
            req_msg.push_back(Bytes::copy_from_slice(&0u64.to_be_bytes()));
            stalled_client.send(req_msg).await.unwrap();

            let incoming = tokio::time::timeout(Duration::from_secs(2), router.recv())
                .await
                .unwrap()
                .unwrap();
            let stalled_id = incoming.get(0).unwrap().clone();
            let flow = handle_replay(
                &mut router,
                &ring,
                incoming,
                &mut shutdown_rx,
                Duration::from_millis(50),
                Duration::from_secs(5),
            )
            .await;
            assert!(flow.is_continue());

            // The timed-out peer must have been torn down from the router
            // backend so its partial FramedWrite buffer cannot leak into later
            // replies on the same connection.
            let mut probe = ZmqMessage::from(stalled_id);
            probe.push_back(Bytes::new());
            assert!(
                router.send(probe).await.is_err(),
                "timed-out replay peer should be disconnected from router backend"
            );

            // A healthy peer on the same RouterSocket must still receive an
            // uncorrupted replay stream + END_SEQ.
            let mut healthy_client = DealerSocket::new();
            healthy_client
                .connect(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();
            let mut healthy_req = ZmqMessage::from(Bytes::new());
            healthy_req.push_back(Bytes::copy_from_slice(&118u64.to_be_bytes()));
            healthy_client.send(healthy_req).await.unwrap();

            let incoming2 = tokio::time::timeout(Duration::from_secs(2), router.recv())
                .await
                .unwrap()
                .unwrap();
            let server_task = handle_replay(
                &mut router,
                &ring,
                incoming2,
                &mut shutdown_rx,
                Duration::from_secs(5),
                Duration::from_secs(10),
            );
            let client_task = async {
                let mut seqs = Vec::new();
                loop {
                    let frames =
                        tokio::time::timeout(Duration::from_secs(5), healthy_client.recv())
                            .await
                            .unwrap()
                            .unwrap()
                            .into_vec();
                    assert_eq!(frames.len(), 3);
                    let seq = i64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
                    if seq == -1 {
                        return seqs;
                    }
                    assert_eq!(frames[2].len(), payload.len());
                    seqs.push(seq as u64);
                }
            };
            let (flow2, seqs) = tokio::join!(server_task, client_task);
            assert!(flow2.is_continue());
            assert_eq!(seqs, [118, 119]);
        });
    }

    #[test]
    fn single_event_block_removed_respects_max_blocks_chunk_limit() {
        use ts_scheduler::KvEventView;

        let max_blocks = 128usize;
        let all_hashes: Vec<u64> = (1..=(max_blocks as u64 + 1)).collect();
        let batch = KvEventBatch::from_events(&[KvEventView {
            stored: false,
            block_hashes: all_hashes.clone(),
            medium: 1,
            ..Default::default()
        }]);
        let payload = encode_coalesced_batch(1.5, &batch, 0, max_blocks);

        let frames = [Bytes::from(payload)];
        let mut dec = ts_wire::msgpack::Decoder::new(&frames);
        assert_eq!(dec.array_len().unwrap(), 3);
        let _ts = dec.float().unwrap();
        assert_eq!(
            dec.array_len().unwrap(),
            2,
            "129 removed hashes with max_blocks=128 must split into 2 BlockRemoved events"
        );

        let mut decoded_chunks = Vec::new();
        for _ in 0..2 {
            assert_eq!(dec.array_len().unwrap(), 3);
            assert_eq!(dec.str().unwrap(), "BlockRemoved");
            let n = dec.array_len().unwrap();
            let mut hashes = Vec::with_capacity(n);
            for _ in 0..n {
                hashes.push(dec.integer().unwrap().narrow::<u64>("block_hash").unwrap());
            }
            assert_eq!(dec.str().unwrap(), MEDIUM_HOST);
            decoded_chunks.push(hashes);
        }
        assert_eq!(dec.int32().unwrap(), 0);
        dec.finish().unwrap();
        assert_eq!(decoded_chunks[0].len(), 128);
        assert_eq!(decoded_chunks[1].len(), 1);
        assert_eq!(decoded_chunks[0], &all_hashes[..128]);
        assert_eq!(decoded_chunks[1], &all_hashes[128..]);
    }

    #[test]
    fn compact_for_replay_reclaims_material_excess_capacity() {
        let mut over = Vec::with_capacity(16 * 1024);
        over.extend_from_slice(&[7u8; 2048]);
        assert!(over.capacity() >= 16 * 1024);
        compact_for_replay(&mut over);
        assert!(
            over.capacity() <= over.len().saturating_mul(2),
            "expected material excess slack to be compacted, got cap={} len={}",
            over.capacity(),
            over.len()
        );
        assert_eq!(over.len(), 2048);

        // Small buffers below 1024 bytes of slack should not reallocate.
        let mut small = Vec::with_capacity(512);
        small.extend_from_slice(&[3u8; 100]);
        let before = small.capacity();
        compact_for_replay(&mut small);
        assert_eq!(small.capacity(), before);
    }

    #[test]
    fn replay_request_deadline_disconnects_slow_draining_peer() {
        use zeromq::DealerSocket;

        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let mut router = RouterSocket::new();
            router
                .bind(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();

            let mut ring = ReplayRing::new(256);
            let payload = Bytes::from(vec![0xEFu8; 160 * 1024]);
            for seq in 0..160u64 {
                ring.push(seq, payload.clone());
            }
            let ring = Mutex::new(ring);
            let (_shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

            let mut slow_client = DealerSocket::new();
            slow_client
                .connect(&format!("tcp://127.0.0.1:{port}"))
                .await
                .unwrap();
            let mut req_msg = ZmqMessage::from(Bytes::new());
            req_msg.push_back(Bytes::copy_from_slice(&0u64.to_be_bytes()));
            slow_client.send(req_msg).await.unwrap();

            let incoming = tokio::time::timeout(Duration::from_secs(2), router.recv())
                .await
                .unwrap()
                .unwrap();
            let slow_id = incoming.get(0).unwrap().clone();

            // Per-frame timeout is generous (500ms), while total request budget
            // is tight (120ms). Slowly draining one frame every 30ms never trips
            // the per-frame timeout, so the total request deadline must bound it.
            let start = Instant::now();
            let server = handle_replay(
                &mut router,
                &ring,
                incoming,
                &mut shutdown_rx,
                Duration::from_millis(500),
                Duration::from_millis(120),
            );
            let trickle_reader = async {
                for _ in 0..8 {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    let _ =
                        tokio::time::timeout(Duration::from_millis(20), slow_client.recv()).await;
                }
            };
            let (flow, ()) = tokio::join!(server, trickle_reader);
            assert!(flow.is_continue());
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "slow-draining peer exceeded bounded replay request duration"
            );

            let mut probe = ZmqMessage::from(slow_id);
            probe.push_back(Bytes::new());
            assert!(
                router.send(probe).await.is_err(),
                "slow-draining peer exceeding total replay budget must be disconnected"
            );
        });
    }

    #[test]
    fn replay_recv_error_backoff_doubles_and_caps_safely() {
        let schedule: Vec<Duration> = (1..=7).map(replay_recv_error_backoff).collect();
        assert_eq!(
            schedule,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(40),
                Duration::from_millis(80),
                Duration::from_millis(160),
                Duration::from_millis(200),
                Duration::from_millis(200),
            ]
        );
        assert_eq!(
            replay_recv_error_backoff(u32::MAX),
            REPLAY_RECV_ERROR_BACKOFF_MAX
        );
    }

    #[test]
    fn replay_recv_error_backoff_waits_and_exits_immediately_on_shutdown() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

            // Without shutdown, backoff sleeps for the bounded delay and continues.
            let delay = replay_recv_error_backoff(1);
            let start = Instant::now();
            let flow = wait_replay_recv_backoff(delay, &mut shutdown_rx).await;
            assert!(flow.is_continue());
            assert!(
                start.elapsed() >= delay.saturating_sub(Duration::from_millis(2)),
                "expected backoff to wait ~{delay:?}, elapsed {:?}",
                start.elapsed()
            );

            // Shutdown signaled mid-backoff interrupts the sleep immediately.
            let start = Instant::now();
            let waiter = wait_replay_recv_backoff(Duration::from_secs(2), &mut shutdown_rx);
            let trigger = async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                let _ = shutdown_tx.send(true);
            };
            let (flow, ()) = tokio::join!(waiter, trigger);
            assert!(flow.is_break());
            assert!(
                start.elapsed() < Duration::from_millis(500),
                "mid-backoff shutdown took too long: {:?}",
                start.elapsed()
            );

            // Already-signaled shutdown exits immediately without sleeping.
            let start = Instant::now();
            let flow =
                wait_replay_recv_backoff(REPLAY_RECV_ERROR_BACKOFF_MAX, &mut shutdown_rx).await;
            assert!(flow.is_break());
            assert!(
                start.elapsed() < Duration::from_millis(50),
                "already-signaled shutdown must not sleep: {:?}",
                start.elapsed()
            );
        });
    }

    #[test]
    fn coalesces_grouped_hybrid_events_per_medium_and_group_without_cross_group_merges() {
        use ts_scheduler::KvEventView;

        let store_g = |h: u64,
                       parent: Option<u64>,
                       medium: u8,
                       group_idx: u32,
                       spec_kind: u8,
                       sliding_window: u32| KvEventView {
            stored: true,
            block_hashes: vec![h],
            has_parent: parent.is_some(),
            parent_block_hash: parent.unwrap_or(0),
            token_ids: vec![(h * 2) as i32, (h * 2 + 1) as i32],
            block_size: 2,
            medium,
            has_group: true,
            group_idx,
            spec_kind,
            sliding_window,
        };
        let remove_g = |h: u64, medium: u8, group_idx: u32| KvEventView {
            stored: false,
            block_hashes: vec![h],
            medium,
            has_group: true,
            group_idx,
            ..Default::default()
        };

        // Hybrid removals ordered `Mamba (g=2) -> SWA (g=1) -> Full (g=0)` matching
        // `PerGroupKvEventView`, followed by interleaved stores across Full(0),
        // SWA(1, window=64), and Mamba(2).
        let views = vec![
            remove_g(50, 1, 2),
            remove_g(50, 0, 2),
            remove_g(50, 0, 1),
            remove_g(49, 0, 1),
            remove_g(50, 0, 0),
            remove_g(49, 0, 0),
            store_g(1, None, 0, 0, 1, 0),
            store_g(1, None, 0, 1, 3, 64),
            store_g(2, Some(1), 0, 0, 1, 0),
            store_g(2, Some(1), 0, 1, 3, 64),
            store_g(3, Some(2), 0, 0, 1, 0),
            store_g(3, Some(2), 0, 1, 3, 64),
            store_g(3, Some(2), 0, 2, 5, 0),
        ];
        let batch = KvEventBatch::from_events(&views);
        let raw: Vec<_> = batch.iter().collect();
        let coalesced = coalesce_wire_events(&raw, 128);

        // Expect 4 Removed buckets: Host g=2 [50], then Device g=2 [50], g=1 [50,49], g=0 [50,49];
        // then 3 Stored chains: Full g=0 [1,2,3], SWA g=1 [1,2,3] (window=64), Mamba g=2 [3].
        assert_eq!(coalesced.len(), 7);
        assert!(matches!(
            &coalesced[0],
            WireEvent::Removed { medium: KvEventMedium::Host, group_idx: Some(2), hashes }
                if hashes == &[50]
        ));
        assert!(matches!(
            &coalesced[1],
            WireEvent::Removed { medium: KvEventMedium::Device, group_idx: Some(2), hashes }
                if hashes == &[50]
        ));
        assert!(matches!(
            &coalesced[2],
            WireEvent::Removed { medium: KvEventMedium::Device, group_idx: Some(1), hashes }
                if hashes == &[50, 49]
        ));
        assert!(matches!(
            &coalesced[3],
            WireEvent::Removed { medium: KvEventMedium::Device, group_idx: Some(0), hashes }
                if hashes == &[50, 49]
        ));
        assert!(matches!(
            &coalesced[4],
            WireEvent::Stored {
                medium: KvEventMedium::Device,
                group_idx: Some(0),
                spec_kind: KvEventSpecKind::FullAttention,
                sliding_window: None,
                parent: None,
                hashes,
                total_tokens: 6,
            } if hashes == &[1, 2, 3]
        ));
        assert!(matches!(
            &coalesced[5],
            WireEvent::Stored {
                medium: KvEventMedium::Device,
                group_idx: Some(1),
                spec_kind: KvEventSpecKind::SlidingWindow,
                sliding_window: Some(64),
                parent: None,
                hashes,
                total_tokens: 6,
            } if hashes == &[1, 2, 3]
        ));
        assert!(matches!(
            &coalesced[6],
            WireEvent::Stored {
                medium: KvEventMedium::Device,
                group_idx: Some(2),
                spec_kind: KvEventSpecKind::Mamba,
                sliding_window: None,
                parent: Some(2),
                hashes,
                total_tokens: 2,
            } if hashes == &[3]
        ));

        // Reused scratch alternating between grouped and flat batches matches fresh encoding.
        let flat_batch = KvEventBatch::from_events(&[KvEventView {
            stored: false,
            block_hashes: vec![7],
            medium: 0,
            ..Default::default()
        }]);
        let mut scratch = CoalesceScratch::default();
        for step in 0..4usize {
            let b = if step % 2 == 0 { &batch } else { &flat_batch };
            assert_eq!(
                encode_coalesced_batch_with_scratch(step as f64, b, 0, 128, &mut scratch),
                encode_coalesced_batch(step as f64, b, 0, 128)
            );
        }
    }

    #[test]
    fn grouped_coalescer_preserves_cross_group_removed_and_main_before_non_main_stored_order() {
        use ts_scheduler::KvEventView;

        // 1. Removed: NonMain(g=1, Device) emitted before Main(g=0, Host) must NOT be
        //    reordered behind Main(g=0, Host).
        let rm_views = vec![
            KvEventView {
                stored: false,
                block_hashes: vec![10],
                medium: 0, // Device
                has_group: true,
                group_idx: 1,
                ..Default::default()
            },
            KvEventView {
                stored: false,
                block_hashes: vec![10],
                medium: 1, // Host
                has_group: true,
                group_idx: 0,
                ..Default::default()
            },
        ];
        let rm_batch = KvEventBatch::from_events(&rm_views);
        let rm_raw: Vec<_> = rm_batch.iter().collect();
        let rm_wire = coalesce_wire_events(&rm_raw, 128);
        assert_eq!(rm_wire.len(), 2);
        assert!(matches!(
            &rm_wire[0],
            WireEvent::Removed { medium: KvEventMedium::Device, group_idx: Some(1), hashes }
                if hashes == &[10]
        ));
        assert!(matches!(
            &rm_wire[1],
            WireEvent::Removed { medium: KvEventMedium::Host, group_idx: Some(0), hashes }
                if hashes == &[10]
        ));

        // 2. Stored: A already visible in Main from prior round; current round stores
        //    NonMain(A), Main(B), NonMain(B). NonMain(B) must NOT merge onto NonMain(A)
        //    ahead of Main(B).
        let st_views = vec![
            KvEventView {
                stored: true,
                block_hashes: vec![1],
                token_ids: vec![10, 11],
                block_size: 2,
                medium: 0,
                has_group: true,
                group_idx: 1,
                spec_kind: 3, // sliding_window
                sliding_window: 64,
                ..Default::default()
            },
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![12, 13],
                block_size: 2,
                medium: 0,
                has_group: true,
                group_idx: 0,
                spec_kind: 1, // full_attention
                sliding_window: 0,
            },
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![12, 13],
                block_size: 2,
                medium: 0,
                has_group: true,
                group_idx: 1,
                spec_kind: 3, // sliding_window
                sliding_window: 64,
            },
        ];
        let st_batch = KvEventBatch::from_events(&st_views);
        let st_raw: Vec<_> = st_batch.iter().collect();
        let st_wire = coalesce_wire_events(&st_raw, 128);
        assert_eq!(st_wire.len(), 3);
        assert!(matches!(
            &st_wire[0],
            WireEvent::Stored { group_idx: Some(1), hashes, .. } if hashes == &[1]
        ));
        assert!(matches!(
            &st_wire[1],
            WireEvent::Stored { group_idx: Some(0), hashes, .. } if hashes == &[2]
        ));
        assert!(matches!(
            &st_wire[2],
            WireEvent::Stored { group_idx: Some(1), hashes, .. } if hashes == &[2]
        ));

        // 3. Alternating no-main removals `SWA(d2) -> State(d1) -> SWA(d0)` must flush
        //    before returning to SWA so `SWA(d0)` is never hoisted ahead of `State(d1)`.
        let alt_rm_views = vec![
            KvEventView {
                stored: false,
                block_hashes: vec![102],
                medium: 0,
                has_group: true,
                group_idx: 1,
                ..Default::default()
            },
            KvEventView {
                stored: false,
                block_hashes: vec![101],
                medium: 0,
                has_group: true,
                group_idx: 0,
                ..Default::default()
            },
            KvEventView {
                stored: false,
                block_hashes: vec![100],
                medium: 0,
                has_group: true,
                group_idx: 1,
                ..Default::default()
            },
        ];
        let alt_rm_batch = KvEventBatch::from_events(&alt_rm_views);
        let alt_rm_raw: Vec<_> = alt_rm_batch.iter().collect();
        let alt_rm_wire = coalesce_wire_events(&alt_rm_raw, 128);
        assert_eq!(alt_rm_wire.len(), 3);
        assert!(matches!(
            &alt_rm_wire[0],
            WireEvent::Removed { group_idx: Some(1), hashes, .. } if hashes == &[102]
        ));
        assert!(matches!(
            &alt_rm_wire[1],
            WireEvent::Removed { group_idx: Some(0), hashes, .. } if hashes == &[101]
        ));
        assert!(matches!(
            &alt_rm_wire[2],
            WireEvent::Removed { group_idx: Some(1), hashes, .. } if hashes == &[100]
        ));

        // 4. Multi-media Main stores of the same hash:
        //    `Main(h=2, Device) [wire 0] -> NonMain(parent=1, Host) [wire 1]
        //     -> Main(h=2, Host) [wire 2] -> NonMain(h=2, parent=1, Host)`.
        //    Tracking the maximum Main wire index (2) prevents NonMain(h=2, Host)
        //    from merging onto wire 1 ahead of Main(h=2, Host) at wire 2.
        let multi_main_views = vec![
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![20, 21],
                block_size: 2,
                medium: 0, // Device
                has_group: true,
                group_idx: 0,
                spec_kind: 1, // full_attention
                sliding_window: 0,
            },
            KvEventView {
                stored: true,
                block_hashes: vec![1],
                token_ids: vec![10, 11],
                block_size: 2,
                medium: 1, // Host
                has_group: true,
                group_idx: 1,
                spec_kind: 3, // sliding_window
                sliding_window: 64,
                ..Default::default()
            },
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![20, 21],
                block_size: 2,
                medium: 1, // Host
                has_group: true,
                group_idx: 0,
                spec_kind: 1, // full_attention
                sliding_window: 0,
            },
            KvEventView {
                stored: true,
                block_hashes: vec![2],
                has_parent: true,
                parent_block_hash: 1,
                token_ids: vec![20, 21],
                block_size: 2,
                medium: 1, // Host
                has_group: true,
                group_idx: 1,
                spec_kind: 3, // sliding_window
                sliding_window: 64,
            },
        ];
        let mm_batch = KvEventBatch::from_events(&multi_main_views);
        let mm_raw: Vec<_> = mm_batch.iter().collect();
        let mm_wire = coalesce_wire_events(&mm_raw, 128);
        assert_eq!(mm_wire.len(), 4);
        assert!(matches!(
            &mm_wire[0],
            WireEvent::Stored { medium: KvEventMedium::Device, group_idx: Some(0), hashes, .. } if hashes == &[2]
        ));
        assert!(matches!(
            &mm_wire[1],
            WireEvent::Stored { medium: KvEventMedium::Host, group_idx: Some(1), hashes, .. } if hashes == &[1]
        ));
        assert!(matches!(
            &mm_wire[2],
            WireEvent::Stored { medium: KvEventMedium::Host, group_idx: Some(0), hashes, .. } if hashes == &[2]
        ));
        assert!(matches!(
            &mm_wire[3],
            WireEvent::Stored { medium: KvEventMedium::Host, group_idx: Some(1), hashes, .. } if hashes == &[2]
        ));
    }
}
