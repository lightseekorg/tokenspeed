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

//! Completion queries that read pinned host signal words instead of taking
//! the GIL.
//!
//! Each asynchronous device stream the data plane completes (L2 write, L2
//! load, state commit, replay retirement, EPD release, forward results) owns
//! one `int32` word ("lane") in a pinned host array. The forward thread
//! (`HostSignalEmitter` in Python) enqueues a stream-ordered 4-byte
//! device-to-host copy of the lane's next 16-bit sequence number behind the
//! work it submits, and pushes that work's metadata (`op_ids`,
//! `retirement_id`, EPD `slots`, or the forward's sequence) here. The control
//! thread compares the lane word with each queued sequence through an
//! `AtomicU32` acquire load: no GIL and no device event query.
//!
//! One stream writes each lane, so its word only moves forward (modulo 2^16)
//! and the queued entries complete in FIFO order.
//!
//! Whether the three cache lanes (L2 write, L2 load, state commit) are used is
//! decided here, once, when the poller is created (`cache_lanes`): with cache
//! event logging the cache ACKs keep the Python completion queues, whose
//! polls also collect the copies' observations. Python reads the decision
//! from the handle, and a cache op pushed while the lanes are off is refused.
//!
//! The forward results lane, which only the forward stall check reads, is
//! likewise decided once (`forward_lane`): it is on for an engine that may
//! commit forwards through async completion
//! (`ts_control::event_loop::async_complete_eligible`). Elsewhere the forward
//! thread enqueues no stream wait and signal copy behind each forward, which
//! slow short decode steps, and a forward signal recorded anyway is refused.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use pyo3::{exceptions::PyValueError, prelude::*};
use ts_scheduler::{CacheEvent, CacheEventKind};

// Lane indices into the pinned host `int32` array, matching
// `host_signal_emitter.py`: 0 = L2 write, 1 = L2 load, 2 = state commit (the
// cache lanes), 3 = replay retirement, 4 = EPD release, 5 = forward results.
const NUM_CACHE_LANES: usize = 3;
const LANE_REPLAY_RETIRE: usize = 3;
const LANE_EPD_RELEASE: usize = 4;
const LANE_FORWARD_DONE: usize = 5;
const NUM_LANES: usize = 6;
/// Interval without signal progress before probing device streams for async
/// execution faults so a faulted kernel cannot stall the control loop forever.
const DEFAULT_HEALTH_PROBE_INTERVAL_MS: u64 = 2_000;

/// Whether a 16-bit wrapping sequence value `current` has reached `target`.
#[inline]
fn reached_u16(current: u32, target: u32) -> bool {
    (current.wrapping_sub(target) & 0xFFFF) < 0x8000
}

struct PendingCacheOp {
    target_seq: u32,
    immediate: bool,
    kind: CacheEventKind,
    op_ids: Vec<u32>,
}

struct PendingReplay {
    target_seq: u32,
    immediate: bool,
    retirement_id: u64,
}

struct PendingEpd {
    target_seq: u32,
    immediate: bool,
    slots: Vec<usize>,
}

/// Shared state read by the control thread without the GIL and written by the
/// forward thread when it submits asynchronous device work.
pub(crate) struct SignalPoller {
    host_addr: AtomicUsize,
    num_lanes: AtomicUsize,
    active: AtomicBool,
    cache_lanes: bool,
    forward_lane: bool,
    cache_queues: [Mutex<VecDeque<PendingCacheOp>>; NUM_CACHE_LANES],
    replay_queue: Mutex<VecDeque<PendingReplay>>,
    completed_replay: AtomicU64,
    epd_queue: Mutex<VecDeque<PendingEpd>>,
    pending_forward_seq: Mutex<Option<u32>>,
    forward_seqs: Mutex<HashMap<u64, u32>>,
    created_at: Instant,
    lane_progress_ms: [AtomicU64; NUM_LANES],
    last_probe_ms: AtomicU64,
    health_probe_interval_ms: AtomicU64,
}

impl SignalPoller {
    /// A poller with no host buffer yet; `cache_lanes` decides whether the
    /// cache ACKs use their lanes or the Python completion queues, and
    /// `forward_lane` whether each forward signals its completion.
    pub(crate) fn new(cache_lanes: bool, forward_lane: bool) -> Self {
        Self {
            host_addr: AtomicUsize::new(0),
            num_lanes: AtomicUsize::new(0),
            active: AtomicBool::new(false),
            cache_lanes,
            forward_lane,
            cache_queues: [
                Mutex::new(VecDeque::new()),
                Mutex::new(VecDeque::new()),
                Mutex::new(VecDeque::new()),
            ],
            replay_queue: Mutex::new(VecDeque::new()),
            completed_replay: AtomicU64::new(0),
            epd_queue: Mutex::new(VecDeque::new()),
            pending_forward_seq: Mutex::new(None),
            forward_seqs: Mutex::new(HashMap::new()),
            created_at: Instant::now(),
            lane_progress_ms: std::array::from_fn(|_| AtomicU64::new(0)),
            last_probe_ms: AtomicU64::new(0),
            health_probe_interval_ms: AtomicU64::new(DEFAULT_HEALTH_PROBE_INTERVAL_MS),
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        self.created_at.elapsed().as_millis() as u64
    }

    #[inline]
    fn note_lane_progress(&self, lane: usize) {
        self.lane_progress_ms[lane].store(self.now_ms(), Ordering::Relaxed);
    }

    #[inline]
    fn is_lane_stalled(&self, lane: usize, now: u64, interval: u64) -> bool {
        now.saturating_sub(self.lane_progress_ms[lane].load(Ordering::Relaxed)) >= interval
    }

    /// Consume one global health-probe window if `is_stalled` reports a lane
    /// whose pending signal has made no progress for at least
    /// `health_probe_interval_ms`.
    fn take_probe_window(&self, is_stalled: impl FnOnce(u64, u64) -> bool) -> bool {
        let now = self.now_ms();
        let interval = self.health_probe_interval_ms.load(Ordering::Relaxed);
        let last_probe = self.last_probe_ms.load(Ordering::Relaxed);
        if now.saturating_sub(last_probe) < interval {
            return false;
        }
        if !is_stalled(now, interval) {
            return false;
        }
        self.last_probe_ms
            .compare_exchange(last_probe, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }

    pub(crate) fn health_probe_interval(&self) -> Duration {
        Duration::from_millis(self.health_probe_interval_ms.load(Ordering::Relaxed))
    }

    pub(crate) fn take_forward_health_probe_due(&self, forward_id: u64) -> bool {
        self.take_probe_window(|now, interval| {
            // A queued launch or ongoing host extraction has no pending device signal.
            self.is_lane_stalled(LANE_FORWARD_DONE, now, interval)
                && self.is_forward_ready(forward_id) == Some(false)
        })
    }

    pub(crate) fn take_cache_health_probe_due(&self) -> bool {
        self.take_probe_window(|now, interval| {
            self.cache_queues
                .iter()
                .enumerate()
                .any(|(lane, q)| self.is_lane_stalled(lane, now, interval) && !q.lock().is_empty())
        })
    }

    pub(crate) fn take_replay_health_probe_due(&self) -> bool {
        self.take_probe_window(|now, interval| {
            self.is_lane_stalled(LANE_REPLAY_RETIRE, now, interval)
                && !self.replay_queue.lock().is_empty()
        })
    }

    pub(crate) fn take_epd_health_probe_due(&self) -> bool {
        self.take_probe_window(|now, interval| {
            self.is_lane_stalled(LANE_EPD_RELEASE, now, interval)
                && !self.epd_queue.lock().is_empty()
        })
    }

    #[cfg(test)]
    pub(crate) fn set_health_probe_interval_ms(&self, ms: u64) {
        self.health_probe_interval_ms.store(ms, Ordering::Relaxed);
    }

    /// Whether the data plane registered its host signal buffer.
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Whether the cache ACKs are read from their lanes.
    pub(crate) fn cache_lanes_active(&self) -> bool {
        self.cache_lanes && self.is_active()
    }

    #[allow(unsafe_code)]
    fn read_lane(&self, lane: usize) -> u32 {
        let addr = self.host_addr.load(Ordering::Acquire);
        let len = self.num_lanes.load(Ordering::Acquire);
        assert!(
            addr != 0 && lane < len,
            "signal lane {lane} out of bounds (addr={addr:#x}, len={len})"
        );
        // SAFETY: `addr` points to `len` aligned host `u32` words that the
        // Python data plane keeps alive for as long as it holds this poller.
        let word = unsafe { AtomicU32::from_ptr((addr as *mut u32).add(lane)) };
        word.load(Ordering::Acquire)
    }

    pub(crate) fn register_host_buffer(&self, addr: usize, num_lanes: usize) -> Result<(), String> {
        let misaligned = addr & (std::mem::align_of::<AtomicU32>() - 1) != 0;
        if addr == 0 || num_lanes < NUM_LANES || misaligned {
            return Err(format!(
                "invalid host signal buffer: addr={addr:#x}, num_lanes={num_lanes} (need an aligned buffer of >= {NUM_LANES})"
            ));
        }
        self.host_addr.store(addr, Ordering::Release);
        self.num_lanes.store(num_lanes, Ordering::Release);
        let now = self.now_ms();
        for ts in &self.lane_progress_ms {
            ts.store(now, Ordering::Relaxed);
        }
        self.last_probe_ms.store(now, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    /// Forward thread: queue a cache op whose ACK waits for `target_seq` on
    /// its lane (or for nothing, `immediate`).
    fn push_cache_op(
        &self,
        lane: usize,
        target_seq: u32,
        kind: CacheEventKind,
        op_ids: Vec<u32>,
        immediate: bool,
    ) -> Result<(), String> {
        if !self.cache_lanes {
            return Err(
                "cache ACKs use the Python completion queues: the cache lanes are off".into(),
            );
        }
        let queue = self
            .cache_queues
            .get(lane)
            .ok_or_else(|| format!("invalid cache lane {lane}"))?;
        let mut q = queue.lock();
        let was_empty = q.is_empty();
        q.push_back(PendingCacheOp {
            target_seq,
            immediate,
            kind,
            op_ids,
        });
        drop(q);
        if was_empty {
            self.note_lane_progress(lane);
        }
        Ok(())
    }

    /// Control thread (no GIL): drain the completed L2 and state commit ops.
    pub(crate) fn poll_cache_events(&self) -> Vec<CacheEvent> {
        let mut out = Vec::new();
        for (lane, queue) in self.cache_queues.iter().enumerate() {
            let mut q = queue.lock();
            if q.is_empty() {
                continue;
            }
            let cur = self.read_lane(lane);
            let mut lane_progressed = false;
            while let Some(front) = q.front() {
                if !front.immediate && !reached_u16(cur, front.target_seq) {
                    break;
                }
                let entry = q.pop_front().expect("checked non-empty");
                lane_progressed = true;
                for op_id in entry.op_ids {
                    out.push(CacheEvent {
                        kind: entry.kind,
                        op_id,
                    });
                }
            }
            drop(q);
            if lane_progressed {
                self.note_lane_progress(lane);
            }
        }
        out
    }

    /// Control thread (no GIL): advance and return the latest completed
    /// replay retirement ID.
    pub(crate) fn poll_replay_retirement(&self) -> u64 {
        let mut progressed = false;
        let mut q = self.replay_queue.lock();
        if !q.is_empty() {
            let cur = self.read_lane(LANE_REPLAY_RETIRE);
            while let Some(front) = q.front() {
                if !front.immediate && !reached_u16(cur, front.target_seq) {
                    break;
                }
                let entry = q.pop_front().expect("checked non-empty");
                self.completed_replay
                    .store(entry.retirement_id, Ordering::Release);
                progressed = true;
            }
        }
        drop(q);
        if progressed {
            self.note_lane_progress(LANE_REPLAY_RETIRE);
        }
        self.completed_replay.load(Ordering::Acquire)
    }

    /// Control thread (no GIL): drain the completed EPD receive slots.
    pub(crate) fn poll_epd_released(&self) -> Vec<usize> {
        let mut q = self.epd_queue.lock();
        if q.is_empty() {
            return Vec::new();
        }
        let cur = self.read_lane(LANE_EPD_RELEASE);
        let mut out = Vec::new();
        while let Some(front) = q.front() {
            if !front.immediate && !reached_u16(cur, front.target_seq) {
                break;
            }
            let entry = q.pop_front().expect("checked non-empty");
            out.extend(entry.slots);
        }
        drop(q);
        if !out.is_empty() {
            self.note_lane_progress(LANE_EPD_RELEASE);
        }
        out
    }

    /// Forward thread: bind the forward-results sequence recorded while
    /// `execute` ran to the host's `ForwardId`.
    pub(crate) fn bind_forward(&self, forward_id: u64) {
        if let Some(seq) = self.pending_forward_seq.lock().take() {
            let mut seqs = self.forward_seqs.lock();
            let was_empty = seqs.is_empty();
            seqs.insert(forward_id, seq);
            drop(seqs);
            if was_empty {
                self.note_lane_progress(LANE_FORWARD_DONE);
            }
        }
    }

    /// Control thread (no GIL): whether `forward_id`'s results landed on the
    /// host; `None` when no sequence was recorded for it.
    pub(crate) fn is_forward_ready(&self, forward_id: u64) -> Option<bool> {
        if !self.is_active() {
            return None;
        }
        let seq = self.forward_seqs.lock().get(&forward_id).copied()?;
        let cur = self.read_lane(LANE_FORWARD_DONE);
        Some(reached_u16(cur, seq))
    }

    #[cfg(test)]
    pub(crate) fn record_forward_signal_for_test(&self, forward_id: u64, seq: u32) {
        let mut seqs = self.forward_seqs.lock();
        let was_empty = seqs.is_empty();
        seqs.insert(forward_id, seq);
        drop(seqs);
        if was_empty {
            self.note_lane_progress(LANE_FORWARD_DONE);
        }
    }

    /// Control thread: forget a committed forward's sequence.
    pub(crate) fn remove_forward(&self, forward_id: u64) {
        if self.forward_seqs.lock().remove(&forward_id).is_some() {
            self.note_lane_progress(LANE_FORWARD_DONE);
        }
    }

    pub(crate) fn clear_cache_ops(&self) {
        for queue in &self.cache_queues {
            queue.lock().clear();
        }
    }
}

/// Python-visible handle passed to `HostDataPlane.set_signal_poller`.
#[pyclass(name = "SignalPollerHandle")]
pub(crate) struct Handle {
    poller: Arc<SignalPoller>,
}

impl Handle {
    pub(crate) fn new(poller: Arc<SignalPoller>) -> Self {
        Self { poller }
    }
}

#[pymethods]
impl Handle {
    /// Whether the cache ACKs (L2 write/load, state commit) use their lanes.
    #[getter]
    fn cache_lanes(&self) -> bool {
        self.poller.cache_lanes
    }

    /// Whether each forward signals its completion on the forward results
    /// lane.
    #[getter]
    fn forward_lane(&self) -> bool {
        self.poller.forward_lane
    }

    fn register_host_buffer(&self, addr: usize, num_lanes: usize) -> PyResult<()> {
        self.poller
            .register_host_buffer(addr, num_lanes)
            .map_err(PyValueError::new_err)
    }

    fn push_cache_op(
        &self,
        lane: usize,
        target_seq: u32,
        kind: &str,
        op_ids: Vec<u32>,
        immediate: bool,
    ) -> PyResult<()> {
        let kind = match kind {
            "WriteBackDoneEvent" => CacheEventKind::WriteBackDone,
            "LoadBackDoneEvent" => CacheEventKind::LoadBackDone,
            "SnapshotDoneEvent" => CacheEventKind::SnapshotDone,
            "RestoreDoneEvent" => CacheEventKind::RestoreDone,
            "StateCommitDoneEvent" => CacheEventKind::StateCommitDone,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown cache event kind {kind}"
                )))
            }
        };
        self.poller
            .push_cache_op(lane, target_seq, kind, op_ids, immediate)
            .map_err(PyValueError::new_err)
    }

    fn push_replay_retirement(&self, target_seq: u32, retirement_id: u64, immediate: bool) {
        let mut q = self.poller.replay_queue.lock();
        let was_empty = q.is_empty();
        q.push_back(PendingReplay {
            target_seq,
            immediate,
            retirement_id,
        });
        drop(q);
        if was_empty {
            self.poller.note_lane_progress(LANE_REPLAY_RETIRE);
        }
    }

    fn completed_replay_retirement(&self) -> u64 {
        self.poller.completed_replay.load(Ordering::Acquire)
    }

    fn push_epd_release(&self, target_seq: u32, slots: Vec<usize>, immediate: bool) {
        let mut q = self.poller.epd_queue.lock();
        let was_empty = q.is_empty();
        q.push_back(PendingEpd {
            target_seq,
            immediate,
            slots,
        });
        drop(q);
        if was_empty {
            self.poller.note_lane_progress(LANE_EPD_RELEASE);
        }
    }

    fn record_forward_signal(&self, target_seq: u32) -> PyResult<()> {
        if !self.poller.forward_lane {
            return Err(PyValueError::new_err(
                "no loop reads forward signals: the forward results lane is off",
            ));
        }
        *self.poller.pending_forward_seq.lock() = Some(target_seq);
        Ok(())
    }

    fn clear_cache_ops(&self) {
        self.poller.clear_cache_ops();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host signal buffer the test writes as the device copies would.
    struct Words([AtomicU32; NUM_LANES]);

    impl Words {
        fn new() -> Self {
            Self(std::array::from_fn(|_| AtomicU32::new(0)))
        }

        fn signal(&self, lane: usize, seq: u32) {
            self.0[lane].store(seq, Ordering::Release);
        }

        fn poller(&self, cache_lanes: bool, forward_lane: bool) -> SignalPoller {
            let poller = SignalPoller::new(cache_lanes, forward_lane);
            poller
                .register_host_buffer(self.0.as_ptr() as usize, NUM_LANES)
                .unwrap();
            poller
        }
    }

    fn op_ids(events: &[CacheEvent]) -> Vec<u32> {
        events.iter().map(|event| event.op_id).collect()
    }

    fn push_write(poller: &SignalPoller, seq: u32, op_ids: Vec<u32>) {
        poller
            .push_cache_op(0, seq, CacheEventKind::WriteBackDone, op_ids, false)
            .unwrap();
    }

    #[test]
    fn cache_ops_complete_in_order_up_to_the_signalled_sequence() {
        let words = Words::new();
        let poller = words.poller(true, true);
        push_write(&poller, 1, vec![10, 11]);
        push_write(&poller, 2, vec![12]);
        push_write(&poller, 3, vec![13]);
        assert!(poller.poll_cache_events().is_empty());
        words.signal(0, 2);
        assert_eq!(op_ids(&poller.poll_cache_events()), [10, 11, 12]);
        // Each op is acknowledged once.
        assert!(poller.poll_cache_events().is_empty());
        words.signal(0, 3);
        assert_eq!(op_ids(&poller.poll_cache_events()), [13]);
    }

    #[test]
    fn an_immediate_op_waits_for_the_ops_queued_before_it() {
        let words = Words::new();
        let poller = words.poller(true, true);
        push_write(&poller, 1, vec![1]);
        poller
            .push_cache_op(0, 0, CacheEventKind::WriteBackDone, vec![2], true)
            .unwrap();
        assert!(poller.poll_cache_events().is_empty());
        words.signal(0, 1);
        assert_eq!(op_ids(&poller.poll_cache_events()), [1, 2]);
    }

    #[test]
    fn lanes_complete_independently() {
        let words = Words::new();
        let poller = words.poller(true, true);
        push_write(&poller, 1, vec![1]);
        poller
            .push_cache_op(2, 1, CacheEventKind::StateCommitDone, vec![2], false)
            .unwrap();
        words.signal(2, 1);
        let events = poller.poll_cache_events();
        assert_eq!(op_ids(&events), [2]);
        assert_eq!(events[0].kind, CacheEventKind::StateCommitDone);
    }

    #[test]
    fn sequences_wrap_at_sixteen_bits() {
        assert!(reached_u16(0xFFFF, 0xFFFF));
        assert!(reached_u16(0x0000, 0xFFFF));
        assert!(reached_u16(0x0001, 0xFFFF));
        assert!(!reached_u16(0xFFFE, 0xFFFF));
        assert!(!reached_u16(0xFFFF, 0x0000));
        let words = Words::new();
        let poller = words.poller(true, true);
        words.signal(0, 0xFFFE);
        push_write(&poller, 0xFFFF, vec![1]);
        push_write(&poller, 0x0000, vec![2]);
        push_write(&poller, 0x0001, vec![3]);
        assert!(poller.poll_cache_events().is_empty());
        words.signal(0, 0x0000);
        assert_eq!(op_ids(&poller.poll_cache_events()), [1, 2]);
        words.signal(0, 0x0001);
        assert_eq!(op_ids(&poller.poll_cache_events()), [3]);
    }

    #[test]
    fn cache_ops_are_refused_while_the_cache_lanes_are_off() {
        let words = Words::new();
        let poller = words.poller(false, true);
        assert!(!poller.cache_lanes_active());
        assert!(poller
            .push_cache_op(0, 1, CacheEventKind::WriteBackDone, vec![1], false)
            .is_err());
        assert!(words.poller(true, true).cache_lanes_active());
        assert!(!SignalPoller::new(true, true).cache_lanes_active());
    }

    #[test]
    fn replay_retirements_and_epd_slots_follow_their_lanes() {
        let words = Words::new();
        let poller = words.poller(true, true);
        poller.replay_queue.lock().push_back(PendingReplay {
            target_seq: 1,
            immediate: false,
            retirement_id: 7,
        });
        poller.epd_queue.lock().push_back(PendingEpd {
            target_seq: 1,
            immediate: false,
            slots: vec![4, 5],
        });
        assert_eq!(poller.poll_replay_retirement(), 0);
        assert!(poller.poll_epd_released().is_empty());
        words.signal(LANE_REPLAY_RETIRE, 1);
        words.signal(LANE_EPD_RELEASE, 1);
        assert_eq!(poller.poll_replay_retirement(), 7);
        assert_eq!(poller.poll_epd_released(), [4, 5]);
    }

    #[test]
    fn a_forward_is_ready_once_its_recorded_sequence_lands() {
        let words = Words::new();
        let poller = words.poller(true, true);
        // No sequence recorded for the forward: readiness is unknown.
        assert_eq!(poller.is_forward_ready(0), None);
        *poller.pending_forward_seq.lock() = Some(1);
        poller.bind_forward(0);
        assert_eq!(poller.is_forward_ready(0), Some(false));
        words.signal(LANE_FORWARD_DONE, 1);
        assert_eq!(poller.is_forward_ready(0), Some(true));
        poller.remove_forward(0);
        assert_eq!(poller.is_forward_ready(0), None);
    }

    #[test]
    fn forward_signals_are_refused_while_the_forward_lane_is_off() {
        let words = Words::new();
        let poller = Arc::new(words.poller(true, false));
        let handle = Handle::new(poller.clone());
        assert!(!handle.forward_lane());
        assert!(handle.record_forward_signal(1).is_err());
        // Nothing was recorded, so the forward's readiness stays unknown and
        // its commit blocks in `complete` as before.
        poller.bind_forward(0);
        assert_eq!(poller.is_forward_ready(0), None);
        let on = Arc::new(words.poller(true, true));
        assert!(Handle::new(on.clone()).record_forward_signal(1).is_ok());
    }

    #[test]
    fn health_probe_triggers_once_per_stall_interval_and_resets_on_progress() {
        let words = Words::new();
        let poller = words.poller(true, true);
        poller.health_probe_interval_ms.store(15, Ordering::Relaxed);
        *poller.pending_forward_seq.lock() = Some(1);
        poller.bind_forward(0);
        assert_eq!(poller.is_forward_ready(0), Some(false));
        assert!(!poller.take_forward_health_probe_due(0));
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert!(!poller.take_forward_health_probe_due(1));
        assert!(poller.take_forward_health_probe_due(0));
        // Consumed until another interval elapses.
        assert!(!poller.take_forward_health_probe_due(0));
        // Committing the forward resets the forward lane's stall timer.
        words.signal(LANE_FORWARD_DONE, 1);
        assert_eq!(poller.is_forward_ready(0), Some(true));
        poller.remove_forward(0);
        assert!(!poller.take_forward_health_probe_due(0));
    }

    #[test]
    fn repeated_polls_of_ready_forward_and_other_lane_progress_do_not_starve_stalled_cache_probe() {
        let words = Words::new();
        let poller = words.poller(true, true);
        poller.health_probe_interval_ms.store(20, Ordering::Relaxed);

        // Queue a forward that is already locally ready (simulating TP waiting
        // on a slower sibling rank in `commit_ready`) and a stalled L2 load op.
        *poller.pending_forward_seq.lock() = Some(1);
        poller.bind_forward(10);
        words.signal(LANE_FORWARD_DONE, 1);
        poller
            .push_cache_op(1, 1, CacheEventKind::LoadBackDone, vec![101], false)
            .unwrap();

        // Repeatedly poll the locally ready forward AND complete ops on an
        // unrelated cache lane (lane 0) across more than the stall interval.
        for step in 1..=5u32 {
            assert_eq!(poller.is_forward_ready(10), Some(true));
            assert!(!poller.take_forward_health_probe_due(10));
            poller
                .push_cache_op(0, step, CacheEventKind::WriteBackDone, vec![step], false)
                .unwrap();
            words.signal(0, step);
            assert_eq!(poller.poll_cache_events().len(), 1);
            std::thread::sleep(std::time::Duration::from_millis(6));
        }

        // Neither the ready-forward polls nor lane-0 write completions may
        // postpone health probing for the stalled lane-1 load op.
        assert!(poller.take_cache_health_probe_due());
        assert!(!poller.take_cache_health_probe_due());
    }
}
