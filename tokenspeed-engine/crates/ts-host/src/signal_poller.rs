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

//! Zero-GIL, zero-driver-lock completion poller backed by pinned/mapped host
//! memory signal words.
//!
//! The forward thread emits a 4-byte stream-ordered write (CUDA
//! `cuStreamWriteValue32` or universal 4-byte async D2H copy on CUDA/Ascend
//! NPU) to a dedicated lane in pinned host memory and pushes the lightweight
//! metadata (`op_ids`, `retirement_id`, EPD `slots`, or `forward_id`) here.
//! The control thread polls `AtomicU32` loads directly in Rust without
//! acquiring the Python GIL or invoking `cudaEventQuery` / `aclrtQueryEvent`.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
};

use parking_lot::Mutex;
use pyo3::{exceptions::PyValueError, prelude::*};
use ts_scheduler::{CacheEvent, CacheEventKind};

/// Lane indices into the pinned host `u32` signal word array.
pub(crate) const LANE_L2_WRITE: usize = 0;
pub(crate) const LANE_L2_LOAD: usize = 1;
pub(crate) const LANE_STATE_COMMIT: usize = 2;
pub(crate) const LANE_REPLAY_RETIRE: usize = 3;
pub(crate) const LANE_EPD_RELEASE: usize = 4;
pub(crate) const LANE_FORWARD_DONE: usize = 5;
pub(crate) const NUM_LANES: usize = 6;

const NUM_CACHE_LANES: usize = 3;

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
    cache_lanes: [Mutex<VecDeque<PendingCacheOp>>; NUM_CACHE_LANES],
    replay_queue: Mutex<VecDeque<PendingReplay>>,
    completed_replay: AtomicU64,
    epd_queue: Mutex<VecDeque<PendingEpd>>,
    pending_forward_seq: Mutex<Option<u32>>,
    forward_seqs: Mutex<HashMap<u64, u32>>,
}

impl Default for SignalPoller {
    fn default() -> Self {
        Self {
            host_addr: AtomicUsize::new(0),
            num_lanes: AtomicUsize::new(0),
            active: AtomicBool::new(false),
            cache_lanes: [
                Mutex::new(VecDeque::new()),
                Mutex::new(VecDeque::new()),
                Mutex::new(VecDeque::new()),
            ],
            replay_queue: Mutex::new(VecDeque::new()),
            completed_replay: AtomicU64::new(0),
            epd_queue: Mutex::new(VecDeque::new()),
            pending_forward_seq: Mutex::new(None),
            forward_seqs: Mutex::new(HashMap::new()),
        }
    }
}

impl SignalPoller {
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[allow(unsafe_code)]
    fn read_lane(&self, lane: usize) -> u32 {
        let addr = self.host_addr.load(Ordering::Acquire);
        let len = self.num_lanes.load(Ordering::Acquire);
        assert!(
            addr != 0 && lane < len,
            "signal lane {lane} out of bounds (addr={addr:#x}, len={len})"
        );
        // SAFETY: `addr` points to `len` pinned host `u32` words kept alive by
        // `HostDataPlane` for the entire lifetime of `PythonDataPlane`.
        let word = unsafe { AtomicU32::from_ptr((addr as *mut u32).add(lane)) };
        word.load(Ordering::Acquire)
    }

    pub(crate) fn register_host_buffer(&self, addr: usize, num_lanes: usize) -> Result<(), String> {
        if addr == 0 || num_lanes < NUM_LANES {
            return Err(format!(
                "invalid host signal buffer: addr={addr:#x}, num_lanes={num_lanes} (need >= {NUM_LANES})"
            ));
        }
        self.host_addr.store(addr, Ordering::Release);
        self.num_lanes.store(num_lanes, Ordering::Release);
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    /// Control thread (0 GIL): drain all completed L2/StateCommit cache ops.
    pub(crate) fn poll_cache_events(&self) -> Vec<CacheEvent> {
        let mut out = Vec::new();
        for lane in 0..NUM_CACHE_LANES {
            let mut q = self.cache_lanes[lane].lock();
            if q.is_empty() {
                continue;
            }
            let cur = self.read_lane(lane);
            while let Some(front) = q.front() {
                if !front.immediate && !reached_u16(cur, front.target_seq) {
                    break;
                }
                let entry = q.pop_front().expect("checked non-empty");
                for op_id in entry.op_ids {
                    out.push(CacheEvent {
                        kind: entry.kind,
                        op_id,
                    });
                }
            }
        }
        out
    }

    /// Control thread (0 GIL): advance and return the latest completed replay retirement ID.
    pub(crate) fn poll_replay_retirement(&self) -> u64 {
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
            }
        }
        self.completed_replay.load(Ordering::Acquire)
    }

    /// Control thread (0 GIL): drain all completed EPD receive slots.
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
        out
    }

    /// Forward thread: bind the `FORWARD_DONE` sequence recorded during `execute()`
    /// to Rust's `ForwardId`.
    pub(crate) fn bind_forward(&self, forward_id: u64) {
        if let Some(seq) = self.pending_forward_seq.lock().take() {
            self.forward_seqs.lock().insert(forward_id, seq);
        }
    }

    /// Control thread (0 GIL): non-blocking check whether `forward_id`'s D2H copy landed.
    pub(crate) fn is_forward_ready(&self, forward_id: u64) -> Option<bool> {
        if !self.is_active() {
            return None;
        }
        let seq = self.forward_seqs.lock().get(&forward_id).copied()?;
        let cur = self.read_lane(LANE_FORWARD_DONE);
        Some(reached_u16(cur, seq))
    }

    /// Control thread: remove a forward's sequence entry once committed.
    pub(crate) fn remove_forward(&self, forward_id: u64) {
        self.forward_seqs.lock().remove(&forward_id);
    }

    pub(crate) fn clear_cache_ops(&self) {
        for lane in 0..NUM_CACHE_LANES {
            self.cache_lanes[lane].lock().clear();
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
        if lane >= NUM_CACHE_LANES {
            return Err(PyValueError::new_err(format!("invalid cache lane {lane}")));
        }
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
        self.poller.cache_lanes[lane]
            .lock()
            .push_back(PendingCacheOp {
                target_seq,
                immediate,
                kind,
                op_ids,
            });
        Ok(())
    }

    fn push_replay_retirement(
        &self,
        target_seq: u32,
        retirement_id: u64,
        immediate: bool,
    ) -> PyResult<()> {
        self.poller.replay_queue.lock().push_back(PendingReplay {
            target_seq,
            immediate,
            retirement_id,
        });
        Ok(())
    }

    fn completed_replay_retirement(&self) -> u64 {
        self.poller.completed_replay.load(Ordering::Acquire)
    }

    fn push_epd_release(
        &self,
        target_seq: u32,
        slots: Vec<usize>,
        immediate: bool,
    ) -> PyResult<()> {
        self.poller.epd_queue.lock().push_back(PendingEpd {
            target_seq,
            immediate,
            slots,
        });
        Ok(())
    }

    fn record_forward_signal(&self, target_seq: u32) {
        *self.poller.pending_forward_seq.lock() = Some(target_seq);
    }

    fn clear_cache_ops(&self) {
        self.poller.clear_cache_ops();
    }
}
