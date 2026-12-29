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

//! Bounded NUMA-local worker pool offloading fault-safe bounce copies off the
//! `io_uring` submission/reap thread.

use std::{
    collections::VecDeque,
    fs, io,
    panic::{self, AssertUnwindSafe},
    sync::{atomic::Ordering, mpsc, Arc},
    thread,
};

use parking_lot::{Condvar, Mutex};

use crate::{
    dispatch::{self, Shared},
    executor::{Direction, StartError},
    memory::BounceMemory,
};

const DEFAULT_BOUNCE_WORKERS: usize = 4;
const MAX_BOUNCE_WORKERS: usize = 32;
/// Maximum consecutive reads served ahead of a queued write before yielding one
/// write turn, matching the 16:1 foreground-read priority while preventing write
/// starvation under continuously replenished reads.
const MAX_CONSECUTIVE_READS: usize = 16;

pub(crate) fn worker_count() -> Result<usize, StartError> {
    parse_worker_count(std::env::var_os("TOKENSPEED_DISK_BOUNCE_WORKERS").as_deref())
}

fn parse_worker_count(raw: Option<&std::ffi::OsStr>) -> Result<usize, StartError> {
    let Some(value) = raw else {
        return Ok(DEFAULT_BOUNCE_WORKERS);
    };
    value
        .to_str()
        .and_then(|text| text.parse().ok())
        .filter(|count| (1..=MAX_BOUNCE_WORKERS).contains(count))
        .ok_or(StartError::Config(
            "TOKENSPEED_DISK_BOUNCE_WORKERS must be in [1, 32]",
        ))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyTask {
    pub slot: usize,
    pub direction: Direction,
    pub offset: usize,
    pub caller_address: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyDone {
    pub slot: usize,
    pub len: usize,
    pub outcome: Result<(), i32>,
}

struct QueueState {
    reads: VecDeque<CopyTask>,
    writes: VecDeque<CopyTask>,
    consecutive_reads: usize,
    capacity: usize,
    closed: bool,
}

struct WorkerQueue {
    state: Mutex<QueueState>,
    notify: Condvar,
}

impl WorkerQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                reads: VecDeque::new(),
                writes: VecDeque::new(),
                consecutive_reads: 0,
                capacity,
                closed: false,
            }),
            notify: Condvar::new(),
        }
    }

    fn try_push(&self, task: CopyTask) -> Result<(), CopyTask> {
        let mut state = self.state.lock();
        if state.closed || state.reads.len() + state.writes.len() >= state.capacity {
            return Err(task);
        }
        match task.direction {
            Direction::Read => state.reads.push_back(task),
            Direction::Write => state.writes.push_back(task),
        }
        drop(state);
        self.notify.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<CopyTask> {
        let mut state = self.state.lock();
        loop {
            if state.closed {
                return None;
            }
            if !state.writes.is_empty()
                && (state.reads.is_empty() || state.consecutive_reads >= MAX_CONSECUTIVE_READS)
            {
                state.consecutive_reads = 0;
                return state.writes.pop_front();
            }
            if let Some(task) = state.reads.pop_front() {
                if !state.writes.is_empty() {
                    state.consecutive_reads += 1;
                } else {
                    state.consecutive_reads = 0;
                }
                return Some(task);
            }
            state.consecutive_reads = 0;
            self.notify.wait(&mut state);
        }
    }

    fn close(&self) {
        let mut state = self.state.lock();
        state.closed = true;
        drop(state);
        self.notify.notify_all();
    }
}

#[cfg(test)]
pub(crate) type TaskHook = Arc<dyn Fn(CopyTask) + Send + Sync>;

pub(crate) struct CopyPool {
    queue: Arc<WorkerQueue>,
    completed: mpsc::Receiver<CopyDone>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl CopyPool {
    pub(crate) fn start(
        bounce: Arc<BounceMemory>,
        shared: Arc<Shared>,
        count: usize,
        depth: usize,
        #[cfg(test)] bounce_copies: Arc<std::sync::atomic::AtomicUsize>,
        #[cfg(test)] copy_completions: Arc<std::sync::atomic::AtomicUsize>,
    ) -> io::Result<Self> {
        Self::start_inner(
            bounce,
            shared,
            count,
            depth,
            #[cfg(test)]
            bounce_copies,
            #[cfg(test)]
            copy_completions,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn start_with_hook(
        bounce: Arc<BounceMemory>,
        shared: Arc<Shared>,
        count: usize,
        depth: usize,
        bounce_copies: Arc<std::sync::atomic::AtomicUsize>,
        copy_completions: Arc<std::sync::atomic::AtomicUsize>,
        on_task: TaskHook,
    ) -> io::Result<Self> {
        Self::start_inner(
            bounce,
            shared,
            count,
            depth,
            bounce_copies,
            copy_completions,
            Some(on_task),
        )
    }

    fn start_inner(
        bounce: Arc<BounceMemory>,
        shared: Arc<Shared>,
        count: usize,
        depth: usize,
        #[cfg(test)] bounce_copies: Arc<std::sync::atomic::AtomicUsize>,
        #[cfg(test)] copy_completions: Arc<std::sync::atomic::AtomicUsize>,
        #[cfg(test)] on_task: Option<TaskHook>,
    ) -> io::Result<Self> {
        let worker_count = count.clamp(1, depth.max(1));
        let (done_tx, completed) = mpsc::channel();
        let affinity = local_affinity();
        // Each slot has at most one active bounce copy; size the shared queue
        // to `depth` so `try_push` never blocks and any idle worker can take
        // the next prioritized task regardless of slot modulo.
        let queue = Arc::new(WorkerQueue::new(depth.max(1)));
        let mut pool = Self {
            queue,
            completed,
            workers: Vec::with_capacity(worker_count),
        };
        for index in 0..worker_count {
            let queue = pool.queue.clone();
            let done_tx = done_tx.clone();
            let shared = shared.clone();
            let bounce = bounce.clone();
            #[cfg(test)]
            let bounce_copies = bounce_copies.clone();
            #[cfg(test)]
            let copy_completions = copy_completions.clone();
            #[cfg(test)]
            let on_task = on_task.clone();
            let worker_name = format!("ts-disk-copy-{index}");
            #[cfg(test)]
            crate::executor::check_fail_spawn(&worker_name)?;
            let handle = thread::Builder::new().name(worker_name).spawn(move || {
                if let Some(mask) = affinity {
                    // SAFETY: `mask` is an initialized Linux `cpu_set_t`.
                    let rc = unsafe {
                        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mask)
                    };
                    if rc != 0 {
                        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                            tracing::warn!(
                                error = %io::Error::last_os_error(),
                                "retaining inherited disk bounce worker affinity"
                            );
                        }));
                    }
                }
                while let Some(task) = queue.pop() {
                    #[cfg(test)]
                    if let Some(hook) = &on_task {
                        hook(task);
                    }
                    let copied = panic::catch_unwind(AssertUnwindSafe(|| match task.direction {
                        Direction::Write => {
                            bounce.copy_from_caller(task.offset, task.caller_address, task.len)
                        }
                        Direction::Read => {
                            bounce.copy_to_caller(task.offset, task.caller_address, task.len)
                        }
                    }));
                    let (bytes_copied, outcome) = match copied {
                        Ok(result) => result,
                        Err(payload) => {
                            let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                                tracing::error!(
                                    panic = dispatch::panic_message(payload.as_ref()),
                                    "disk bounce copy worker caught panic"
                                );
                            }));
                            dispatch::discard_panic(payload);
                            (0, Err(libc::EIO))
                        }
                    };
                    if bytes_copied > 0 {
                        shared
                            .bounce_bytes
                            .fetch_add(bytes_copied as u64, Ordering::Relaxed);
                    }
                    #[cfg(test)]
                    if outcome.is_ok() {
                        bounce_copies.fetch_add(1, Ordering::Relaxed);
                    }
                    if done_tx
                        .send(CopyDone {
                            slot: task.slot,
                            len: task.len,
                            outcome,
                        })
                        .is_err()
                    {
                        break;
                    }
                    #[cfg(test)]
                    copy_completions.fetch_add(1, Ordering::Release);
                    shared.wake();
                }
            })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    pub(crate) fn submit(&self, task: CopyTask) -> Result<(), CopyTask> {
        self.queue.try_push(task)
    }

    pub(crate) fn completed(&self) -> Option<CopyDone> {
        self.completed.try_recv().ok()
    }

    pub(crate) fn wait_completed(&self) -> Option<CopyDone> {
        self.completed.recv().ok()
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        self.queue.close();
        for worker in self.workers.drain(..) {
            let name = worker.thread().name().unwrap_or("<unnamed>").to_owned();
            if let Err(payload) = worker.join() {
                let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                    tracing::error!(
                        worker = name.as_str(),
                        panic = dispatch::panic_message(payload.as_ref()),
                        "disk bounce worker panicked during join"
                    );
                }));
                dispatch::discard_panic(payload);
            }
        }
    }
}

/// Intersect the caller's allowed CPU mask with its current NUMA node's CPUs.
/// Returns `None` when NUMA sysfs topology is unavailable or disjoint, keeping
/// the inherited affinity unchanged.
fn local_affinity() -> Option<libc::cpu_set_t> {
    // SAFETY: zero is a valid empty `cpu_set_t`, filled by `sched_getaffinity`.
    let mut inherited: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `inherited` is a valid out-pointer of the size passed.
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut inherited) }
        != 0
    {
        return None;
    }
    // SAFETY: `sched_getcpu` takes no pointers.
    let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
    let node_dir = fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}"))
        .ok()?
        .filter_map(Result::ok)
        .find(|entry| {
            entry.file_name().to_str().is_some_and(|name| {
                name.strip_prefix("node")
                    .is_some_and(|suffix| suffix.parse::<usize>().is_ok())
            })
        })?
        .file_name();
    let cpulist = fs::read_to_string(
        std::path::Path::new("/sys/devices/system/node")
            .join(node_dir)
            .join("cpulist"),
    )
    .ok()?;
    parse_numa_cpulist(&cpulist, &inherited)
}

fn parse_numa_cpulist(cpulist: &str, inherited: &libc::cpu_set_t) -> Option<libc::cpu_set_t> {
    let mut local = *inherited;
    // SAFETY: CPU indices are clamped to `CPU_SETSIZE - 1` on initialized masks.
    unsafe {
        libc::CPU_ZERO(&mut local);
        for range in cpulist.trim().split(',').filter(|part| !part.is_empty()) {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let first: usize = first.parse().ok()?;
            let last = last
                .parse::<usize>()
                .ok()?
                .min(libc::CPU_SETSIZE as usize - 1);
            if first > last {
                continue;
            }
            for index in first..=last {
                if libc::CPU_ISSET(index, inherited) {
                    libc::CPU_SET(index, &mut local);
                }
            }
        }
        (libc::CPU_COUNT(&local) != 0).then_some(local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dispatch::Limits, executor::new_eventfd, file::ALIGNMENT, memory::Memory};

    #[test]
    fn worker_count_validates_bounds() {
        assert_eq!(parse_worker_count(None).unwrap(), DEFAULT_BOUNCE_WORKERS);
        assert_eq!(
            parse_worker_count(Some(std::ffi::OsStr::new("1"))).unwrap(),
            1
        );
        assert_eq!(
            parse_worker_count(Some(std::ffi::OsStr::new("32"))).unwrap(),
            32
        );
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("0"))).is_err());
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("33"))).is_err());
        assert!(parse_worker_count(Some(std::ffi::OsStr::new("abc"))).is_err());
    }

    #[test]
    fn numa_cpulist_intersects_with_inherited_mask() {
        // SAFETY: zero is a valid empty mask.
        let mut inherited: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: indices 2 and 5 are within CPU_SETSIZE.
        unsafe {
            libc::CPU_SET(2, &mut inherited);
            libc::CPU_SET(5, &mut inherited);
        }
        let local = parse_numa_cpulist("0-3,8-11", &inherited).expect("non-empty intersection");
        // SAFETY: every index checked is within CPU_SETSIZE.
        unsafe {
            assert!(libc::CPU_ISSET(2, &local));
            assert!(!libc::CPU_ISSET(5, &local));
            assert_eq!(libc::CPU_COUNT(&local), 1);
        }
        assert!(parse_numa_cpulist("8-11", &inherited).is_none());
    }

    #[test]
    fn copy_pool_moves_bytes_in_parallel_and_reports_faults() {
        let depth = 8;
        let bounce = Arc::new(BounceMemory::map(depth * ALIGNMENT).unwrap());
        let mut src = Memory::map(depth * ALIGNMENT).unwrap();
        let dst = Memory::map(depth * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: depth,
            },
            Some(new_eventfd().unwrap()),
        ));
        let copies = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let completions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pool = CopyPool::start(bounce, shared, 4, depth, copies.clone(), completions).unwrap();

        for slot in 0..depth {
            src.write_at(slot * ALIGNMENT, &vec![(slot as u8) + 17; ALIGNMENT]);
        }
        // Phase 1 writes, then Phase 2 reads on the shared completion channel.
        for (direction, base) in [
            (Direction::Write, src.address()),
            (Direction::Read, dst.address()),
        ] {
            for slot in 0..depth {
                pool.submit(CopyTask {
                    slot,
                    direction,
                    offset: slot * ALIGNMENT,
                    caller_address: base + slot * ALIGNMENT,
                    len: ALIGNMENT,
                })
                .unwrap();
            }
            let mut seen = vec![false; depth];
            for _ in 0..depth {
                let done = pool.wait_completed().unwrap();
                assert_eq!(done.outcome, Ok(()));
                assert!(!std::mem::replace(&mut seen[done.slot], true));
            }
        }
        let mut buf = vec![0u8; ALIGNMENT];
        for slot in 0..depth {
            dst.read_at(slot * ALIGNMENT, &mut buf);
            assert_eq!(buf, vec![(slot as u8) + 17; ALIGNMENT]);
        }
        assert_eq!(copies.load(std::sync::atomic::Ordering::Relaxed), 2 * depth);

        // Unmapped caller address returns EFAULT without crashing the worker.
        pool.submit(CopyTask {
            slot: 0,
            direction: Direction::Read,
            offset: 0,
            caller_address: 0,
            len: ALIGNMENT,
        })
        .unwrap();
        assert_eq!(pool.wait_completed().unwrap().outcome, Err(libc::EFAULT));
    }

    #[test]
    fn copy_pool_prioritizes_queued_reads_ahead_of_writes() {
        let depth = 4;
        let bounce = Arc::new(BounceMemory::map(depth * ALIGNMENT).unwrap());
        let src = Memory::map(depth * ALIGNMENT).unwrap();
        let dst = Memory::map(depth * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: depth,
            },
            Some(new_eventfd().unwrap()),
        ));
        let copies = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let started_tx = Mutex::new(Some(started_tx));
        let release_rx = Mutex::new(release_rx);
        let hook: TaskHook = Arc::new(move |task| {
            if task.slot == 0 {
                if let Some(tx) = started_tx.lock().take() {
                    let _ = tx.send(());
                }
                let _ = release_rx.lock().recv();
            }
        });
        let pool = CopyPool::start_inner(
            bounce,
            shared.clone(),
            1,
            depth,
            copies,
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Some(hook),
        )
        .unwrap();

        // Slot 0 occupies the single worker so slots 1, 2 (writes) and 3 (read)
        // queue behind it before being released.
        pool.submit(CopyTask {
            slot: 0,
            direction: Direction::Write,
            offset: 0,
            caller_address: src.address(),
            len: ALIGNMENT,
        })
        .unwrap();
        started_rx.recv().unwrap();

        for (slot, direction, base) in [
            (1, Direction::Write, src.address()),
            (2, Direction::Write, src.address()),
            (3, Direction::Read, dst.address()),
        ] {
            pool.submit(CopyTask {
                slot,
                direction,
                offset: slot * ALIGNMENT,
                caller_address: base + slot * ALIGNMENT,
                len: ALIGNMENT,
            })
            .unwrap();
        }
        release_tx.send(()).unwrap();

        let order: Vec<usize> = (0..depth)
            .map(|_| {
                let done = pool.wait_completed().unwrap();
                assert_eq!(done.outcome, Ok(()));
                done.slot
            })
            .collect();
        assert_eq!(order, vec![0, 3, 1, 2]);
        assert_eq!(
            shared.bounce_bytes.load(Ordering::Relaxed),
            (depth * ALIGNMENT) as u64
        );
    }

    #[test]
    fn copy_pool_accounts_partial_faults_and_stranded_completions() {
        let page_size = crate::memory::page_size().max(ALIGNMENT);
        let slot_bytes = 2 * page_size;
        let bounce = Arc::new(BounceMemory::map(2 * slot_bytes).unwrap());
        let mut partial = Memory::map(slot_bytes).unwrap();
        partial.write_at(0, &vec![0x5a; slot_bytes]);
        assert_eq!(
            // SAFETY: protecting the second page of our owned anonymous mapping.
            unsafe {
                libc::mprotect(
                    (partial.address() + page_size) as *mut libc::c_void,
                    page_size,
                    libc::PROT_NONE,
                )
            },
            0
        );
        let full = Memory::map(slot_bytes).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 2,
            },
            Some(new_eventfd().unwrap()),
        ));
        let copies = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (done_signal_tx, done_signal_rx) = mpsc::channel();
        let done_signal_tx = Mutex::new(Some(done_signal_tx));
        let hook: TaskHook = Arc::new(move |task| {
            if task.slot == 1 {
                if let Some(tx) = done_signal_tx.lock().take() {
                    let _ = tx.send(());
                }
            }
        });
        let pool = CopyPool::start_inner(
            bounce,
            shared.clone(),
            1,
            2,
            copies,
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Some(hook),
        )
        .unwrap();

        // Partial EFAULT still accounts the first page that copied.
        pool.submit(CopyTask {
            slot: 0,
            direction: Direction::Write,
            offset: 0,
            caller_address: partial.address(),
            len: slot_bytes,
        })
        .unwrap();
        let partial_done = pool.wait_completed().unwrap();
        assert_eq!(partial_done.outcome, Err(libc::EFAULT));
        assert_eq!(
            shared.bounce_bytes.load(Ordering::Relaxed),
            page_size as u64
        );

        // Submit a valid copy and drop CopyPool without draining `completed()`
        // to simulate a fatal teardown leaving CopyDone stranded in the channel.
        pool.submit(CopyTask {
            slot: 1,
            direction: Direction::Write,
            offset: slot_bytes,
            caller_address: full.address(),
            len: slot_bytes,
        })
        .unwrap();
        done_signal_rx.recv().unwrap();
        drop(pool);
        assert_eq!(
            shared.bounce_bytes.load(Ordering::Relaxed),
            (page_size + slot_bytes) as u64
        );
    }

    #[test]
    fn copy_pool_prevents_write_starvation_under_continuous_reads() {
        let depth = 4;
        let bounce = Arc::new(BounceMemory::map(depth * ALIGNMENT).unwrap());
        let src = Memory::map(depth * ALIGNMENT).unwrap();
        let dst = Memory::map(depth * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: depth,
            },
            Some(new_eventfd().unwrap()),
        ));
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        let hook: TaskHook = Arc::new(move |task| {
            let _ = started_tx.send(task.slot);
            if task.slot == 0 || task.direction == Direction::Read {
                let _ = release_rx.lock().recv();
            }
        });
        let pool = CopyPool::start_inner(
            bounce,
            shared,
            1,
            depth,
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Some(hook),
        )
        .unwrap();

        let make_task = |slot: usize, direction: Direction| CopyTask {
            slot,
            direction,
            offset: slot * ALIGNMENT,
            caller_address: match direction {
                Direction::Write => src.address() + slot * ALIGNMENT,
                Direction::Read => dst.address() + slot * ALIGNMENT,
            },
            len: ALIGNMENT,
        };

        // Block slot 0 on the single worker while queueing one write (slot 1)
        // and two reads (slots 2 and 3) so the read queue stays continuously
        // non-empty across every subsequent `pop()`.
        pool.submit(make_task(0, Direction::Write)).unwrap();
        assert_eq!(started_rx.recv().unwrap(), 0);
        pool.submit(make_task(1, Direction::Write)).unwrap();
        pool.submit(make_task(2, Direction::Read)).unwrap();
        pool.submit(make_task(3, Direction::Read)).unwrap();
        release_tx.send(()).unwrap();
        assert_eq!(pool.wait_completed().unwrap().slot, 0);

        let mut reads_before_write = 0usize;
        let mut active_read = started_rx.recv().unwrap();
        assert!(matches!(active_read, 2 | 3));
        loop {
            release_tx.send(()).unwrap();
            let done = pool.wait_completed().unwrap();
            assert_eq!(done.outcome, Ok(()));
            assert_eq!(done.slot, active_read);
            reads_before_write += 1;
            // Re-submit the finished read while the worker is already paused in
            // the hook for the next task, keeping `reads` non-empty at every pop.
            pool.submit(make_task(done.slot, Direction::Read)).unwrap();
            let next_started = started_rx.recv().unwrap();
            if next_started == 1 {
                let write_done = pool.wait_completed().unwrap();
                assert_eq!(write_done.outcome, Ok(()));
                assert_eq!(write_done.slot, 1);
                break;
            }
            active_read = next_started;
            assert!(
                reads_before_write <= MAX_CONSECUTIVE_READS,
                "write starved past {MAX_CONSECUTIVE_READS} consecutive reads"
            );
        }
        assert_eq!(reads_before_write, MAX_CONSECUTIVE_READS);

        // Unblock any read currently paused in the hook before joining workers.
        drop(release_tx);
        drop(pool);
    }

    #[test]
    fn copy_pool_dispatches_same_modulo_slots_in_parallel() {
        use std::time::Duration;

        let workers = 4;
        let depth = 16;
        let bounce = Arc::new(BounceMemory::map(depth * ALIGNMENT).unwrap());
        let src = Memory::map(depth * ALIGNMENT).unwrap();
        let dst = Memory::map(depth * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: depth,
            },
            Some(new_eventfd().unwrap()),
        ));
        let barrier = Arc::new((Mutex::new(0usize), Condvar::new()));
        let timed_out = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let barrier_hook = barrier.clone();
        let timed_out_hook = timed_out.clone();
        let hook: TaskHook = Arc::new(move |_| {
            let (lock, cvar) = &*barrier_hook;
            let mut entered = lock.lock();
            *entered += 1;
            if *entered == workers {
                cvar.notify_all();
                return;
            }
            let wait = cvar.wait_while_for(&mut entered, |n| *n < workers, Duration::from_secs(5));
            if wait.timed_out() {
                timed_out_hook.store(true, Ordering::Release);
            }
        });
        let pool = CopyPool::start_inner(
            bounce,
            shared,
            workers,
            depth,
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Some(hook),
        )
        .unwrap();

        // All four slots share `slot % 4 == 0`, mixing a write on slot 0 with
        // reads on slots 4, 8, 12; the shared queue must run all 4 in parallel
        // without head-of-line blocking behind the active write.
        for (slot, direction, base) in [
            (0, Direction::Write, src.address()),
            (4, Direction::Read, dst.address()),
            (8, Direction::Read, dst.address()),
            (12, Direction::Read, dst.address()),
        ] {
            pool.submit(CopyTask {
                slot,
                direction,
                offset: slot * ALIGNMENT,
                caller_address: base + slot * ALIGNMENT,
                len: ALIGNMENT,
            })
            .unwrap();
        }
        let mut completed_slots = Vec::new();
        for _ in 0..workers {
            let done = pool.wait_completed().unwrap();
            assert_eq!(done.outcome, Ok(()));
            completed_slots.push(done.slot);
        }
        completed_slots.sort_unstable();
        assert_eq!(completed_slots, vec![0, 4, 8, 12]);
        assert!(!timed_out.load(Ordering::Acquire));
    }
}
