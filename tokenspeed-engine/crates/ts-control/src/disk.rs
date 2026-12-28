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

//! The Disk tier as the loop sees it (`docs/rfcs/0006-disk-tier.md`): this
//! rank's disk executor and the replica's agreement on what the executors
//! finished, every round.
//!
//! The C++ scheduler plans each Disk operation by block ids: a cleaning
//! write from Host blocks to Disk blocks, a prefetch read the other way.
//! Each cache owner runs its rows on its own file and Host pool (`ts-disk`),
//! started with the plan. The ranks of a replica mirror one scheduler, so
//! each round their reports ride the relay, and an operation completes once
//! every owner finished it, successfully only if every owner did. The
//! storage clock is the first member's; it times the scheduler's prefetch
//! deadlines, and the permissions come from the control state.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use ts_disk::{
    Direction, DiskFile, Executor, ExecutorConfig, Io, Job, JobId, JobReport, Memory, RowOutcome,
    SubmitError, ALIGNMENT,
};
use ts_l3::{HostBuffer, HostLayout};
use ts_metrics::{DiskExecutorStats, DiskJobMetrics, DiskSchedulerStats};
use ts_scheduler::{
    profile::{self, Lanes},
    DiskDoneView, DiskOpKind, DiskOpView, DiskStatsView, ExecutionPlan, StorageRound,
    StorageTickView,
};

use crate::codec::{Reader, Writer};

/// Everything a rank's Disk tier starts from, as the data plane resolves it.
#[derive(Debug, Clone)]
pub struct DiskSettings {
    /// This rank's file.
    pub file: PathBuf,
    /// Its size; at least the Disk pool's.
    pub file_bytes: u64,
    /// How the executor runs.
    pub executor: ExecutorConfig,
    /// The Host pool's bytes.
    pub host: HostBuffer,
    /// Keeps the Host pool allocation alive while native I/O may access it.
    pub host_owner: Arc<dyn Any + Send + Sync>,
    /// The Host pool's geometry and this rank's place among the owners.
    pub host_layout: HostLayout,
    /// The Disk pool's geometry: the Host's packing over the Disk's parents.
    pub disk_layout: HostLayout,
    /// The scheduler's operation credits (`DiskConfig::max_operations`).
    pub max_operations: usize,
    /// With peer sharing, the bytes of the staging ring this rank's pushes
    /// read Disk blocks into (`peer::push`); 0 without. Rounded up to whole
    /// slots of the largest block.
    pub push_ring_bytes: usize,
}

/// A Disk tier that cannot start, or an operation it cannot run.
#[derive(Debug, thiserror::Error)]
pub enum DiskError {
    /// The settings are inconsistent.
    #[error("Disk tier settings: {0}")]
    Settings(String),
    /// The file did not open or allocate.
    #[error(transparent)]
    File(#[from] ts_disk::FileError),
    /// The executor did not start.
    #[error(transparent)]
    Start(#[from] ts_disk::StartError),
    /// A plan's operation names blocks the layouts cannot place.
    #[error("a Disk operation's block: {0}")]
    Layout(#[from] ts_l3::LayoutError),
    /// A plan's operation is inconsistent.
    #[error("a Disk operation: {0}")]
    Operation(&'static str),
    /// The executor refused a job.
    #[error(transparent)]
    Submit(#[from] ts_disk::SubmitError),
    /// The replica's reports break the protocol.
    #[error("Disk agreement: {0}")]
    Protocol(&'static str),
}

/// What one rank shares each round: its clock and the operations it
/// finished since its last report, with whether every row of each moved.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Report {
    now_us: i64,
    degraded: bool,
    finished: Vec<Completion>,
    quarantined: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Completion {
    row_count: usize,
    done: DiskDoneView,
}

const MAX_FAILED_ROWS: usize = 1 << 20;

fn valid_row_count(row_count: usize) -> bool {
    (1..=MAX_FAILED_ROWS).contains(&row_count)
}

impl Report {
    fn encode(&self) -> Vec<u8> {
        let mut out = Writer::new();
        out.i64(self.now_us);
        out.flag(self.degraded);
        out.count(self.finished.len());
        for Completion { row_count, done } in &self.finished {
            out.u64(done.op_id);
            assert!(valid_row_count(*row_count));
            assert!(done.failed_rows.len() <= MAX_FAILED_ROWS);
            out.count(*row_count);
            out.flag(done.success);
            out.count(done.failed_rows.len());
            for &row in &done.failed_rows {
                out.count(row);
            }
        }
        out.count(self.quarantined.len());
        for &op_id in &self.quarantined {
            out.u64(op_id);
        }
        out.finish()
    }

    fn decode(bytes: &[u8], max_operations: usize) -> Option<Self> {
        let mut input = Reader::new(bytes);
        let now_us = input.i64()?;
        let degraded = input.flag()?;
        let count = input.count()?;
        if count > max_operations {
            return None;
        }
        let mut finished = Vec::new();
        for _ in 0..count {
            let op_id = input.u64()?;
            let row_count = input.count()?;
            let success = input.flag()?;
            let rows = input.count()?;
            if !valid_row_count(row_count) || rows > row_count || (success && rows != 0) {
                return None;
            }
            let mut failed_rows = Vec::new();
            for _ in 0..rows {
                let row = input.count()?;
                if row >= row_count {
                    return None;
                }
                failed_rows.push(row);
            }
            finished.push(Completion {
                row_count,
                done: DiskDoneView {
                    op_id,
                    success,
                    failed_rows,
                },
            });
        }
        let lost = input.count()?;
        if lost > max_operations - count || (lost != 0 && !degraded) {
            return None;
        }
        let mut quarantined = Vec::new();
        for _ in 0..lost {
            quarantined.push(input.u64()?);
        }
        input.finish(Self {
            now_us,
            degraded,
            finished,
            quarantined,
        })
    }
}

/// The replica's agreement on its members' reports, with the reports of
/// operations not every owner finished yet.
#[derive(Debug)]
struct Agreement {
    max_operations: usize,
    operations: BTreeMap<u64, Operation>,
}

#[derive(Debug)]
struct Operation {
    row_count: usize,
    reports: BTreeMap<usize, Option<DiskDoneView>>,
    quarantined: bool,
}

impl Agreement {
    fn register(&mut self, op_id: u64, row_count: usize) -> Result<(), DiskError> {
        if !valid_row_count(row_count) {
            return Err(DiskError::Protocol("an operation has an invalid row count"));
        }
        if self.operations.len() >= self.max_operations {
            return Err(DiskError::Protocol("more operations than the credits"));
        }
        let std::collections::btree_map::Entry::Vacant(entry) = self.operations.entry(op_id) else {
            return Err(DiskError::Protocol("an operation was dispatched twice"));
        };
        entry.insert(Operation {
            row_count,
            reports: BTreeMap::new(),
            quarantined: false,
        });
        Ok(())
    }

    fn unregister(&mut self, op_id: u64) {
        self.operations.remove(&op_id);
    }

    fn record(
        &mut self,
        op_id: u64,
        rank: usize,
        completion: Option<Completion>,
    ) -> Result<&mut Operation, DiskError> {
        let op = self.operations.get_mut(&op_id).ok_or(DiskError::Protocol(
            "a report names no dispatched operation",
        ))?;
        if completion
            .as_ref()
            .is_some_and(|done| done.row_count != op.row_count)
        {
            return Err(DiskError::Protocol(
                "a reported operation has a different row count",
            ));
        }
        let std::collections::btree_map::Entry::Vacant(entry) = op.reports.entry(rank) else {
            return Err(DiskError::Protocol("an owner reported an operation twice"));
        };
        entry.insert(completion.map(|completion| completion.done));
        Ok(op)
    }

    fn agree(
        &mut self,
        reports: &[Vec<u8>],
        allow_forward: bool,
        allow_storage: bool,
    ) -> Result<StorageRound, DiskError> {
        let reports = reports
            .iter()
            .map(|bytes| {
                Report::decode(bytes, self.max_operations)
                    .ok_or(DiskError::Protocol("a malformed report"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let Some(first) = reports.first() else {
            return Err(DiskError::Protocol("a round without reports"));
        };
        let now_us = first.now_us;
        let owners = reports.len();
        let disk_degraded = reports.iter().any(|report| report.degraded);
        let mut disk_quarantined = BTreeSet::new();
        for (rank, report) in reports.into_iter().enumerate() {
            for completion in report.finished {
                self.record(completion.done.op_id, rank, Some(completion))?;
            }
            for op_id in report.quarantined {
                let op = self.record(op_id, rank, None)?;
                if !op.quarantined {
                    disk_quarantined.insert(op_id);
                    op.quarantined = true;
                }
            }
        }
        let finished: Vec<u64> = self
            .operations
            .iter()
            .filter(|(_, op)| op.reports.len() == owners)
            .map(|(&op_id, _)| op_id)
            .collect();
        let disk_done = finished
            .into_iter()
            .filter_map(|op_id| {
                let op = self
                    .operations
                    .remove(&op_id)
                    .expect("a finished operation");
                if op.quarantined {
                    return None;
                }
                let mut success = true;
                let mut failed_rows = BTreeSet::new();
                for done in op.reports.into_values().flatten() {
                    success &= done.success;
                    failed_rows.extend(done.failed_rows);
                }
                Some(DiskDoneView {
                    op_id,
                    success,
                    failed_rows: failed_rows.into_iter().collect(),
                })
            })
            .collect();
        Ok(StorageRound {
            tick: Some(StorageTickView {
                now_us,
                allow_forward,
                allow_storage,
                queued_operations: 0,
                queued_bytes: 0,
                oldest_operation_us: 0,
            }),
            cancellations: Vec::new(),
            done: Vec::new(),
            disk_done,
            disk_degraded,
            disk_quarantined: disk_quarantined.into_iter().collect(),
        })
    }
}

/// Peer push staging source: executor, disk layout, staging ring, slot size, and reserved pack slots.
pub type DiskPushSource = (Arc<Executor>, HostLayout, Arc<Memory>, usize, usize);

/// This rank's Disk tier: the executor and the replica's agreement.
pub struct DiskTier {
    /// Shared with the rank's peer pushes, which read into `ring`.
    executor: Arc<Executor>,
    ring: Option<Arc<Memory>>,
    push_pack_slots: usize,
    host: HostBuffer,
    host_owner: Option<Arc<dyn Any + Send + Sync>>,
    host_layout: HostLayout,
    disk_layout: HostLayout,
    /// Operations this rank finished since its last report; executor
    /// threads append to it.
    finished: Arc<Mutex<Vec<Completion>>>,
    /// Observes each operation's job, on a rank that reports metrics.
    job_metrics: Option<Arc<DiskJobMetrics>>,
    agreement: Agreement,
    jobs: BTreeMap<u64, JobId>,
    clock: Instant,
    /// When the metrics were last sampled, and whether Disk work was pending.
    metrics_sampled: Option<(Instant, bool)>,
}

impl DiskTier {
    /// Open the file and start the executor over the Host pool;
    /// `job_metrics` observes each operation's job.
    pub fn start(
        settings: &DiskSettings,
        job_metrics: Option<Arc<DiskJobMetrics>>,
    ) -> Result<Self, DiskError> {
        let alignment = ALIGNMENT;
        let host = settings.host;
        let aligned = |value: usize| value % alignment == 0;
        if !aligned(host.base) || host.len != settings.host_layout.bytes() {
            return Err(DiskError::Settings(format!(
                "the Host pool at {:#x}, {} bytes, is unaligned or does not match its layout ({} bytes)",
                host.base,
                host.len,
                settings.host_layout.bytes()
            )));
        }
        if settings.disk_layout.groups != settings.host_layout.groups
            || settings.disk_layout.lcm_block_bytes != settings.host_layout.lcm_block_bytes
        {
            return Err(DiskError::Settings(
                "the Disk pool must pack like the Host pool".to_owned(),
            ));
        }
        if !aligned(settings.host_layout.lcm_block_bytes)
            || settings
                .host_layout
                .groups
                .iter()
                .any(|group| !aligned(group.block_bytes))
        {
            return Err(DiskError::Settings(format!(
                "every Host block and parent must be a multiple of {alignment} bytes for direct I/O"
            )));
        }
        if (settings.disk_layout.bytes() as u64) > settings.file_bytes {
            return Err(DiskError::Settings(format!(
                "the {}-byte file is smaller than the {}-byte Disk pool",
                settings.file_bytes,
                settings.disk_layout.bytes()
            )));
        }
        let file = DiskFile::create(&settings.file, settings.file_bytes)?;
        let slot_bytes = push_slot_bytes(&settings.host_layout);
        let (ring_bytes, push_pack_slots) = staging_plan(slot_bytes, settings.push_ring_bytes)?;
        // Match the Host pool's backing page type for the peer-push staging
        // ring: when Host L2 uses explicit HugeTLB pages, backing the staging
        // ring with 2 MiB HugeTLB avoids normal-RAM pressure and eliminates
        // `IORING_REGISTER_BUFFERS` / RDMA 4K-page overhead, while falling
        // back cleanly to standard pages if the HugeTLB pool is exhausted.
        // Classify the Host pieces once (per 1 GiB piece so a mixed Host range
        // keeps ordinary pieces eligible for fixed registration) and pass the
        // known flags to `Executor` so `io_uring` startup does not scan
        // `/proc/self/smaps` a second time.
        let (ring, executor) = if ring_bytes > 0 {
            let host_pieces = ts_disk::classify_hugetlb_pieces(&[(host.base, host.len)])?;
            let host_has_hugetlb = host_pieces
                .iter()
                .any(|&(_, _, kind)| kind == ts_disk::HugeTlbKind::HugeTlb);
            let ring = Arc::new(
                if host_has_hugetlb {
                    Memory::map_prefer_hugetlb(ring_bytes)
                } else {
                    Memory::map(ring_bytes)
                }
                .map_err(|error| DiskError::Settings(format!("the push staging ring: {error}")))?,
            );
            let mut regions: Vec<(usize, usize, bool)> = host_pieces
                .into_iter()
                .map(|(start, len, kind)| (start, len, kind.skip_fixed_registration()))
                .collect();
            regions.push((ring.address(), ring.size(), ring.is_hugetlb()));
            let executor = Arc::new(Executor::start_with_skip_fixed_flags(
                file,
                &regions,
                settings.executor,
            )?);
            (Some(ring), executor)
        } else {
            let regions = [(host.base, host.len)];
            let executor = Arc::new(Executor::start(file, &regions, settings.executor)?);
            (None, executor)
        };
        executor.retain_until_retired(Arc::clone(&settings.host_owner));
        if let Some(ring) = &ring {
            // Keep the peer staging ring mapped until shutdown confirms every
            // worker exited and every kernel I/O retired.
            executor.retain_until_retired(Arc::clone(ring));
        }
        tracing::info!(
            file = %settings.file.display(),
            bytes = settings.file_bytes,
            backend = ?settings.executor.backend,
            uring_registration_mode = ?executor.stats().uring_registration_mode,
            push_ring_hugetlb = ring.as_ref().is_some_and(|ring| ring.is_hugetlb()),
            "Disk tier started"
        );
        Ok(Self {
            executor,
            ring,
            push_pack_slots,
            host,
            host_owner: Some(settings.host_owner.clone()),
            host_layout: settings.host_layout.clone(),
            disk_layout: settings.disk_layout.clone(),
            finished: Arc::new(Mutex::new(Vec::new())),
            job_metrics,
            agreement: Agreement {
                max_operations: settings.max_operations,
                operations: BTreeMap::new(),
            },
            jobs: BTreeMap::new(),
            clock: Instant::now(),
            metrics_sampled: None,
        })
    }

    /// Start `plan`'s Disk operations on this rank; none waits for I/O.
    /// Returns whether the plan had any.
    pub fn submit(&mut self, plan: &ExecutionPlan) -> Result<bool, DiskError> {
        let ops = plan.disk_ops();
        self.submit_operations(&ops)?;
        Ok(!ops.is_empty())
    }

    fn submit_operations(&mut self, ops: &[DiskOpView]) -> Result<(), DiskError> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.submit_operation(&ops[0]);
        }
        // Validate every operation in the batch first so a malformed operation
        // does not leave partial agreement registrations behind.
        let mut prepared = Vec::with_capacity(ops.len());
        for op in ops {
            prepared.push(self.prepare_operation(op)?);
        }
        // Register every operation atomically before staging completions or
        // submitting jobs, so any registration error rolls back cleanly.
        let mut registered_ops = Vec::with_capacity(prepared.len());
        for prep in &prepared {
            if let Err(error) = self.agreement.register(prep.op_id, prep.row_count) {
                for op_id in registered_ops {
                    self.agreement.unregister(op_id);
                }
                return Err(error);
            }
            registered_ops.push(prep.op_id);
        }
        let degraded = self.executor.degraded();
        let mut immediate = Vec::new();
        let mut pending_meta = Vec::with_capacity(prepared.len());
        let mut jobs = Vec::with_capacity(prepared.len());
        for prep in prepared {
            if degraded {
                immediate.push(completion_without_io(prep.op_id, prep.row_count, false));
                continue;
            }
            if prep.ios.is_empty() {
                immediate.push(completion_without_io(prep.op_id, prep.row_count, true));
                continue;
            }
            let callback = self.make_completion_callback(
                prep.op_id,
                prep.row_count,
                prep.name,
                prep.lanes,
                prep.ios.len(),
                prep.ios.iter().map(|io| io.len).sum(),
                prep.owned_rows,
            );
            pending_meta.push((prep.op_id, prep.row_count));
            jobs.push((
                Job {
                    direction: prep.direction,
                    ios: prep.ios,
                },
                callback,
            ));
        }
        if !jobs.is_empty() {
            match self.executor.submit_batch(jobs) {
                Ok(job_ids) => {
                    for ((op_id, _), job_id) in pending_meta.into_iter().zip(job_ids) {
                        self.jobs.insert(op_id, job_id);
                    }
                }
                Err(SubmitError::Closed) => {
                    self.executor.degrade();
                    // The executor was already closed: fail all operations in
                    // the batch without I/O consistently.
                    for completion in &mut immediate {
                        completion.done.success = false;
                    }
                    for (op_id, row_count) in pending_meta {
                        immediate.push(completion_without_io(op_id, row_count, false));
                    }
                }
                Err(error) => {
                    for op_id in registered_ops {
                        self.agreement.unregister(op_id);
                    }
                    return Err(error.into());
                }
            }
        }
        if !immediate.is_empty() {
            self.finished.lock().extend(immediate);
        }
        Ok(())
    }

    fn prepare_operation(&self, op: &DiskOpView) -> Result<PreparedDiskOp, DiskError> {
        // On a profile timeline: each operation from submission to report,
        // with the wait before its first request reached the kernel.
        static READS: Lanes = Lanes::new("Disk read");
        static WRITES: Lanes = Lanes::new("Disk write");
        if op.group_ids.len() != op.host_blocks.len() || op.group_ids.len() != op.disk_blocks.len()
        {
            return Err(DiskError::Operation("its columns disagree"));
        }
        let op_id = op.op_id;
        let row_count = op.group_ids.len();
        if !valid_row_count(row_count) {
            return Err(DiskError::Protocol("an operation has an invalid row count"));
        }
        let (direction, name, lanes) = match op.kind {
            DiskOpKind::Read => (Direction::Read, "read", &READS),
            DiskOpKind::Write => (Direction::Write, "write", &WRITES),
            _ => return Err(DiskError::Operation("its kind")),
        };
        let mut ios = Vec::with_capacity(op.group_ids.len());
        let mut owned_rows = Vec::with_capacity(op.group_ids.len());
        for row in 0..op.group_ids.len() {
            let group = op.group_ids[row];
            let host = self.host_layout.owned_range(group, op.host_blocks[row])?;
            let disk = self.disk_layout.owned_range(group, op.disk_blocks[row])?;
            match (host, disk) {
                (Some(host), Some(disk)) => {
                    owned_rows.push(row);
                    ios.push(Io {
                        file_offset: disk.offset as u64,
                        address: self.host.address(host),
                        len: host.size,
                    });
                }
                // Another owner's row of a page-sharded group.
                (None, None) => {}
                _ => {
                    return Err(DiskError::Operation(
                        "a row's Host and Disk blocks have different owners",
                    ))
                }
            }
        }
        Ok(PreparedDiskOp {
            op_id,
            row_count,
            direction,
            name,
            lanes,
            ios,
            owned_rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_completion_callback(
        &self,
        op_id: u64,
        row_count: usize,
        name: &'static str,
        lanes: &'static Lanes,
        rows: usize,
        bytes: usize,
        owned_rows: Vec<usize>,
    ) -> impl FnOnce(JobReport) + Send + 'static {
        let lane = lanes.hold();
        let begin_ns = profile::now_ns();
        let finished = self.finished.clone();
        let job_metrics = self.job_metrics.clone();
        move |report: JobReport| {
            let succeeded = report.outcome.is_ok();
            if let Err(error) = &report.outcome {
                tracing::warn!(op_id, %error, "Disk operation failed");
            }
            if let Some(metrics) = &job_metrics {
                metrics.observe(name, succeeded, report.queued, report.elapsed);
            }
            if let Some(lane) = lane {
                let end_ns = profile::now_ns();
                if let Some(queued) = report.queued {
                    let queued_ns = i64::try_from(queued.as_nanos()).unwrap_or(i64::MAX);
                    lane.record(
                        profile::HOST,
                        "queued".into(),
                        begin_ns,
                        begin_ns.saturating_add(queued_ns).min(end_ns),
                    );
                }
                let outcome = if succeeded { "" } else { ", failed" };
                lane.record(
                    profile::HOST,
                    format!(
                        "Disk {name} op {op_id}: {rows} blocks, {:.1} MiB{outcome}",
                        bytes as f64 / (1 << 20) as f64
                    )
                    .into(),
                    begin_ns,
                    end_ns,
                );
            }
            let failed_rows = owned_rows
                .into_iter()
                .zip(report.rows)
                .filter_map(|(row, outcome)| (outcome == RowOutcome::Failed).then_some(row))
                .collect();
            finished.lock().push(Completion {
                row_count,
                done: DiskDoneView {
                    op_id,
                    success: succeeded,
                    failed_rows,
                },
            });
        }
    }

    fn submit_operation(&mut self, op: &DiskOpView) -> Result<(), DiskError> {
        let prep = self.prepare_operation(op)?;
        self.agreement.register(prep.op_id, prep.row_count)?;
        if self.executor.degraded() {
            self.finish_without_io(prep.op_id, prep.row_count, false);
            return Ok(());
        }
        if prep.ios.is_empty() {
            self.finish_without_io(prep.op_id, prep.row_count, true);
            return Ok(());
        }
        let callback = self.make_completion_callback(
            prep.op_id,
            prep.row_count,
            prep.name,
            prep.lanes,
            prep.ios.len(),
            prep.ios.iter().map(|io| io.len).sum(),
            prep.owned_rows,
        );
        let submitted = self.executor.submit(
            Job {
                direction: prep.direction,
                ios: prep.ios,
            },
            callback,
        );
        match submitted {
            Ok(job) => {
                self.jobs.insert(prep.op_id, job);
            }
            Err(SubmitError::Closed) => {
                self.executor.degrade();
                self.finish_without_io(prep.op_id, prep.row_count, false);
            }
            Err(error) => {
                self.agreement.unregister(prep.op_id);
                return Err(error.into());
            }
        }
        Ok(())
    }

    fn finish_without_io(&self, op_id: u64, row_count: usize, success: bool) {
        self.finished
            .lock()
            .push(completion_without_io(op_id, row_count, success));
    }

    /// This round's report: the clock and operations that retired or lost
    /// any chance of retirement since the last round.
    pub fn report(&mut self) -> Vec<u8> {
        let broken = self.executor.broken();
        if broken {
            self.executor.cancel_queued();
        }
        let finished = std::mem::take(&mut *self.finished.lock());
        for completion in &finished {
            self.jobs.remove(&completion.done.op_id);
        }
        let mut quarantined = Vec::new();
        if broken {
            self.jobs.retain(|&op_id, &mut job| {
                if self.executor.job_unretired(job) {
                    quarantined.push(op_id);
                    false
                } else {
                    true
                }
            });
        }
        Report {
            now_us: i64::try_from(self.clock.elapsed().as_micros()).unwrap_or(i64::MAX),
            degraded: self.executor.degraded(),
            finished,
            quarantined,
        }
        .encode()
    }

    /// The round's agreement on every replica member's [`DiskTier::report`],
    /// in member order: the first member's clock, the permissions, and the
    /// operations every owner has now finished. Every member calls this
    /// every round.
    pub fn agree(
        &mut self,
        reports: &[Vec<u8>],
        allow_forward: bool,
        allow_storage: bool,
    ) -> Result<StorageRound, DiskError> {
        let round = self
            .agreement
            .agree(reports, allow_forward, allow_storage)?;
        if round.disk_degraded && !self.executor.degraded() {
            self.executor.degrade();
        }
        Ok(round)
    }

    /// The executor's queues and cumulative totals, as metrics.
    pub fn executor_stats(&self) -> DiskExecutorStats {
        let pressure = self.executor.pressure();
        let stats = self.executor.stats();
        DiskExecutorStats {
            queued_read_bytes: pressure.queued_read_bytes as f64,
            queued_write_bytes: pressure.queued_write_bytes as f64,
            inflight_bytes: pressure.inflight_bytes as f64,
            read_bytes: stats.read_bytes as f64,
            write_bytes: stats.write_bytes as f64,
            failed_jobs: stats.failed_jobs as f64,
            actual_bounce_io_bytes_total: stats.actual_bounce_io_bytes_total as f64,
        }
    }

    /// Whether to sample the metrics now: at most once a second, and
    /// whenever Disk work turns pending or idle.
    pub fn metrics_due(&mut self, pending: bool) -> bool {
        let due = match self.metrics_sampled {
            None => true,
            Some((at, was_pending)) => {
                at.elapsed() >= Duration::from_secs(1) || was_pending != pending
            }
        };
        if due {
            self.metrics_sampled = Some((Instant::now(), pending));
        }
        due
    }

    /// What this rank's peer pushes read from: the executor, the file's
    /// layout, the staging ring, its slot size and reserved pack slots. None without a ring.
    pub fn push_source(&self) -> Option<DiskPushSource> {
        self.ring.as_ref().map(|ring| {
            (
                self.executor.clone(),
                self.disk_layout.clone(),
                ring.clone(),
                push_slot_bytes(&self.host_layout),
                self.push_pack_slots,
            )
        })
    }

    /// Attach an ownership lease (for example the Python Host cache pool)
    /// that stays alive until the Disk executor confirms shutdown retirement.
    pub fn retain_until_retired(&self, lease: impl std::any::Any + Send + Sync + 'static) {
        self.executor.retain_until_retired(lease);
    }

    /// Cancel what is queued and wait for what runs to retire.
    pub fn close(&mut self, timeout: Duration) -> Result<(), ts_disk::CloseError> {
        let result = self.executor.close(timeout);
        if let Err(error) = &result {
            if !error.is_memory_safe_to_unmap() && !error.is_retryable() {
                // The executor could still reference either allocation.
                std::mem::forget(self.ring.take());
                std::mem::forget(self.host_owner.take());
            }
        }
        result
    }
}

impl Drop for DiskTier {
    fn drop(&mut self) {
        if Arc::strong_count(&self.executor) > 1 {
            match self.close(ts_disk::CLOSE_TIMEOUT) {
                Ok(()) => {}
                Err(error) if error.is_memory_safe_to_unmap() => {
                    tracing::warn!(%error, "Disk tier closed after a drained fault");
                }
                Err(error) => {
                    tracing::error!(%error, "retaining Disk buffers after executor close");
                }
            }
        }
    }
}

fn staging_plan(slot_bytes: usize, requested_bytes: usize) -> Result<(usize, usize), DiskError> {
    let coalesce = !std::env::var("TOKENSPEED_PEER_PUSH_COALESCE")
        .is_ok_and(|value| value == "0" || value.eq_ignore_ascii_case("false"));
    staging_plan_with_coalesce(slot_bytes, requested_bytes, coalesce)
}

fn staging_plan_with_coalesce(
    slot_bytes: usize,
    requested_bytes: usize,
    coalesce: bool,
) -> Result<(usize, usize), DiskError> {
    if requested_bytes == 0 {
        return Ok((0, 0));
    }
    let requested_slots = requested_bytes.div_ceil(slot_bytes);
    let (total_slots, pack_slots) = if !coalesce {
        (requested_slots, 0)
    } else if requested_slots == 1 {
        // Minimum ring when coalescing is enabled: 1 read slot + 1 pack slot.
        (2, 1)
    } else {
        // Carve pack slots out of the configured budget so mapped+registered
        // staging memory stays within `requested_bytes` (rounded to whole
        // slots), keeping at least as many read slots as pack slots.
        let pack_slots = (requested_slots / 2).min(crate::peer::push::MAX_PUSH_WORKERS);
        (requested_slots, pack_slots)
    };
    let ring_bytes = total_slots
        .checked_mul(slot_bytes)
        .ok_or_else(|| DiskError::Settings("peer staging ring size overflows".to_owned()))?;
    Ok((ring_bytes, pack_slots))
}

/// A push staging slot: the largest block, already a multiple of the
/// direct-I/O alignment (`DiskTier::start` checks), capped at one sub-chunk.
fn push_slot_bytes(layout: &HostLayout) -> usize {
    layout
        .groups
        .iter()
        .map(|group| group.block_bytes)
        .max()
        .unwrap_or(ALIGNMENT)
        .clamp(ALIGNMENT, crate::peer::push::PUSH_SUBCHUNK_BYTES)
}

/// The scheduler's Disk observations, as metrics.
pub fn scheduler_stats(stats: DiskStatsView) -> DiskSchedulerStats {
    DiskSchedulerStats {
        operations: stats.operations as f64,
        held_host_blocks: stats.held_host_blocks as f64,
        queued_cleanings: stats.queued_cleanings as f64,
        waiting_requests: stats.waiting_requests as f64,
        ready_requests: stats.ready_requests as f64,
        disk_blocks: stats.disk_blocks as f64,
        free_disk_parents: stats.free_disk_parents as f64,
        written_blocks: stats.written_blocks as f64,
        read_blocks: stats.read_blocks as f64,
        failed_reads: stats.failed_reads as f64,
        failed_writes: stats.failed_writes as f64,
        dropped_cleanings: stats.dropped_cleanings as f64,
        wait_timeouts: stats.wait_timeouts as f64,
        ready_expirations: stats.ready_expirations as f64,
    }
}

struct PreparedDiskOp {
    op_id: u64,
    row_count: usize,
    direction: Direction,
    name: &'static str,
    lanes: &'static Lanes,
    ios: Vec<Io>,
    owned_rows: Vec<usize>,
}

fn completion_without_io(op_id: u64, row_count: usize, success: bool) -> Completion {
    Completion {
        row_count,
        done: DiskDoneView {
            op_id,
            success,
            failed_rows: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(op_id: u64, success: bool, failed_rows: &[usize]) -> DiskDoneView {
        DiskDoneView {
            op_id,
            success,
            failed_rows: failed_rows.to_vec(),
        }
    }

    fn report(now_us: i64, degraded: bool, finished: &[DiskDoneView]) -> Vec<u8> {
        Report {
            now_us,
            degraded,
            finished: finished
                .iter()
                .map(|done| Completion {
                    row_count: 8,
                    done: done.clone(),
                })
                .collect(),
            quarantined: Vec::new(),
        }
        .encode()
    }

    #[test]
    fn agreement_waits_for_every_owner_and_unions_failures() {
        let mut agreement = Agreement {
            max_operations: 8,
            operations: BTreeMap::new(),
        };
        agreement.register(1, 8).unwrap();
        agreement.register(2, 8).unwrap();
        let first = agreement
            .agree(
                &[
                    report(5, true, &[done(1, false, &[1, 4])]),
                    report(9, false, &[]),
                ],
                true,
                true,
            )
            .unwrap();
        assert_eq!(first.tick.unwrap().now_us, 5, "the first member's clock");
        assert!(first.disk_degraded);
        assert!(first.disk_done.is_empty());
        let second = agreement
            .agree(
                &[
                    report(6, true, &[done(2, true, &[])]),
                    report(10, false, &[done(1, false, &[1, 3]), done(2, true, &[])]),
                ],
                true,
                true,
            )
            .unwrap();
        assert_eq!(
            second.disk_done,
            [done(1, false, &[1, 3, 4]), done(2, true, &[])]
        );
    }

    #[test]
    fn a_repeated_or_malformed_report_breaks_the_round() {
        let mut agreement = Agreement {
            max_operations: 8,
            operations: BTreeMap::new(),
        };
        agreement.register(3, 8).unwrap();
        let reports = [
            report(1, false, &[done(3, true, &[])]),
            report(1, false, &[]),
        ];
        agreement.agree(&reports, true, true).unwrap();
        assert!(agreement.agree(&reports, true, true).is_err());
        assert!(agreement.agree(&[vec![1, 2, 3]], true, true).is_err());
        assert!(Report::decode(&report(0, false, &[done(1, true, &[0])]), 8).is_none());
    }

    #[test]
    fn agreement_rejects_unknown_ids_mismatched_rows_and_late_duplicates() {
        let mut agreement = Agreement {
            max_operations: 2,
            operations: BTreeMap::new(),
        };
        agreement.register(1, 3).unwrap();
        let frame = |op_id, row_count| {
            Report {
                finished: vec![Completion {
                    row_count,
                    done: done(op_id, true, &[]),
                }],
                ..Report::default()
            }
            .encode()
        };
        for bytes in [frame(2, 3), frame(1, 2)] {
            assert!(matches!(
                agreement.agree(&[bytes], true, true),
                Err(DiskError::Protocol(_))
            ));
        }
        let correct = frame(1, 3);
        assert_eq!(
            agreement
                .agree(std::slice::from_ref(&correct), true, true)
                .unwrap()
                .disk_done,
            [done(1, true, &[])]
        );
        assert!(matches!(
            agreement.agree(&[correct], true, true),
            Err(DiskError::Protocol(_))
        ));
    }

    #[test]
    fn oversized_failure_list_is_rejected() {
        let mut wire = Writer::new();
        wire.i64(0);
        wire.flag(false);
        wire.count(1);
        wire.u64(1);
        wire.count(MAX_FAILED_ROWS + 1);
        wire.flag(false);
        wire.count(MAX_FAILED_ROWS + 1);
        for row in 0..=MAX_FAILED_ROWS {
            wire.count(row);
        }
        wire.count(0);
        assert!(Report::decode(&wire.finish(), 1).is_none());
    }

    #[test]
    fn a_quarantined_operation_can_share_a_round_with_a_healthy_ack() {
        let mut agreement = Agreement {
            max_operations: 2,
            operations: BTreeMap::new(),
        };
        agreement.register(1, 8).unwrap();
        agreement.register(2, 8).unwrap();
        let finish_other = done(2, true, &[]);
        let first = agreement
            .agree(
                &[
                    Report {
                        degraded: true,
                        quarantined: vec![1],
                        finished: vec![Completion {
                            row_count: 8,
                            done: finish_other.clone(),
                        }],
                        ..Report::default()
                    }
                    .encode(),
                    report(0, false, std::slice::from_ref(&finish_other)),
                ],
                true,
                true,
            )
            .unwrap();
        assert!(first.disk_degraded);
        assert_eq!(first.disk_quarantined, [1]);
        assert_eq!(first.disk_done, [finish_other]);
        let second = agreement
            .agree(
                &[report(1, true, &[]), report(1, true, &[done(1, true, &[])])],
                true,
                true,
            )
            .unwrap();
        assert!(second.disk_done.is_empty());
        assert!(second.disk_quarantined.is_empty());
    }

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn sharded_tier(push_ring_bytes: usize) -> (DiskTier, Scratch, Arc<Memory>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use ts_disk::Backend;
        use ts_l3::GroupLayout;

        static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);
        let file = Scratch(std::env::temp_dir().join(format!(
            "ts-control-disk-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed),
        )));
        let host = Arc::new(Memory::map(2 * ALIGNMENT).unwrap());
        let layout = HostLayout {
            groups: vec![GroupLayout {
                packing: 1,
                block_bytes: ALIGNMENT,
                shard_count: 2,
            }],
            lcm_block_bytes: ALIGNMENT,
            num_lcm_blocks: 2,
            owner_rank: 1,
            tp_rank: 1,
        };
        let tier = DiskTier::start(
            &DiskSettings {
                file: file.0.clone(),
                file_bytes: (2 * ALIGNMENT) as u64,
                executor: ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
                host: HostBuffer {
                    base: host.address(),
                    len: host.size(),
                },
                host_owner: host.clone(),
                host_layout: layout.clone(),
                disk_layout: layout,
                max_operations: 4,
                push_ring_bytes,
            },
            None,
        )
        .unwrap();
        (tier, file, host)
    }

    #[test]
    fn invalid_operations_leave_agreement_credit_available() {
        let (mut tier, _file, _) = sharded_tier(0);
        let mut op = DiskOpView {
            kind: DiskOpKind { repr: u8::MAX },
            op_id: 1,
            group_ids: vec![0],
            host_blocks: vec![1],
            disk_blocks: vec![1],
        };
        assert!(matches!(
            tier.submit_operation(&op),
            Err(DiskError::Operation("its kind"))
        ));

        op.kind = DiskOpKind::Read;
        op.disk_blocks[0] = 2;
        assert!(matches!(
            tier.submit_operation(&op),
            Err(DiskError::Operation(_))
        ));

        op.disk_blocks[0] = 0;
        tier.executor.degrade();
        assert!(matches!(
            tier.submit_operation(&op),
            Err(DiskError::Layout(_))
        ));

        op.disk_blocks[0] = 1;
        tier.submit_operation(&op).unwrap();
        let local = tier.report();
        assert_eq!(
            tier.agree(&[local], true, true).unwrap().disk_done,
            [done(1, false, &[])]
        );
    }

    #[test]
    fn report_retires_queued_operation_after_worker_exit() {
        use std::{sync::mpsc, thread};

        let (mut tier, _file, host) = sharded_tier(0);
        let (entered, running) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        tier.executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: host.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |report| {
                    entered.send(report.outcome).unwrap();
                    resume.recv_timeout(Duration::from_secs(5)).unwrap();
                    panic!("completion callback failed");
                },
            )
            .unwrap();
        assert_eq!(
            running.recv_timeout(Duration::from_secs(5)).unwrap(),
            Ok(())
        );
        tier.submit_operation(&DiskOpView {
            kind: DiskOpKind::Read,
            op_id: 1,
            group_ids: vec![0],
            host_blocks: vec![2],
            disk_blocks: vec![2],
        })
        .unwrap();
        assert_eq!(tier.executor.pressure().queued_read_bytes, ALIGNMENT as u64);
        release.send(()).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while !tier.executor.broken() {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        loop {
            let report = tier.report();
            let round = tier.agree(&[report], true, true).unwrap();
            assert!(round.disk_degraded);
            assert!(round.disk_quarantined.is_empty());
            if !round.disk_done.is_empty() {
                assert_eq!(round.disk_done, [done(1, false, &[])]);
                break;
            }
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        let report = tier.report();
        assert!(tier
            .agree(&[report], true, true)
            .unwrap()
            .disk_done
            .is_empty());
    }

    #[test]
    fn close_timeout_retains_host_and_staging_allocations() {
        check_close_retains_allocations(false);
    }

    #[test]
    fn cancellation_callback_panic_retains_host_and_staging_allocations() {
        check_close_retains_allocations(true);
    }

    fn check_close_retains_allocations(panic_on_cancel: bool) {
        use std::sync::mpsc;

        let (mut tier, _file, host) = sharded_tier(ALIGNMENT);
        let (executor, _, ring, _, _) = tier.push_source().unwrap();
        let host_buffer = Arc::downgrade(&host);
        let staging_buffer = Arc::downgrade(&ring);
        let (entered, running) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: host.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |report| {
                    entered.send(report.outcome).unwrap();
                    let _ = resume.recv_timeout(Duration::from_secs(5));
                },
            )
            .unwrap();
        assert_eq!(
            running.recv_timeout(Duration::from_secs(5)).unwrap(),
            Ok(())
        );
        let (cancelled, cancellation) = mpsc::channel();
        if panic_on_cancel {
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: ring.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| {
                        cancelled.send(report.outcome).unwrap();
                        panic!("cancellation callback panic");
                    },
                )
                .unwrap();
        }
        let timeout = if panic_on_cancel {
            Duration::from_millis(30)
        } else {
            Duration::ZERO
        };
        let start = Instant::now();
        let closed = tier.close(timeout);
        assert!(start.elapsed() >= timeout);
        assert_eq!(closed, Err(ts_disk::CloseError::TimedOut));
        if panic_on_cancel {
            assert_eq!(
                cancellation.try_recv().unwrap(),
                Err(ts_disk::IoError::Cancelled)
            );
        }
        // Dropping local references and DiskTier handles while the executor has
        // not yet confirmed retirement must keep both allocations alive.
        drop(host);
        drop(ring);
        tier.host_owner = None;
        tier.ring = None;
        assert!(host_buffer.upgrade().is_some());
        assert!(staging_buffer.upgrade().is_some());

        // Once the in-flight callback finishes, a retry confirms retirement
        // (or reports the sticky callback panic) and allows clean release.
        release.send(()).unwrap();
        let second = tier.close(Duration::from_secs(5));
        if panic_on_cancel {
            assert_eq!(second, Err(ts_disk::CloseError::CallbackPanic));
            assert!(second.unwrap_err().is_memory_safe_to_unmap());
        } else {
            assert_eq!(second, Ok(()));
        }
        drop(tier);
        drop(executor);
        assert!(host_buffer.upgrade().is_none());
        assert!(staging_buffer.upgrade().is_none());
    }

    #[test]
    fn owned_job_rows_keep_the_plan_indices_and_closed_submission_retires() {
        use std::{fs::OpenOptions, thread};

        let (mut tier, file, _) = sharded_tier(0);
        // Only row 1 belongs to this owner. A short read on it must not be
        // reported as row 0, the job-local index.
        OpenOptions::new()
            .write(true)
            .open(&file.0)
            .unwrap()
            .set_len(0)
            .unwrap();
        let mut op = DiskOpView {
            kind: DiskOpKind::Read,
            op_id: 3,
            group_ids: vec![0, 0, 0],
            host_blocks: vec![1, 2, 3],
            disk_blocks: vec![1, 2, 3],
        };
        tier.submit_operation(&op).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let local = Report::decode(&tier.report(), 8).unwrap();
            if !local.finished.is_empty() {
                assert_eq!(
                    local
                        .finished
                        .iter()
                        .map(|c| c.done.clone())
                        .collect::<Vec<_>>(),
                    [done(3, false, &[1])]
                );
                assert!(!local.degraded);
                break;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }

        // A closed executor can race with submission. Both the first
        // refusal and later submissions must report a normal failed completion.
        tier.close(Duration::from_secs(5)).unwrap();
        assert!(!tier.executor.degraded());
        for op_id in [4, 5] {
            op.op_id = op_id;
            tier.submit_operation(&op).unwrap();
            let local = Report::decode(&tier.report(), 8).unwrap();
            assert!(local.degraded);
            assert_eq!(
                local
                    .finished
                    .iter()
                    .map(|c| c.done.clone())
                    .collect::<Vec<_>>(),
                [done(op_id, false, &[])]
            );
        }
    }

    #[test]
    fn submit_operations_batches_multiple_ops_and_handles_closed_executor() {
        use std::thread;

        let (mut tier, _file, _host) = sharded_tier(0);
        // `sharded_tier(0)` has owner_rank = 1, shard_count = 2, num_lcm_blocks = 2,
        // so virtual blocks 2 and 4 belong to this rank (local blocks 1 and 2).
        let ops = [
            DiskOpView {
                op_id: 10,
                kind: DiskOpKind::Write,
                group_ids: vec![0],
                host_blocks: vec![2],
                disk_blocks: vec![2],
            },
            DiskOpView {
                op_id: 11,
                kind: DiskOpKind::Write,
                group_ids: vec![0],
                host_blocks: vec![4],
                disk_blocks: vec![4],
            },
        ];
        tier.submit_operations(&ops).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seen = Vec::new();
        while seen.len() < 2 {
            let local = Report::decode(&tier.report(), 8).unwrap();
            seen.extend(local.finished.into_iter().map(|c| c.done));
            if seen.len() < 2 {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
        }
        seen.sort_by_key(|d| d.op_id);
        assert_eq!(seen, [done(10, true, &[]), done(11, true, &[])]);

        // After closing the executor, a multi-op batch fails cleanly for every op.
        tier.close(Duration::from_secs(5)).unwrap();
        let closed_ops = [
            DiskOpView {
                op_id: 12,
                kind: DiskOpKind::Read,
                group_ids: vec![0],
                host_blocks: vec![2],
                disk_blocks: vec![2],
            },
            DiskOpView {
                op_id: 13,
                kind: DiskOpKind::Read,
                group_ids: vec![0],
                host_blocks: vec![4],
                disk_blocks: vec![4],
            },
        ];
        tier.submit_operations(&closed_ops).unwrap();
        let local = Report::decode(&tier.report(), 8).unwrap();
        assert!(local.degraded);
        let mut failed: Vec<_> = local.finished.into_iter().map(|c| c.done).collect();
        failed.sort_by_key(|d| d.op_id);
        assert_eq!(failed, [done(12, false, &[]), done(13, false, &[])]);
    }

    #[test]
    fn submit_operations_rolls_back_zero_owned_row_ops_on_registration_error() {
        let (mut tier, _file, _host) = sharded_tier(0);
        // Virtual block 1 belongs to rank 0 (zero owned rows on owner_rank = 1),
        // while virtual block 2 belongs to this rank. Reusing op_id = 20 fails
        // agreement registration on the second op and must roll back both
        // `agreement` and staged immediate completions.
        let unowned_op = DiskOpView {
            op_id: 20,
            kind: DiskOpKind::Write,
            group_ids: vec![0],
            host_blocks: vec![1],
            disk_blocks: vec![1],
        };
        let duplicate_op = DiskOpView {
            op_id: 20,
            kind: DiskOpKind::Write,
            group_ids: vec![0],
            host_blocks: vec![2],
            disk_blocks: vec![2],
        };
        assert!(matches!(
            tier.submit_operations(&[unowned_op.clone(), duplicate_op]),
            Err(DiskError::Protocol(_))
        ));
        assert!(tier.agreement.operations.is_empty());
        assert!(tier.finished.lock().is_empty());
        let local = Report::decode(&tier.report(), 8).unwrap();
        assert!(local.finished.is_empty());

        // `op_id = 20` is clean in `agreement` and can now be submitted normally.
        tier.submit_operation(&unowned_op).unwrap();
        let local = Report::decode(&tier.report(), 8).unwrap();
        assert_eq!(
            local
                .finished
                .into_iter()
                .map(|c| c.done)
                .collect::<Vec<_>>(),
            [done(20, true, &[])]
        );
        // Also verify a closed executor fails a mixed batch (unowned + owned) consistently.
        tier.close(Duration::from_secs(5)).unwrap();
        let mixed_closed = [
            DiskOpView {
                op_id: 21,
                kind: DiskOpKind::Read,
                group_ids: vec![0],
                host_blocks: vec![1],
                disk_blocks: vec![1],
            },
            DiskOpView {
                op_id: 22,
                kind: DiskOpKind::Read,
                group_ids: vec![0],
                host_blocks: vec![2],
                disk_blocks: vec![2],
            },
        ];
        tier.submit_operations(&mixed_closed).unwrap();
        let local = Report::decode(&tier.report(), 8).unwrap();
        assert!(local.degraded);
        let mut failed: Vec<_> = local.finished.into_iter().map(|c| c.done).collect();
        failed.sort_by_key(|d| d.op_id);
        assert_eq!(failed, [done(21, false, &[]), done(22, false, &[])]);
    }

    #[test]
    fn submit_operations_rolls_back_staged_completions_on_executor_validation_error() {
        use std::thread;

        let (mut tier, _file, _host) = sharded_tier(0);
        // Op 30 has zero owned rows on owner_rank = 1, so `submit_operations`
        // stages its immediate completion before invoking `executor.submit_batch`.
        // Op 31 has an owned row; pointing `tier.host.base` outside the registered
        // Host range makes `executor.submit_batch` fail after staging.
        let unowned_op = DiskOpView {
            op_id: 30,
            kind: DiskOpKind::Write,
            group_ids: vec![0],
            host_blocks: vec![1],
            disk_blocks: vec![1],
        };
        let owned_op = DiskOpView {
            op_id: 31,
            kind: DiskOpKind::Write,
            group_ids: vec![0],
            host_blocks: vec![2],
            disk_blocks: vec![2],
        };

        let original_base = tier.host.base;
        tier.host.base = original_base + tier.host.len;
        let err = tier
            .submit_operations(&[unowned_op.clone(), owned_op.clone()])
            .unwrap_err();
        tier.host.base = original_base;

        assert!(
            matches!(
                err,
                DiskError::Submit(ts_disk::SubmitError::Unregistered(_))
            ),
            "unexpected error: {err:?}"
        );
        // No staged completion may escape and both op IDs must be unregistered.
        assert!(tier.agreement.operations.is_empty());
        assert!(tier.jobs.is_empty());
        assert!(tier.finished.lock().is_empty());
        let local = Report::decode(&tier.report(), 8).unwrap();
        assert!(local.finished.is_empty());

        // Both op IDs can be submitted again once the Host range is valid.
        tier.submit_operations(&[unowned_op, owned_op]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seen = Vec::new();
        while seen.len() < 2 {
            let local = Report::decode(&tier.report(), 8).unwrap();
            seen.extend(local.finished.into_iter().map(|c| c.done));
            if seen.len() < 2 {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
        }
        seen.sort_by_key(|d| d.op_id);
        assert_eq!(seen, [done(30, true, &[]), done(31, true, &[])]);
    }

    #[test]
    fn reports_round_trip() {
        let finished = [done(7, true, &[]), done(u64::MAX, false, &[0, 5])];
        let bytes = report(-1, true, &finished);
        assert_eq!(
            Report::decode(&bytes, 8),
            Some(Report {
                now_us: -1,
                degraded: true,
                finished: finished
                    .iter()
                    .map(|done| Completion {
                        row_count: 8,
                        done: done.clone(),
                    })
                    .collect(),
                quarantined: Vec::new(),
            })
        );
    }

    #[test]
    fn staging_plan_respects_budget_and_pack_slot_minimums() {
        let slot = crate::peer::push::PUSH_SUBCHUNK_BYTES;
        let max_pack = crate::peer::push::MAX_PUSH_WORKERS;

        assert_eq!(staging_plan_with_coalesce(slot, 0, true).unwrap(), (0, 0));
        assert_eq!(staging_plan_with_coalesce(slot, 0, false).unwrap(), (0, 0));

        // 1-slot budget keeps the minimum 1 read + 1 pack slot when coalescing.
        assert_eq!(
            staging_plan_with_coalesce(slot, 1, true).unwrap(),
            (2 * slot, 1)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, slot, true).unwrap(),
            (2 * slot, 1)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, slot, false).unwrap(),
            (slot, 0)
        );

        // >= 2 slots carve pack slots from the configured budget without exceeding it.
        assert_eq!(
            staging_plan_with_coalesce(slot, 2 * slot, true).unwrap(),
            (2 * slot, 1)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, 3 * slot, true).unwrap(),
            (3 * slot, 1)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, 4 * slot, true).unwrap(),
            (4 * slot, 2)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, 32 * slot, true).unwrap(),
            (32 * slot, max_pack)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, 128 * slot, true).unwrap(),
            (128 * slot, max_pack)
        );
        assert_eq!(
            staging_plan_with_coalesce(slot, 128 * slot, false).unwrap(),
            (128 * slot, 0)
        );

        assert!(matches!(
            staging_plan_with_coalesce(ALIGNMENT, usize::MAX, true),
            Err(DiskError::Settings(_))
        ));
    }

    #[test]
    fn push_ring_matches_host_hugetlb_backing_and_reads_from_disk() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        };
        use ts_disk::{Backend, RegistrationMode};
        use ts_l3::GroupLayout;

        // Non-HugeTLB Host pool keeps a standard non-HugeTLB staging ring.
        let (mut ordinary_tier, _ordinary_file, _ordinary_host) = sharded_tier(ALIGNMENT);
        let (_, _, ordinary_ring, _, _) = ordinary_tier.push_source().unwrap();
        assert!(!ordinary_ring.is_hugetlb());
        ordinary_tier.close(Duration::from_secs(5)).unwrap();

        // HugeTLB Host pool selects a 2 MiB HugeTLB staging ring when a second
        // 2 MiB page is available (with underlying 2 MiB mapping larger than
        // logical size `2 * ALIGNMENT` and unregistered O_DIRECT on io_uring),
        // or cleanly falls back to standard pages if the Host mapping exhausted
        // the pool.
        let mut huge_host = match Memory::map_hugetlb(2 * ALIGNMENT) {
            Ok(mem) => mem,
            Err(error) => {
                eprintln!("skipping HugeTLB DiskTier check: 2 MiB HugeTLB unavailable ({error})");
                return;
            }
        };
        assert!(huge_host.is_hugetlb());
        let pattern: Vec<u8> = (0..ALIGNMENT)
            .map(|i| ((i * 37 + 5) & 0xff) as u8)
            .collect();
        huge_host.write_at(0, &pattern);
        let huge_host = Arc::new(huge_host);

        static NEXT_HUGE_FILE: AtomicUsize = AtomicUsize::new(0);
        let test_dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let file = Scratch(test_dir.join(format!(
            "ts-control-disk-hugetlb-{}-{}",
            std::process::id(),
            NEXT_HUGE_FILE.fetch_add(1, Ordering::Relaxed),
        )));
        let layout = HostLayout {
            groups: vec![GroupLayout {
                packing: 1,
                block_bytes: ALIGNMENT,
                shard_count: 1,
            }],
            lcm_block_bytes: ALIGNMENT,
            num_lcm_blocks: 2,
            owner_rank: 0,
            tp_rank: 0,
        };
        let mut tier = DiskTier::start(
            &DiskSettings {
                file: file.0.clone(),
                file_bytes: (2 * ALIGNMENT) as u64,
                executor: ExecutorConfig {
                    backend: Backend::IoUring,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
                host: HostBuffer {
                    base: huge_host.address(),
                    len: huge_host.size(),
                },
                host_owner: huge_host.clone(),
                host_layout: layout.clone(),
                disk_layout: layout,
                max_operations: 4,
                push_ring_bytes: 2 * ALIGNMENT,
            },
            None,
        )
        .unwrap();

        let (executor, _, ring, _, _) = tier.push_source().unwrap();
        assert_eq!(ring.size(), 2 * ALIGNMENT);
        assert_eq!(
            ts_disk::is_hugetlb_range(ring.address(), ring.size()),
            ring.is_hugetlb()
        );
        if ring.is_hugetlb() {
            assert_eq!(
                executor.stats().uring_registration_mode,
                RegistrationMode::Unregistered
            );
        } else {
            assert!(matches!(
                executor.stats().uring_registration_mode,
                RegistrationMode::Fixed | RegistrationMode::Unregistered
            ));
        }

        // Write from the HugeTLB Host pool to disk, then read into the HugeTLB
        // staging ring and verify byte-for-byte.
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: huge_host.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |report| {
                    let _ = tx.send(report.outcome);
                },
            )
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));

        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: ring.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |report| {
                    let _ = tx.send(report.outcome);
                },
            )
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));

        let mut got = vec![0u8; ALIGNMENT];
        ring.read_at(0, &mut got);
        assert_eq!(got, pattern);
        assert_eq!(executor.stats().actual_bounce_io_bytes_total, 0);
        tier.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn peer_push_start_still_rejects_zero_len_and_overflowing_host_buffer() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use ts_disk::Backend;
        use ts_l3::GroupLayout;

        let backing = Arc::new(Memory::map(2 * ALIGNMENT).unwrap());
        let layout = HostLayout {
            groups: vec![GroupLayout {
                packing: 1,
                block_bytes: ALIGNMENT,
                shard_count: 1,
            }],
            lcm_block_bytes: ALIGNMENT,
            num_lcm_blocks: 2,
            owner_rank: 0,
            tp_rank: 0,
        };
        static NEXT_INVALID_FILE: AtomicUsize = AtomicUsize::new(0);
        let test_dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let invalid_cases = [
            (
                HostBuffer {
                    base: backing.address(),
                    len: 0,
                },
                HostLayout {
                    num_lcm_blocks: 0,
                    ..layout.clone()
                },
            ),
            (
                HostBuffer {
                    base: usize::MAX - ALIGNMENT + 1,
                    len: 2 * ALIGNMENT,
                },
                layout.clone(),
            ),
        ];
        for backend in [Backend::Psync, Backend::IoUring] {
            for (host, host_layout) in &invalid_cases {
                let file = Scratch(test_dir.join(format!(
                    "ts-control-disk-invalid-host-{}-{}",
                    std::process::id(),
                    NEXT_INVALID_FILE.fetch_add(1, Ordering::Relaxed),
                )));
                let err = DiskTier::start(
                    &DiskSettings {
                        file: file.0.clone(),
                        file_bytes: (2 * ALIGNMENT) as u64,
                        executor: ExecutorConfig {
                            backend,
                            queue_depth: 2,
                            write_queue_depth: 1,
                            max_io_bytes: ALIGNMENT,
                            write_bytes_per_second: 1 << 30,
                        },
                        host: *host,
                        host_owner: backing.clone(),
                        host_layout: host_layout.clone(),
                        disk_layout: layout.clone(),
                        max_operations: 4,
                        push_ring_bytes: 2 * ALIGNMENT,
                    },
                    None,
                )
                .err()
                .expect("invalid host buffer must be rejected even with peer push enabled");
                assert!(
                    matches!(err, DiskError::Start(ts_disk::StartError::Memory(_))),
                    "unexpected error for {backend:?} / {host:?}: {err:?}"
                );
            }
        }
    }
}
