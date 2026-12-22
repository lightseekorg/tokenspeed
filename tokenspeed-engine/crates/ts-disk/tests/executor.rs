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

//! The executor against a real file with direct I/O, through both backends.
//! The file lives under `TS_DISK_TEST_DIR`, or the temporary directory,
//! which must be on a file system that supports `O_DIRECT` (not tmpfs).

use std::{
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};

use ts_disk::{
    Backend, Direction, DiskFile, Executor, ExecutorConfig, Io, IoError, Job, JobReport, Memory,
    RowOutcome, SubmitError, ALIGNMENT,
};

const FILE_BYTES: u64 = 1 << 20;

/// A file removed when the test ends.
struct ScratchFile(PathBuf);

impl ScratchFile {
    fn new(name: &str) -> Self {
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        Self(dir.join(format!("ts-disk-{}-{name}", std::process::id())))
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn config(backend: Backend) -> ExecutorConfig {
    ExecutorConfig {
        backend,
        queue_depth: 8,
        write_queue_depth: 4,
        max_io_bytes: 4 * ALIGNMENT,
        write_bytes_per_second: 1 << 30,
    }
}

fn start(scratch: &ScratchFile, memory: &Memory, config: ExecutorConfig) -> Executor {
    let file = DiskFile::create(&scratch.0, FILE_BYTES).expect("a direct-I/O file");
    Executor::start(file, &[(memory.address(), memory.size())], config).expect("an executor")
}

/// Run `job` and wait for its outcome.
fn run(executor: &Executor, job: Job) -> Result<(), IoError> {
    let (tx, rx) = mpsc::channel();
    executor
        .submit(job, move |report: JobReport| {
            tx.send(report.outcome).unwrap()
        })
        .expect("a valid job");
    rx.recv_timeout(Duration::from_secs(30))
        .expect("the job reports")
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn round_trip(backend: Backend, name: &str) {
    let scratch = ScratchFile::new(name);
    let mut memory = Memory::map(16 * ALIGNMENT).unwrap();
    let executor = start(&scratch, &memory, config(backend));
    // Two ranges, one longer than the largest request.
    let first = pattern(6 * ALIGNMENT, 1);
    let second = pattern(2 * ALIGNMENT, 7);
    memory.write_at(0, &first);
    memory.write_at(8 * ALIGNMENT, &second);
    let base = memory.address();
    let ios = vec![
        Io {
            file_offset: 3 * ALIGNMENT as u64,
            address: base,
            len: first.len(),
        },
        Io {
            file_offset: 100 * ALIGNMENT as u64,
            address: base + 8 * ALIGNMENT,
            len: second.len(),
        },
    ];
    run(
        &executor,
        Job {
            direction: Direction::Write,
            ios: ios.clone(),
        },
    )
    .unwrap();
    memory.write_at(0, &vec![0; memory.size()]);
    run(
        &executor,
        Job {
            direction: Direction::Read,
            ios,
        },
    )
    .unwrap();
    let mut read = vec![0; first.len()];
    memory.read_at(0, &mut read);
    assert_eq!(read, first);
    let mut read = vec![0; second.len()];
    memory.read_at(8 * ALIGNMENT, &mut read);
    assert_eq!(read, second);
    let stats = executor.stats();
    assert_eq!((stats.read_jobs, stats.write_jobs), (1, 1));
    assert_eq!(stats.read_bytes, (first.len() + second.len()) as u64);
}

#[test]
fn bytes_round_trip_through_io_uring() {
    round_trip(Backend::IoUring, "uring-round-trip");
}

#[test]
fn bytes_round_trip_through_threads() {
    round_trip(Backend::Psync, "psync-round-trip");
}

#[test]
fn ranges_that_are_unaligned_unregistered_or_past_the_file_are_refused() {
    let scratch = ScratchFile::new("refused");
    let memory = Memory::map(4 * ALIGNMENT).unwrap();
    let executor = start(&scratch, &memory, config(Backend::Psync));
    let base = memory.address();
    let submit = |io: Io| {
        executor.submit(
            Job {
                direction: Direction::Read,
                ios: vec![io],
            },
            |_| {},
        )
    };
    let unaligned = Io {
        file_offset: 512,
        address: base,
        len: ALIGNMENT,
    };
    assert_eq!(submit(unaligned), Err(SubmitError::Misaligned(unaligned)));
    let past = Io {
        file_offset: FILE_BYTES,
        address: base,
        len: ALIGNMENT,
    };
    assert_eq!(submit(past), Err(SubmitError::PastFile(past)));
    let outside = Io {
        file_offset: 0,
        address: base + 2 * ALIGNMENT,
        len: 4 * ALIGNMENT,
    };
    assert_eq!(submit(outside), Err(SubmitError::Unregistered(outside)));
    assert_eq!(
        executor.submit(
            Job {
                direction: Direction::Read,
                ios: Vec::new(),
            },
            |_| {},
        ),
        Err(SubmitError::Empty)
    );
}

#[test]
fn writes_reach_the_file_no_faster_than_the_budget() {
    let scratch = ScratchFile::new("paced");
    let memory = Memory::map(80 * ALIGNMENT).unwrap();
    // 1 MiB/s with 64 KiB requests: the burst is one request, so the other
    // 256 KiB take at least a quarter of a second.
    let executor = start(
        &scratch,
        &memory,
        ExecutorConfig {
            max_io_bytes: 16 * ALIGNMENT,
            write_bytes_per_second: 1 << 20,
            ..config(Backend::IoUring)
        },
    );
    let started = Instant::now();
    run(
        &executor,
        Job {
            direction: Direction::Write,
            ios: vec![Io {
                file_offset: 0,
                address: memory.address(),
                len: 80 * ALIGNMENT,
            }],
        },
    )
    .unwrap();
    assert!(started.elapsed() >= Duration::from_millis(240));
}

#[test]
fn a_cancelled_write_issues_nothing_more() {
    let scratch = ScratchFile::new("cancelled");
    let mut memory = Memory::map(3 * ALIGNMENT).unwrap();
    memory.write_at(0, &pattern(3 * ALIGNMENT, 3));
    // One page per second: after the first, each request waits a second.
    let executor = start(
        &scratch,
        &memory,
        ExecutorConfig {
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: ALIGNMENT as u64,
            ..config(Backend::IoUring)
        },
    );
    let (tx, rx) = mpsc::channel();
    let job = executor
        .submit(
            Job {
                direction: Direction::Write,
                ios: vec![Io {
                    file_offset: 0,
                    address: memory.address(),
                    len: 3 * ALIGNMENT,
                }],
            },
            move |report: JobReport| tx.send(report.outcome).unwrap(),
        )
        .unwrap();
    executor.cancel(job);
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(30)).unwrap(),
        Err(IoError::Cancelled)
    );
    // The last two pages never reached the file: reading them back gives
    // the zeros it was allocated with.
    memory.write_at(0, &vec![0xff; 2 * ALIGNMENT]);
    run(
        &executor,
        Job {
            direction: Direction::Read,
            ios: vec![Io {
                file_offset: ALIGNMENT as u64,
                address: memory.address(),
                len: 2 * ALIGNMENT,
            }],
        },
    )
    .unwrap();
    let mut read = vec![0xff; 2 * ALIGNMENT];
    memory.read_at(0, &mut read);
    assert!(read.iter().all(|&byte| byte == 0));
    assert_eq!(executor.stats().cancelled_jobs, 1);
}

#[test]
fn a_write_held_by_the_budget_reports_the_wait_as_queued() {
    let scratch = ScratchFile::new("budget-wait");
    let memory = Memory::map(2 * ALIGNMENT).unwrap();
    // The budget passes one page at once, then one every 1/16 s.
    let executor = start(
        &scratch,
        &memory,
        ExecutorConfig {
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: 16 * ALIGNMENT as u64,
            ..config(Backend::Psync)
        },
    );
    let (tx, rx) = mpsc::channel();
    for page in 0..2 {
        let tx = tx.clone();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: (page * ALIGNMENT) as u64,
                        address: memory.address() + page * ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                move |report: JobReport| tx.send(report).unwrap(),
            )
            .unwrap();
    }
    let reports: Vec<JobReport> = (0..2)
        .map(|_| rx.recv_timeout(Duration::from_secs(30)).unwrap())
        .collect();
    assert!(reports.iter().all(|report| report.outcome.is_ok()));
    for report in &reports {
        let queued = report.queued.expect("an issued job");
        assert!(queued <= report.elapsed);
    }
    let waited = reports
        .iter()
        .filter_map(|report| report.queued)
        .max()
        .unwrap();
    assert!(waited >= Duration::from_millis(50), "waited {waited:?}");
}

#[test]
fn closing_cancels_queued_jobs_and_refuses_new_ones() {
    let scratch = ScratchFile::new("closing");
    let memory = Memory::map(4 * ALIGNMENT).unwrap();
    let executor = start(
        &scratch,
        &memory,
        ExecutorConfig {
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: ALIGNMENT as u64,
            ..config(Backend::Psync)
        },
    );
    let (tx, rx) = mpsc::channel();
    executor
        .submit(
            Job {
                direction: Direction::Write,
                ios: vec![Io {
                    file_offset: 0,
                    address: memory.address(),
                    len: 4 * ALIGNMENT,
                }],
            },
            move |report: JobReport| tx.send(report.outcome).unwrap(),
        )
        .unwrap();
    executor.close(Duration::from_secs(30)).unwrap();
    assert_eq!(rx.try_recv().unwrap(), Err(IoError::Cancelled));
    assert_eq!(
        executor.submit(
            Job {
                direction: Direction::Read,
                ios: vec![Io {
                    file_offset: 0,
                    address: memory.address(),
                    len: ALIGNMENT,
                }],
            },
            |_| {},
        ),
        Err(SubmitError::Closed)
    );
}

#[test]
fn submit_batch_round_trips_both_backends() {
    for backend in [Backend::Psync, Backend::IoUring] {
        let scratch = ScratchFile::new(&format!("batch-roundtrip-{backend:?}"));
        let mut memory = Memory::map(8 * ALIGNMENT).unwrap();
        let executor = start(&scratch, &memory, config(backend));
        for page in 0..4 {
            let fill = (page as u8).wrapping_mul(37).wrapping_add(11);
            memory.write_at(page * ALIGNMENT, &vec![fill; ALIGNMENT]);
        }

        let (write_tx, write_rx) = mpsc::channel();
        let write_ids = executor
            .submit_batch((0..4).map(|page| {
                let tx = write_tx.clone();
                (
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: (page * ALIGNMENT) as u64,
                            address: memory.address() + page * ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report: JobReport| tx.send((page, report.outcome)).unwrap(),
                )
            }))
            .unwrap();
        assert_eq!(write_ids.len(), 4);
        for _ in 0..4 {
            let (_, outcome) = write_rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(outcome, Ok(()));
        }

        let (read_tx, read_rx) = mpsc::channel();
        let read_ids = executor
            .submit_batch((0..4).map(|page| {
                let tx = read_tx.clone();
                (
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: (page * ALIGNMENT) as u64,
                            address: memory.address() + (page + 4) * ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report: JobReport| tx.send((page, report.outcome)).unwrap(),
                )
            }))
            .unwrap();
        assert_eq!(read_ids.len(), 4);
        for _ in 0..4 {
            let (_, outcome) = read_rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(outcome, Ok(()));
        }

        let mut actual = vec![0u8; ALIGNMENT];
        for page in 0..4 {
            let fill = (page as u8).wrapping_mul(37).wrapping_add(11);
            memory.read_at((page + 4) * ALIGNMENT, &mut actual);
            assert_eq!(actual, vec![fill; ALIGNMENT]);
        }
        executor.close(Duration::from_secs(30)).unwrap();
    }
}

#[test]
fn submit_batch_validates_atomically_and_handles_empty_and_closed() {
    let scratch = ScratchFile::new("batch-validate");
    let memory = Memory::map(4 * ALIGNMENT).unwrap();
    let executor = start(&scratch, &memory, config(Backend::Psync));

    let empty_ids = executor
        .submit_batch(std::iter::empty::<(Job, fn(JobReport))>())
        .unwrap();
    assert!(empty_ids.is_empty());

    let bad = Io {
        file_offset: 0,
        address: memory.address() + 1,
        len: ALIGNMENT,
    };
    let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ran_cb = ran.clone();
    let err = executor
        .submit_batch([
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: memory.address(),
                        len: ALIGNMENT,
                    }],
                },
                Box::new(move |_| {
                    ran_cb.store(true, std::sync::atomic::Ordering::SeqCst);
                }) as Box<dyn FnOnce(JobReport) + Send>,
            ),
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![bad],
                },
                Box::new(|_| {}) as Box<dyn FnOnce(JobReport) + Send>,
            ),
        ])
        .unwrap_err();
    assert_eq!(err, SubmitError::Misaligned(bad));
    assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(executor.stats().read_jobs, 0);

    executor.close(Duration::from_secs(30)).unwrap();
    assert!(executor
        .submit_batch(std::iter::empty::<(Job, fn(JobReport))>())
        .unwrap()
        .is_empty());
    assert_eq!(
        executor.submit_batch([(
            Job {
                direction: Direction::Read,
                ios: vec![Io {
                    file_offset: 0,
                    address: memory.address(),
                    len: ALIGNMENT,
                }],
            },
            |_| {},
        )]),
        Err(SubmitError::Closed)
    );
}

#[test]
fn submit_batch_wakes_multiple_parked_psync_workers_and_supports_cancel() {
    let scratch = ScratchFile::new("batch-wake-cancel");
    let memory = Memory::map(4 * ALIGNMENT).unwrap();
    let executor = start(
        &scratch,
        &memory,
        ExecutorConfig {
            queue_depth: 2,
            write_queue_depth: 2,
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: ALIGNMENT as u64,
            ..config(Backend::Psync)
        },
    );

    // Two concurrent read callbacks block on a 2-thread barrier; only succeeds
    // if one submit_batch wake-up wakes both parked psync workers.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (done_tx, done_rx) = mpsc::channel();
    executor
        .submit_batch((0..2).map(|page| {
            let barrier = barrier.clone();
            let tx = done_tx.clone();
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: (page * ALIGNMENT) as u64,
                        address: memory.address() + page * ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                move |report: JobReport| {
                    barrier.wait();
                    tx.send(report.outcome).unwrap();
                },
            )
        }))
        .unwrap();
    for _ in 0..2 {
        assert_eq!(
            done_rx.recv_timeout(Duration::from_secs(30)).unwrap(),
            Ok(())
        );
    }

    // Batch-submitted writes can be cancelled individually or on close.
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let ids = executor
        .submit_batch((0..3).map(|page| {
            let tx = cancel_tx.clone();
            (
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: (page * ALIGNMENT) as u64,
                        address: memory.address() + page * ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                move |report: JobReport| tx.send((page, report.outcome)).unwrap(),
            )
        }))
        .unwrap();
    executor.cancel(ids[2]);
    executor.close(Duration::from_secs(30)).unwrap();
    let mut outcomes = std::collections::HashMap::new();
    for _ in 0..3 {
        let (page, outcome) = cancel_rx.recv_timeout(Duration::from_secs(30)).unwrap();
        outcomes.insert(page, outcome);
    }
    assert_eq!(outcomes.get(&2), Some(&Err(IoError::Cancelled)));
}

#[test]
fn multi_row_split_reads_isolate_eof_fault_across_backends() {
    let mib = 1 << 20;
    let row_bytes = 2 * mib;
    let data_bytes = 3 * row_bytes + 2 * ALIGNMENT;
    let io = |file_offset: usize, address: usize, len: usize| Io {
        file_offset: file_offset as u64,
        address,
        len,
    };

    for backend in [Backend::IoUring, Backend::Psync] {
        let scratch = ScratchFile::new(&format!("multi-row-split-fault-isolation-{backend:?}"));
        let file = DiskFile::create(&scratch.0, data_bytes as u64).expect("a direct-I/O file");
        let mut memory = Memory::map(data_bytes).unwrap();
        let base = memory.address();
        let executor = Executor::start(
            file,
            &[(base, memory.size())],
            ExecutorConfig {
                backend,
                queue_depth: 16,
                write_queue_depth: 8,
                max_io_bytes: row_bytes,
                write_bytes_per_second: 1 << 30,
            },
        )
        .expect("an executor");

        let expected = pattern(data_bytes, 41);
        memory.write_at(0, &expected);
        run(
            &executor,
            Job {
                direction: Direction::Write,
                ios: vec![io(0, base, data_bytes)],
            },
        )
        .unwrap();

        // Truncate to `3 MiB + 4 KiB` so Row 1 (`[2..4 MiB)`) hits short EOF on its
        // second 1 MiB chunk while sibling Rows 0, 2, and contiguous 4 KiB Rows 3 & 4
        // lie completely before EOF.
        let eof_split = row_bytes + mib;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap()
            .set_len((eof_split + ALIGNMENT) as u64)
            .unwrap();
        memory.write_at(0, &vec![0u8; data_bytes]);

        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![
                        io(0, base, row_bytes),
                        io(row_bytes, base + row_bytes, row_bytes),
                        io(mib, base + 2 * row_bytes, row_bytes),
                        io(0, base + 3 * row_bytes, ALIGNMENT),
                        io(ALIGNMENT, base + 3 * row_bytes + ALIGNMENT, ALIGNMENT),
                    ],
                },
                move |report| tx.send(report).unwrap(),
            )
            .unwrap();
        let eof_rep = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(
            eof_rep.outcome,
            Err(IoError::Short {
                expected: mib,
                done: ALIGNMENT,
                eof: true,
            })
        );
        assert!(!executor.degraded());
        assert_eq!(eof_rep.rows[1], RowOutcome::Failed);

        let mut actual = vec![0u8; data_bytes];
        memory.read_at(0, &mut actual);
        if backend == Backend::IoUring {
            assert_eq!(
                eof_rep.rows,
                [
                    RowOutcome::Ok,
                    RowOutcome::Failed,
                    RowOutcome::Ok,
                    RowOutcome::Ok,
                    RowOutcome::Ok,
                ]
            );
            assert_eq!(&actual[..eof_split], &expected[..eof_split]);
            assert_eq!(
                &actual[2 * row_bytes..3 * row_bytes],
                &expected[mib..mib + row_bytes]
            );
            assert_eq!(
                &actual[3 * row_bytes..3 * row_bytes + 2 * ALIGNMENT],
                &expected[..2 * ALIGNMENT]
            );
        } else {
            for idx in [0, 2, 3, 4] {
                assert_ne!(eof_rep.rows[idx], RowOutcome::Failed);
            }
            if eof_rep.rows[0] == RowOutcome::Ok {
                assert_eq!(&actual[..row_bytes], &expected[..row_bytes]);
            }
            if eof_rep.rows[2] == RowOutcome::Ok {
                assert_eq!(
                    &actual[2 * row_bytes..3 * row_bytes],
                    &expected[mib..mib + row_bytes]
                );
            }
        }
        executor.close(Duration::from_secs(30)).unwrap();
    }
}

#[test]
fn coalesced_reads_isolate_eof_fault_across_backends() {
    let mib = 1 << 20;
    let block = 16 * 1024;
    let rows_per_mib = mib / block;
    let total_bytes = 4 * mib;
    let total_rows = 4 * rows_per_mib;
    let io = |file_offset: usize, address: usize, len: usize| Io {
        file_offset: file_offset as u64,
        address,
        len,
    };
    let submit_report = |executor: &Executor, job: Job| {
        let (tx, rx) = mpsc::channel();
        executor
            .submit(job, move |rep| tx.send(rep).unwrap())
            .unwrap();
        rx.recv_timeout(Duration::from_secs(30)).unwrap()
    };

    for backend in [Backend::IoUring, Backend::Psync] {
        let scratch = ScratchFile::new(&format!("coalesced-fault-isolation-{backend:?}"));
        let file = DiskFile::create(&scratch.0, total_bytes as u64).expect("a direct-I/O file");
        let mut memory = Memory::map(total_bytes).unwrap();
        let base = memory.address();
        let executor = Executor::start(
            file,
            &[(base, memory.size())],
            ExecutorConfig {
                backend,
                queue_depth: 8,
                write_queue_depth: 4,
                max_io_bytes: total_bytes,
                write_bytes_per_second: 1 << 30,
            },
        )
        .expect("an executor");

        let expected = pattern(total_bytes, 67);
        memory.write_at(0, &expected);
        let all_ios: Vec<_> = (0..total_rows)
            .map(|i| io(i * block, base + i * block, block))
            .collect();

        // 1. Coalesced 4 MiB write & 4 x 1 MiB read round-trip through `Executor::submit`.
        let w_rep = submit_report(
            &executor,
            Job {
                direction: Direction::Write,
                ios: all_ios.clone(),
            },
        );
        assert_eq!(w_rep.outcome, Ok(()));
        assert_eq!(w_rep.rows, vec![RowOutcome::Ok; total_rows]);

        memory.write_at(0, &vec![0u8; total_bytes]);
        let r_rep = submit_report(
            &executor,
            Job {
                direction: Direction::Read,
                ios: all_ios,
            },
        );
        assert_eq!(r_rep.outcome, Ok(()));
        assert_eq!(r_rep.rows, vec![RowOutcome::Ok; total_rows]);
        let mut actual = vec![0u8; total_bytes];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, expected);

        // 2. Truncate inside a coalesced 1 MiB read (`64 x 16 KiB`): prefix rows
        // succeed with exact payload bytes while EOF rows fail.
        let bad_row = rows_per_mib / 2;
        let bad_off = bad_row * block;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap()
            .set_len((bad_off + ALIGNMENT) as u64)
            .unwrap();
        memory.write_at(0, &vec![0u8; mib]);
        let one_mib_ios: Vec<_> = (0..rows_per_mib)
            .map(|i| io(i * block, base + i * block, block))
            .collect();
        let eof_rep = submit_report(
            &executor,
            Job {
                direction: Direction::Read,
                ios: one_mib_ios,
            },
        );
        assert!(matches!(
            eof_rep.outcome,
            Err(IoError::Short { eof: true, .. })
        ));
        assert!(!executor.degraded());
        let want_eof: Vec<_> = (0..rows_per_mib)
            .map(|r| {
                if r < bad_row {
                    RowOutcome::Ok
                } else {
                    RowOutcome::Failed
                }
            })
            .collect();
        assert_eq!(eof_rep.rows, want_eof);
        let mut actual = vec![0u8; mib];
        memory.read_at(0, &mut actual);
        assert_eq!(&actual[..bad_off], &expected[..bad_off]);
        executor.close(Duration::from_secs(30)).unwrap();
    }
}

#[test]
#[allow(unsafe_code)]
fn uring_keeps_dontfork_pages_across_fork_and_closes_twice() {
    let scratch = ScratchFile::new("uring-fork");
    let mut memory = Memory::map(2 * ALIGNMENT).unwrap();
    let executor = start(&scratch, &memory, config(Backend::IoUring));
    let flags = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let address = memory.address();
    let mut in_mapping = false;
    let flag_line = flags
        .lines()
        .find(|line| {
            if let Some((start, end)) = line
                .split_whitespace()
                .next()
                .and_then(|range| range.split_once('-'))
            {
                if let (Ok(start), Ok(end)) = (
                    usize::from_str_radix(start, 16),
                    usize::from_str_radix(end, 16),
                ) {
                    in_mapping = (start..end).contains(&address);
                }
            }
            in_mapping && line.starts_with("VmFlags:")
        })
        .expect("mapping flags");
    assert!(flag_line.split_whitespace().any(|flag| flag == "dc"));

    // SAFETY: the child invokes only mincore and _exit.
    let child = unsafe { libc::fork() };
    assert!(child >= 0);
    if child == 0 {
        let mut residency = 0;
        // SAFETY: `residency` holds the one page `mincore` reports for
        // `ALIGNMENT` bytes; `_exit` skips the parent's atexit handlers.
        unsafe {
            let rc = libc::mincore(address as *mut libc::c_void, ALIGNMENT, &mut residency);
            libc::_exit(i32::from(rc != -1));
        }
    }
    let source = pattern(ALIGNMENT, 11);
    memory.write_at(0, &source);
    for (direction, offset) in [(Direction::Write, 0), (Direction::Read, ALIGNMENT)] {
        run(
            &executor,
            Job {
                direction,
                ios: vec![Io {
                    file_offset: 0,
                    address: address + offset,
                    len: ALIGNMENT,
                }],
            },
        )
        .unwrap();
    }
    let mut actual = vec![0; ALIGNMENT];
    memory.read_at(ALIGNMENT, &mut actual);
    assert_eq!(actual, source);
    let mut status = 0;
    // SAFETY: wait for the child created by this test.
    assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
    assert_eq!(status, 0);
    let stats = executor.stats();
    assert_eq!(stats.actual_bounce_io_bytes_total, 0);
    executor.close(Duration::from_secs(5)).unwrap();
    executor.close(Duration::ZERO).unwrap();
}
