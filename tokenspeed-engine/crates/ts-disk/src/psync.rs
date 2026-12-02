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

//! The thread-pool backend, for hosts whose policy refuses io_uring: each
//! of `queue_depth` threads issues one blocking `pread`/`pwrite` at a time.

use std::{
    io,
    os::fd::RawFd,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};

use crate::{
    dispatch::{self, Chunk, Shared},
    executor::{Direction, IoError},
    file::{short_io, DiskFile, ALIGNMENT},
    memory::Memory,
};

/// Upper bound on transient retries per chunk so a broken device cannot
/// livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

static LOGGED_BOUNCE_FALLBACK: AtomicBool = AtomicBool::new(false);

/// Per-piece O_DIRECT capability discovered on the first I/O against each
/// registered piece (`Chunk::buffer`):
/// - `Unknown`: not yet probed on this worker.
/// - `Direct`: raw `pread`/`pwrite` succeeded; any later `EFAULT` propagates as
///   `IoError::Os(EFAULT)` without touching the caller address.
/// - `Bounce`: the piece's first raw `O_DIRECT` I/O returned `EFAULT` (e.g.
///   device-pinned `VM_PFNMAP`/`VM_IO` host memory registered via
///   `Executor::start`); stage subsequent chunks for this piece through the
///   worker's anonymous mmap bounce buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceIoState {
    Unknown,
    Direct,
    Bounce,
}

pub(crate) fn run(shared: &Shared, file: &DiskFile, max_io_bytes: usize) {
    let mut bounce: Option<Memory> = None;
    let mut piece_states: Vec<PieceIoState> = Vec::new();
    run_with_transfer(shared, |chunk| {
        transfer(
            file.raw_fd(),
            chunk,
            &mut bounce,
            &mut piece_states,
            max_io_bytes,
        )
    });
}

fn run_with_transfer(shared: &Shared, mut transfer: impl FnMut(Chunk) -> Result<(), IoError>) {
    loop {
        let chunk = {
            let mut queues = shared.queues.lock();
            loop {
                if let Some(chunk) = queues.next(shared.limits) {
                    break chunk;
                }
                if queues.broken() || (queues.closing() && queues.drained()) {
                    return;
                }
                shared.work.wait(&mut queues);
            }
        };
        let inflight = InFlight {
            shared,
            chunk: Some(chunk),
        };
        inflight.finish(transfer(chunk));
    }
}

struct InFlight<'a> {
    shared: &'a Shared,
    chunk: Option<Chunk>,
}

impl InFlight<'_> {
    fn finish(mut self, result: Result<(), IoError>) {
        let mut finished = Vec::new();
        let chunk = self.chunk.take().expect("the worker owns this chunk");
        self.shared
            .queues
            .lock()
            .finish(chunk, result, &mut finished);
        self.shared.work.notify_all();
        dispatch::report(finished);
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if let Some(chunk) = self.chunk.take() {
            // Rust can unwind only between blocking pread/pwrite calls. Any
            // syscall on this thread has returned before this guard runs.
            let finished = {
                let mut queues = self.shared.queues.lock();
                let mut finished = queues.break_down();
                queues.finish(chunk, Err(IoError::Cancelled), &mut finished);
                finished
            };
            self.shared.work.notify_all();
            dispatch::report(finished);
        }
    }
}

fn transfer(
    fd: RawFd,
    chunk: Chunk,
    bounce: &mut Option<Memory>,
    piece_states: &mut Vec<PieceIoState>,
    max_io_bytes: usize,
) -> Result<(), IoError> {
    let piece_idx = usize::from(chunk.buffer);
    if piece_idx >= piece_states.len() {
        piece_states.resize(piece_idx + 1, PieceIoState::Unknown);
    }
    match piece_states[piece_idx] {
        PieceIoState::Direct => transfer_raw(fd, chunk),
        PieceIoState::Bounce => {
            let buf = ensure_bounce(bounce, max_io_bytes.max(chunk.len))?;
            transfer_bounced(fd, chunk, buf)
        }
        PieceIoState::Unknown => match transfer_raw(fd, chunk) {
            Ok(()) => {
                piece_states[piece_idx] = PieceIoState::Direct;
                Ok(())
            }
            Err(IoError::Os(libc::EFAULT)) => {
                // Only pieces that fail their very first raw O_DIRECT I/O with
                // EFAULT switch to bounce staging; callers of `Executor::start`
                // guarantee every registered piece is CPU-mapped until `close`.
                let buf_size = max_io_bytes.max(chunk.len);
                let buf = ensure_bounce(bounce, buf_size)?;
                if !LOGGED_BOUNCE_FALLBACK.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        bounce_bytes = buf_size,
                        piece = piece_idx,
                        "psync O_DIRECT hit EFAULT on first access (device-pinned VM_PFNMAP/VM_IO memory); \
                         staging piece through per-worker anonymous mmap bounce buffer"
                    );
                }
                piece_states[piece_idx] = PieceIoState::Bounce;
                transfer_bounced(fd, chunk, buf)
            }
            other => other,
        },
    }
}

fn ensure_bounce(bounce: &mut Option<Memory>, min_bytes: usize) -> Result<&Memory, IoError> {
    if bounce.as_ref().is_none_or(|b| b.size() < min_bytes) {
        let mapped = Memory::map(min_bytes)
            .map_err(|err| IoError::Os(err.raw_os_error().unwrap_or(libc::ENOMEM)))?;
        *bounce = Some(mapped);
    }
    Ok(bounce.as_ref().expect("just initialized"))
}

fn transfer_bounced(fd: RawFd, chunk: Chunk, bounce: &Memory) -> Result<(), IoError> {
    assert!(chunk.len <= bounce.size());
    if chunk.direction == Direction::Write {
        // SAFETY: `Executor::start` requires every registered piece to stay
        // CPU-readable until `Executor::close` returns; `bounce` is worker-owned.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk.address as *const u8,
                bounce.address() as *mut u8,
                chunk.len,
            );
        }
    }
    let bounce_chunk = Chunk {
        address: bounce.address(),
        ..chunk
    };
    let result = transfer_raw(fd, bounce_chunk);
    if chunk.direction == Direction::Read {
        let moved = match &result {
            Ok(()) => chunk.len,
            Err(IoError::Short { done, .. }) => *done,
            Err(_) => return result,
        };
        // SAFETY: `bounce` holds the bytes read from disk; `Executor::start`
        // requires every registered piece to stay CPU-writable until `close`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bounce.address() as *const u8,
                chunk.address as *mut u8,
                moved,
            );
        }
    }
    result
}

fn transfer_raw(fd: RawFd, chunk: Chunk) -> Result<(), IoError> {
    transfer_with(fd, chunk, |address, remaining, offset| {
        // SAFETY: the chunk lies in memory the executor's caller keeps mapped
        // (`Executor::start`); the file stays open while this thread runs.
        unsafe {
            match chunk.direction {
                Direction::Read => libc::pread(fd, address as *mut libc::c_void, remaining, offset),
                Direction::Write => {
                    libc::pwrite(fd, address as *const libc::c_void, remaining, offset)
                }
            }
        }
    })
}

fn transfer_with(
    fd: RawFd,
    chunk: Chunk,
    mut transfer: impl FnMut(usize, usize, libc::off_t) -> isize,
) -> Result<(), IoError> {
    let base_offset = libc::off_t::try_from(chunk.file_offset).expect("files are below 2^63 bytes");
    let mut moved = 0usize;
    let mut retries = 0u8;
    while moved < chunk.len {
        let remaining = chunk.len - moved;
        let offset = base_offset + moved as libc::off_t;
        let done = transfer(chunk.address + moved, remaining, offset);
        let Ok(done) = usize::try_from(done) else {
            let errno = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if matches!(errno, libc::EINTR | libc::EAGAIN | libc::EBUSY)
                && retries < MAX_TRANSIENT_RETRIES
            {
                retries += 1;
                if matches!(errno, libc::EAGAIN | libc::EBUSY) {
                    thread::yield_now();
                }
                continue;
            }
            return Err(IoError::Os(errno));
        };
        if done == 0 {
            return short_io(fd, chunk, moved);
        }
        if done > remaining {
            return Err(IoError::Os(libc::EIO));
        }
        moved += done;
        retries = 0;
        // O_DIRECT cannot resume from an unaligned offset; report the real
        // short I/O rather than letting the next syscall fail with EINVAL.
        if moved < chunk.len && done % ALIGNMENT != 0 {
            return short_io(fd, chunk, moved);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::{mpsc, Arc},
        time::{Duration, Instant},
    };

    use super::*;
    use crate::{
        dispatch::{Limits, Queues},
        executor::{Executor, JobId, RowOutcome},
    };

    struct ScratchFile(PathBuf);
    impl ScratchFile {
        fn new(name: &str) -> Self {
            let dir = std::env::var_os("TS_DISK_TEST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            Self(dir.join(format!("ts-disk-psync-{}-{name}", std::process::id())))
        }
    }
    impl Drop for ScratchFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn short_read_propagates_stat_descriptor_error() {
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: 0,
            len: ALIGNMENT,
            buffer: 0,
        };
        for done in [0, (ALIGNMENT / 2) as isize] {
            assert_eq!(
                transfer_with(-1, chunk, |_, _, _| done),
                Err(IoError::Os(libc::EBADF))
            );
        }
    }

    #[test]
    fn callback_panic_cancels_queued_work_and_leaves_sibling_io_to_retire() {
        let timeout = Duration::from_secs(5);
        let scratch = ScratchFile::new("sibling-retirement");
        let file = Arc::new(DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap());
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let admit = |offset, done| {
            shared.queues.lock().admit(
                Direction::Read,
                [Chunk {
                    job: 0,
                    io_index: 0,
                    direction: Direction::Read,
                    file_offset: offset as u64,
                    address: memory.address() + offset,
                    len: ALIGNMENT,
                    buffer: 0,
                }],
                done,
                Instant::now(),
            )
        };
        let (sibling_tx, sibling_rx) = mpsc::channel();
        let sibling = admit(0, Box::new(move |report| sibling_tx.send(report).unwrap()));
        let (active_tx, active_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let sibling_file = file.clone();
        let executor = Executor::with_worker_for_test(shared.clone(), move |shared| {
            run_with_transfer(shared, |chunk| {
                active_tx.send(chunk.job).unwrap();
                resume_rx.recv_timeout(timeout).unwrap();
                transfer_raw(sibling_file.raw_fd(), chunk)
            });
        });
        assert_eq!(active_rx.recv_timeout(timeout).unwrap(), sibling);
        let panicking = admit(
            ALIGNMENT,
            Box::new(|report| {
                assert_eq!(report.outcome, Ok(()));
                panic!("completion callback panic");
            }),
        );
        let (queued_tx, queued_rx) = mpsc::channel();
        let queued = admit(
            ALIGNMENT,
            Box::new(move |report| queued_tx.send(report).unwrap()),
        );
        executor
            .spawn("ts-disk-test-sibling".to_owned(), move |shared| {
                run(shared, &file, ALIGNMENT)
            })
            .unwrap();

        let report = queued_rx.recv_timeout(timeout).unwrap();
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        assert_eq!(report.rows, [RowOutcome::Skipped]);
        assert!(executor.broken());
        assert!(!executor.job_unretired(JobId(queued)));
        assert!(!executor.job_unretired(JobId(panicking)));
        assert!(!executor.job_unretired(JobId(sibling)));
        assert_eq!(executor.pressure().inflight_bytes, ALIGNMENT as u64);
        assert!(matches!(
            sibling_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        resume_tx.send(()).unwrap();
        let report = sibling_rx.recv_timeout(timeout).unwrap();
        assert_eq!(report.outcome, Ok(()));
        assert_eq!(report.rows, [RowOutcome::Ok]);
        assert_eq!(executor.pressure().inflight_bytes, 0);
        assert!(executor.close(timeout).is_err());
    }

    #[test]
    fn transfer_panic_retires_its_chunk_while_sibling_completes() {
        let timeout = Duration::from_secs(5);
        let scratch = ScratchFile::new("transfer-panic");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let admit = |offset, done| {
            shared.queues.lock().admit(
                Direction::Read,
                [Chunk {
                    job: 0,
                    io_index: 0,
                    direction: Direction::Read,
                    file_offset: offset as u64,
                    address: memory.address() + offset,
                    len: ALIGNMENT,
                    buffer: 0,
                }],
                done,
                Instant::now(),
            )
        };
        let (first_done, first_report) = mpsc::channel();
        let first = admit(0, Box::new(move |report| first_done.send(report).unwrap()));
        let (first_entered, first_running) = mpsc::channel();
        let (panic_now, wait_for_panic) = mpsc::channel();
        let executor = Executor::with_worker_for_test(shared.clone(), move |shared| {
            run_with_transfer(shared, |chunk| {
                first_entered.send(chunk.job).unwrap();
                wait_for_panic.recv_timeout(timeout).unwrap();
                panic!("transfer panic");
            });
        });
        assert_eq!(first_running.recv_timeout(timeout).unwrap(), first);

        let (second_done, second_report) = mpsc::channel();
        let second = admit(
            ALIGNMENT,
            Box::new(move |report| second_done.send(report).unwrap()),
        );
        let (second_entered, second_running) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        executor
            .spawn("ts-disk-test-transfer".to_owned(), move |shared| {
                run_with_transfer(shared, |chunk| {
                    second_entered.send(chunk.job).unwrap();
                    resume.recv_timeout(timeout).unwrap();
                    transfer_raw(file.raw_fd(), chunk)
                });
            })
            .unwrap();
        assert_eq!(second_running.recv_timeout(timeout).unwrap(), second);

        panic_now.send(()).unwrap();
        assert_eq!(
            first_report.recv_timeout(timeout).unwrap().outcome,
            Err(IoError::Cancelled)
        );
        assert_eq!(executor.pressure().inflight_bytes, ALIGNMENT as u64);
        release.send(()).unwrap();
        assert_eq!(second_report.recv_timeout(timeout).unwrap().outcome, Ok(()));
        assert_eq!(executor.pressure().inflight_bytes, 0);
        assert!(!executor.job_unretired(JobId(first)));
        assert!(!executor.job_unretired(JobId(second)));
        assert!(executor.close(timeout).is_err());
    }

    #[test]
    fn unwind_before_transfer_retires_the_reserved_chunk() {
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let (tx, rx) = mpsc::channel();
        let id = shared.queues.lock().admit(
            Direction::Read,
            [Chunk {
                job: 0,
                io_index: 0,
                direction: Direction::Read,
                file_offset: 0,
                address: 0,
                len: ALIGNMENT,
                buffer: 0,
            }],
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        let executor = Executor::with_worker_for_test(shared, |shared| {
            run_with_transfer(shared, |_| panic!("transfer preparation panic"));
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).unwrap().outcome,
            Err(IoError::Cancelled)
        );
        assert_eq!(executor.pressure().inflight_bytes, 0);
        assert!(!executor.job_unretired(JobId(id)));
        assert!(executor.close(Duration::from_secs(5)).is_err());
    }

    #[test]
    fn short_reads_confirm_row_failure_only_at_eof() {
        let scratch = ScratchFile::new("short-read");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let fd = file.raw_fd();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: memory.address(),
            len: ALIGNMENT,
            buffer: 0,
        };
        let short_len = ALIGNMENT / 2;
        // SAFETY: `fd` is open for writing and the sizes fit off_t.
        assert_eq!(unsafe { libc::ftruncate(fd, short_len as _) }, 0);
        let eof = transfer_raw(fd, chunk).unwrap_err();
        let non_eof = transfer_with(fd, chunk, |address, remaining, offset| {
            // SAFETY: the read is inside `memory` and `fd` is open.
            let done = unsafe { libc::pread(fd, address as *mut _, remaining, offset) };
            assert_eq!(done, short_len as isize);
            // Grow the file after the short read, before EOF confirmation.
            assert_eq!(unsafe { libc::ftruncate(fd, ALIGNMENT as _) }, 0);
            done
        })
        .unwrap_err();

        for (error, eof, row) in [
            (eof, true, RowOutcome::Failed),
            (non_eof, false, RowOutcome::Skipped),
        ] {
            assert_eq!(
                error,
                IoError::Short {
                    expected: ALIGNMENT,
                    done: short_len,
                    eof
                }
            );
            assert_eq!(error.confirms_row_failure(Direction::Read), eof);
            assert!(!error.is_device_fault());
            let mut queues = Queues::default();
            queues.admit(
                Direction::Read,
                [chunk],
                Box::new(|_| {}),
                std::time::Instant::now(),
            );
            let issued = queues
                .next(Limits {
                    depth: 1,
                    write_depth: 1,
                })
                .unwrap();
            let mut finished = Vec::new();
            queues.finish(issued, Err(error), &mut finished);
            assert_eq!(finished.pop().unwrap().1.rows, [row]);
        }
    }

    #[test]
    fn short_write_fails_its_row_and_skips_the_queued_row() {
        let mut queues = Queues::default();
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: 0,
            len: ALIGNMENT,
            buffer: 0,
        };
        queues.admit(
            Direction::Write,
            [
                chunk,
                Chunk {
                    io_index: 1,
                    file_offset: ALIGNMENT as u64,
                    ..chunk
                },
            ],
            Box::new(|_| {}),
            Instant::now(),
        );
        queues.release_write();
        queues.release_write();
        let limits = Limits {
            depth: 1,
            write_depth: 1,
        };
        let issued = queues.next(limits).unwrap();
        let moved = ALIGNMENT / 2;
        let result = transfer_with(-1, issued, |_, _, _| moved as isize);
        let short = IoError::Short {
            expected: ALIGNMENT,
            done: moved,
            eof: false,
        };
        assert!(!short.is_device_fault());
        let mut finished = Vec::new();
        queues.finish(issued, result, &mut finished);
        assert!(queues.next(limits).is_none());
        let report = finished.pop().unwrap().1;
        assert_eq!(report.outcome, Err(short));
        assert_eq!(report.rows, [RowOutcome::Failed, RowOutcome::Skipped]);
    }

    #[test]
    fn bounced_short_read_copies_only_the_bytes_read() {
        let scratch = ScratchFile::new("bounce-short-read");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let pattern = vec![0x5a; ALIGNMENT];
        let mut src = Memory::map(ALIGNMENT).unwrap();
        src.write_at(0, &pattern);
        let fd = file.raw_fd();
        let write = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: src.address(),
            len: ALIGNMENT,
            buffer: 0,
        };
        transfer_raw(fd, write).unwrap();

        let len = 2 * ALIGNMENT;
        let mut dst = Memory::map(len).unwrap();
        let untouched = vec![0xab; ALIGNMENT];
        dst.write_at(ALIGNMENT, &untouched);
        let bounce = Memory::map(len).unwrap();
        let read = Chunk {
            direction: Direction::Read,
            address: dst.address(),
            len,
            ..write
        };
        assert_eq!(
            transfer_bounced(fd, read, &bounce),
            Err(IoError::Short {
                expected: len,
                done: ALIGNMENT,
                eof: true,
            })
        );
        let mut out = vec![0; len];
        dst.read_at(0, &mut out);
        assert_eq!(&out[..ALIGNMENT], pattern.as_slice());
        assert_eq!(&out[ALIGNMENT..], untouched.as_slice());
    }

    #[test]
    fn transfer_retries_ebusy() {
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: 0,
            len: ALIGNMENT,
            buffer: 0,
        };
        let mut busy = true;
        assert_eq!(
            transfer_with(-1, chunk, |_, remaining, _| {
                if std::mem::take(&mut busy) {
                    // SAFETY: errno is writable thread-local storage.
                    unsafe { *libc::__errno_location() = libc::EBUSY };
                    -1
                } else {
                    remaining as isize
                }
            }),
            Ok(())
        );
    }

    #[test]
    fn transfer_bounced_roundtrips_aligned_write_and_read() {
        let scratch = ScratchFile::new("bounce-rt");
        let len = ALIGNMENT * 4;
        let file = DiskFile::create(&scratch.0, len as u64).unwrap();
        let mut src = Memory::map(len).unwrap();
        let dst = Memory::map(len).unwrap();
        let pattern: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8)
            .collect();
        src.write_at(0, &pattern);

        let mut bounce = None;
        let mut states = vec![PieceIoState::Bounce];
        let write_chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: src.address(),
            len,
            buffer: 0,
        };
        transfer(file.raw_fd(), write_chunk, &mut bounce, &mut states, len).unwrap();
        assert!(bounce.is_some());

        let read_chunk = Chunk {
            job: 2,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: dst.address(),
            len,
            buffer: 0,
        };
        transfer(file.raw_fd(), read_chunk, &mut bounce, &mut states, len).unwrap();
        let mut out = vec![0u8; len];
        dst.read_at(0, &mut out);
        assert_eq!(out, pattern);
    }

    #[test]
    fn direct_piece_propagates_efault_without_bouncing() {
        let scratch = ScratchFile::new("direct-efault");
        let len = ALIGNMENT;
        let file = DiskFile::create(&scratch.0, len as u64).unwrap();
        let mut valid = Memory::map(len).unwrap();
        valid.write_at(0, &vec![0xabu8; len]);

        let mut bounce = None;
        let mut states = Vec::new();
        // First I/O on piece 0 succeeds and marks piece 0 Direct.
        let ok_chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: valid.address(),
            len,
            buffer: 0,
        };
        transfer(file.raw_fd(), ok_chunk, &mut bounce, &mut states, len).unwrap();
        assert_eq!(states, vec![PieceIoState::Direct]);
        assert!(bounce.is_none());

        // A later EFAULT on a Direct piece (e.g. invalid address) must return
        // Os(EFAULT) cleanly without trying to copy into a bounce buffer.
        let bad_chunk = Chunk {
            job: 2,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: ALIGNMENT, // unmapped low address
            len,
            buffer: 0,
        };
        let err = transfer(file.raw_fd(), bad_chunk, &mut bounce, &mut states, len).unwrap_err();
        assert_eq!(err, IoError::Os(libc::EFAULT));
        assert!(bounce.is_none());
    }
}
