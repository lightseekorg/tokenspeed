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
    memory::{is_range_accessible, BounceMemory},
};

/// Upper bound on transient retries per chunk so a broken device cannot
/// livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

static LOGGED_BOUNCE_FALLBACK: AtomicBool = AtomicBool::new(false);

/// Per-piece O_DIRECT routing on a psync worker (`Chunk::piece`):
/// - `Direct`: try raw `pread`/`pwrite`. If `O_DIRECT` returns `EFAULT` on a
///   mapped range (e.g. device-pinned `VM_PFNMAP`/`VM_IO` host memory or a
///   mid-piece VMA boundary), demote the piece to `Bounce` and retry the
///   remaining suffix through the worker's `memfd`-backed bounce buffer
///   (`BounceMemory`). An `EFAULT` on an unmapped range propagates
///   `IoError::Os(EFAULT)` without touching the caller address.
/// - `Bounce`: stage subsequent chunks for this piece through the worker's
///   `memfd`-backed bounce buffer (`BounceMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceIoState {
    Direct,
    Bounce,
}

struct WorkerTeardown<'a> {
    shared: &'a Shared,
    active: Option<Chunk>,
    completed: bool,
}

impl Drop for WorkerTeardown<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // A blocking syscall on this thread has returned before it can
            // unwind. Siblings finish their own active chunks.
            let finished = self.shared.break_down([], self.active.take());
            if let Some(extra) = dispatch::report_catching(finished) {
                tracing::error!(
                    panic = dispatch::panic_message(extra.as_ref()),
                    "disk cancellation callback panicked during psync teardown"
                );
                dispatch::discard_panic(extra);
            }
        }
    }
}

pub(crate) fn run(shared: &Shared, file: &DiskFile, max_io_bytes: usize) {
    run_worker(shared, file, max_io_bytes, issue);
}

fn run_worker(
    shared: &Shared,
    file: &DiskFile,
    max_io_bytes: usize,
    mut issue_direct: impl FnMut(RawFd, Chunk) -> io::Result<usize>,
) {
    let mut teardown = WorkerTeardown {
        shared,
        active: None,
        completed: false,
    };
    let mut bounce: Option<BounceMemory> = None;
    let mut piece_states: Vec<PieceIoState> = Vec::new();
    loop {
        let chunk = {
            let mut queues = shared.queues.lock();
            loop {
                if let Some(chunk) = queues.next(shared.limits) {
                    break chunk;
                }
                if queues.broken() || (queues.closing() && queues.drained()) {
                    teardown.completed = true;
                    return;
                }
                shared.work.wait(&mut queues);
            }
        };
        teardown.active = Some(chunk);
        let (done, result) = transfer_counted(
            file.raw_fd(),
            chunk,
            &mut bounce,
            &mut piece_states,
            max_io_bytes,
            &shared.bounce_bytes,
            &mut issue_direct,
        );
        let write_done = if chunk.direction == Direction::Write {
            done
        } else {
            0
        };
        let mut finished = Vec::new();
        shared
            .queues
            .lock()
            .finish_accounted(chunk, chunk.len, write_done, result, &mut finished);
        teardown.active = None;
        shared.work.notify_all();
        dispatch::report(finished);
    }
}

#[cfg(test)]
fn transfer(
    fd: RawFd,
    chunk: Chunk,
    bounce: &mut Option<BounceMemory>,
    piece_states: &mut Vec<PieceIoState>,
    max_io_bytes: usize,
    issue_direct: impl FnMut(RawFd, Chunk) -> io::Result<usize>,
) -> Result<(), IoError> {
    let bounce_bytes = std::sync::atomic::AtomicU64::new(0);
    transfer_counted(
        fd,
        chunk,
        bounce,
        piece_states,
        max_io_bytes,
        &bounce_bytes,
        issue_direct,
    )
    .1
}

fn transfer_counted(
    fd: RawFd,
    chunk: Chunk,
    bounce: &mut Option<BounceMemory>,
    piece_states: &mut Vec<PieceIoState>,
    max_io_bytes: usize,
    bounce_bytes: &std::sync::atomic::AtomicU64,
    issue_direct: impl FnMut(RawFd, Chunk) -> io::Result<usize>,
) -> (usize, Result<(), IoError>) {
    let piece_idx = usize::from(chunk.piece);
    if piece_idx >= piece_states.len() {
        piece_states.resize(piece_idx + 1, PieceIoState::Direct);
    }
    match piece_states[piece_idx] {
        PieceIoState::Bounce => {
            let buf = match ensure_bounce(bounce, max_io_bytes.max(chunk.len)) {
                Ok(buf) => buf,
                Err(error) => return (0, Err(error)),
            };
            transfer_bounced(fd, chunk, buf, bounce_bytes)
        }
        PieceIoState::Direct => match transfer_raw(fd, chunk, issue_direct) {
            (moved, Ok(())) => (moved, Ok(())),
            (moved, Err(IoError::Os(libc::EFAULT))) => {
                // Device-pinned memory (including mid-piece VMA boundaries) can
                // reject direct I/O while remaining CPU-accessible. Check VMA
                // coverage and permissions before demoting; BounceMemory also
                // performs fault-safe kernel copies on every bounced transfer.
                if !is_range_accessible(
                    chunk.address,
                    chunk.len,
                    chunk.direction == Direction::Read,
                ) {
                    return (moved, Err(IoError::Os(libc::EFAULT)));
                }
                let buf_size = max_io_bytes.max(chunk.len);
                let buf = match ensure_bounce(bounce, buf_size) {
                    Ok(buf) => buf,
                    Err(error) => return (moved, Err(error)),
                };
                if !LOGGED_BOUNCE_FALLBACK.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        bounce_bytes = buf_size,
                        piece = piece_idx,
                        "psync O_DIRECT hit EFAULT on mapped memory (device-pinned VM_PFNMAP/VM_IO); \
                         staging piece through per-worker bounce buffer"
                    );
                }
                piece_states[piece_idx] = PieceIoState::Bounce;
                // The raw loop only issues another syscall after aligned progress.
                let suffix = Chunk {
                    file_offset: chunk.file_offset + moved as u64,
                    address: chunk.address + moved,
                    len: chunk.len - moved,
                    ..chunk
                };
                let (suffix_moved, suffix_result) = transfer_bounced(fd, suffix, buf, bounce_bytes);
                let total_moved = moved + suffix_moved;
                let adjusted = match suffix_result {
                    Err(IoError::Short { done, eof, .. }) => Err(IoError::Short {
                        expected: chunk.len,
                        done: moved + done,
                        eof,
                    }),
                    result => result,
                };
                (total_moved, adjusted)
            }
            (moved, result) => (moved, result),
        },
    }
}

fn ensure_bounce(
    bounce: &mut Option<BounceMemory>,
    min_bytes: usize,
) -> Result<&BounceMemory, IoError> {
    if bounce.as_ref().is_none_or(|b| b.size() < min_bytes) {
        let mapped = BounceMemory::map(min_bytes)
            .map_err(|err| IoError::Os(err.raw_os_error().unwrap_or(libc::ENOMEM)))?;
        *bounce = Some(mapped);
    }
    Ok(bounce.as_ref().expect("just initialized"))
}

fn transfer_bounced(
    fd: RawFd,
    chunk: Chunk,
    bounce: &BounceMemory,
    bounce_bytes: &std::sync::atomic::AtomicU64,
) -> (usize, Result<(), IoError>) {
    assert!(chunk.len <= bounce.size());
    if chunk.direction == Direction::Write {
        let (copied, copy_res) = bounce.copy_from_caller(0, chunk.address, chunk.len);
        if copied > 0 {
            bounce_bytes.fetch_add(copied as u64, Ordering::Relaxed);
        }
        if let Err(errno) = copy_res {
            return (0, Err(IoError::Os(errno)));
        }
    }
    let bounce_chunk = Chunk {
        address: bounce.address(),
        ..chunk
    };
    let (moved, result) = transfer_raw(fd, bounce_chunk, issue);
    if chunk.direction == Direction::Read && moved > 0 {
        let (copied, copy_res) = bounce.copy_to_caller(0, chunk.address, moved);
        if copied > 0 {
            bounce_bytes.fetch_add(copied as u64, Ordering::Relaxed);
        }
        let copy = copy_res.map_err(IoError::Os);
        // Preserve backing-file errors (EOF or hard I/O faults) over any
        // caller-memory copy fault while still delivering valid prefix bytes.
        if result.is_ok() {
            return (moved, copy);
        }
    }
    (moved, result)
}

fn transfer_raw(
    fd: RawFd,
    chunk: Chunk,
    mut issue: impl FnMut(RawFd, Chunk) -> io::Result<usize>,
) -> (usize, Result<(), IoError>) {
    let mut moved = 0usize;
    let mut retries = 0u8;
    while moved < chunk.len {
        let remaining = chunk.len - moved;
        let suffix = Chunk {
            file_offset: chunk.file_offset + moved as u64,
            address: chunk.address + moved,
            len: remaining,
            ..chunk
        };
        let done = match issue(fd, suffix) {
            Ok(done) => done,
            Err(error) => {
                let errno = error.raw_os_error().unwrap_or(libc::EIO);
                if matches!(errno, libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    && retries < MAX_TRANSIENT_RETRIES
                {
                    retries += 1;
                    if matches!(errno, libc::EAGAIN | libc::EBUSY) {
                        thread::yield_now();
                    }
                    continue;
                }
                return (moved, Err(IoError::Os(errno)));
            }
        };
        if done == 0 {
            break;
        }
        if done > remaining {
            return (moved, Err(IoError::Os(libc::EIO)));
        }
        moved += done;
        retries = 0;
        // O_DIRECT cannot resume from an unaligned offset; report the real
        // short I/O rather than letting the next syscall fail with EINVAL.
        if done % ALIGNMENT != 0 {
            break;
        }
    }
    if moved == chunk.len {
        (moved, Ok(()))
    } else {
        (moved, short_io(fd, chunk, moved))
    }
}

fn issue(fd: RawFd, chunk: Chunk) -> io::Result<usize> {
    let offset = libc::off_t::try_from(chunk.file_offset).expect("files are below 2^63 bytes");
    // SAFETY: the caller keeps the chunk mapped and the file open.
    let done = unsafe {
        match chunk.direction {
            Direction::Read => {
                libc::pread(fd, chunk.address as *mut libc::c_void, chunk.len, offset)
            }
            Direction::Write => {
                libc::pwrite(fd, chunk.address as *const libc::c_void, chunk.len, offset)
            }
        }
    };
    usize::try_from(done).map_err(|_| io::Error::last_os_error())
}

#[cfg(test)]
mod tests {
    use crate::memory::Memory;
    use std::{
        os::unix::fs::FileExt,
        path::PathBuf,
        sync::{mpsc, Arc},
        time::Duration,
    };

    use super::*;
    use crate::{
        dispatch::{Limits, Queues},
        executor::{CloseError, Executor, Io, Job, Pieces, RowOutcome, SubmitError},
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
    fn a_callback_panic_cancels_queued_jobs_and_wakes_sibling_workers() {
        let scratch = ScratchFile::new("callback-panic");
        let file = Arc::new(DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap());
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
        let read = Job {
            direction: Direction::Read,
            ios: vec![Io {
                file_offset: 0,
                address: memory.address(),
                len: ALIGNMENT,
            }],
        };
        let write = Job {
            direction: Direction::Write,
            ios: vec![Io {
                address: memory.address() + ALIGNMENT,
                ..read.ios[0]
            }],
        };
        let (read_tx, read_result) = mpsc::channel();
        executor
            .submit(read.clone(), move |report| {
                read_tx.send(report.outcome).unwrap();
                panic!("completion callback panic");
            })
            .unwrap();
        // Without a pacer, both writes stay queued until teardown.
        executor
            .submit(write.clone(), |_| panic!("cancellation callback panic"))
            .unwrap();
        let (cancelled_tx, cancelled) = mpsc::channel();
        executor
            .submit(write, move |report| {
                cancelled_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let (exited_tx, exited) = mpsc::channel();
        for index in 0..2 {
            let (file, exited_tx) = (file.clone(), exited_tx.clone());
            executor
                .spawn(format!("test-psync-{index}"), move |shared| {
                    run(shared, &file, ALIGNMENT);
                    exited_tx.send(()).unwrap();
                })
                .unwrap();
        }
        let timeout = Duration::from_secs(10);
        assert_eq!(read_result.recv_timeout(timeout).unwrap(), Ok(()));
        assert_eq!(
            cancelled.recv_timeout(timeout).unwrap(),
            Err(IoError::Cancelled)
        );
        exited.recv_timeout(timeout).unwrap();
        assert!(executor.broken());
        assert_eq!(executor.submit(read, |_| {}), Err(SubmitError::Closed));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
    }

    #[test]
    fn a_callback_panic_leaves_a_sibling_read_to_retire() {
        let timeout = Duration::from_secs(10);
        let scratch = ScratchFile::new("panic-during-sibling-read");
        let file = Arc::new(DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap());
        let payload = vec![0x51; 2 * ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
        let read = |offset| Job {
            direction: Direction::Read,
            ios: vec![Io {
                file_offset: offset as u64,
                address: memory.address() + offset,
                len: ALIGNMENT,
            }],
        };

        let (callback_tx, callback) = mpsc::channel();
        let (reading_tx, reading) = mpsc::channel();
        executor
            .submit(read(0), move |report| {
                assert_eq!(report.outcome, Ok(()));
                callback_tx.send(()).unwrap();
                reading.recv_timeout(timeout).unwrap();
                panic!("completion callback panic");
            })
            .unwrap();
        let first_file = file.clone();
        executor
            .spawn("test-psync-first".to_owned(), move |shared| {
                run(shared, &first_file, ALIGNMENT);
            })
            .unwrap();
        callback.recv_timeout(timeout).unwrap();

        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read(ALIGNMENT), move |report| {
                done_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let (release_tx, release) = mpsc::channel();
        executor
            .spawn("test-psync-sibling".to_owned(), move |shared| {
                run_worker(shared, &file, ALIGNMENT, |fd, chunk| {
                    reading_tx.send(()).unwrap();
                    release.recv_timeout(timeout).unwrap();
                    issue(fd, chunk)
                });
            })
            .unwrap();
        {
            let mut queues = shared.queues.lock();
            let wait = shared
                .work
                .wait_while_for(&mut queues, |queues| !queues.broken(), timeout);
            assert!(!wait.timed_out());
            assert!(queues.has_inflight());
        }
        release_tx.send(()).unwrap();

        assert_eq!(done.recv_timeout(timeout).unwrap(), Err(IoError::Cancelled));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert_eq!(executor.close_failure(), Some(CloseError::WorkerPanic));
        assert!(!shared.unretired());
        let mut actual = vec![0; payload.len()];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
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
            piece: 0,
        };
        transfer(
            file.raw_fd(),
            write_chunk,
            &mut bounce,
            &mut states,
            len,
            issue,
        )
        .unwrap();
        assert!(bounce.is_some());

        let read_chunk = Chunk {
            job: 2,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: dst.address(),
            len,
            piece: 0,
        };
        transfer(
            file.raw_fd(),
            read_chunk,
            &mut bounce,
            &mut states,
            len,
            issue,
        )
        .unwrap();
        let mut out = vec![0u8; len];
        dst.read_at(0, &mut out);
        assert_eq!(out, pattern);
    }

    #[test]
    fn bounced_short_read_delivers_the_prefix() {
        let scratch = ScratchFile::new("bounce-short-read");
        let len = 2 * ALIGNMENT;
        let file = DiskFile::create(&scratch.0, len as u64).unwrap();
        let payload = vec![0x31; ALIGNMENT + 17];
        std::fs::write(&scratch.0, &payload).unwrap();
        let mut memory = Memory::map(len).unwrap();
        let sentinel = 0xea;
        memory.write_at(0, &vec![sentinel; len]);
        let chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: memory.address(),
            len,
            piece: 0,
        };

        assert_eq!(
            transfer(
                file.raw_fd(),
                chunk,
                &mut None,
                &mut vec![PieceIoState::Bounce],
                len,
                issue,
            ),
            Err(IoError::Short {
                expected: len,
                done: payload.len(),
                eof: true,
            })
        );
        let mut actual = vec![0; len];
        memory.read_at(0, &mut actual);
        assert_eq!(&actual[..payload.len()], &payload);
        assert!(actual[payload.len()..].iter().all(|&byte| byte == sentinel));
    }

    static BOUNCE_LOG_TESTS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    #[test]
    fn direct_progress_before_efault_is_preserved_on_a_short_bounced_read() {
        let _log_guard = BOUNCE_LOG_TESTS.lock();
        let scratch = ScratchFile::new("efault-short-suffix");
        let payload = [vec![0x31; ALIGNMENT], vec![0x67; ALIGNMENT]].concat();
        let file = DiskFile::create(&scratch.0, payload.len() as u64).unwrap();
        std::fs::write(&scratch.0, &payload).unwrap();
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap();
        let len = 3 * ALIGNMENT;
        let mut memory = Memory::map(len).unwrap();
        let sentinel = 0xea;
        memory.write_at(0, &vec![sentinel; len]);
        let chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: memory.address(),
            len,
            piece: 0,
        };
        let mut states = Vec::new();
        let result = transfer(
            file.raw_fd(),
            chunk,
            &mut None,
            &mut states,
            len,
            |fd, request| {
                if request.file_offset == 0 {
                    // Make aligned progress, then change the file prefix so replay is visible.
                    let result = issue(
                        fd,
                        Chunk {
                            len: ALIGNMENT,
                            ..request
                        },
                    );
                    writer.write_all_at(&vec![0x9e; ALIGNMENT], 0).unwrap();
                    result
                } else {
                    // Use an unmapped address to get a real EFAULT on the suffix.
                    issue(
                        fd,
                        Chunk {
                            address: 0,
                            ..request
                        },
                    )
                }
            },
        );
        assert_eq!(
            result,
            Err(IoError::Short {
                expected: len,
                done: payload.len(),
                eof: true,
            })
        );
        assert_eq!(states, [PieceIoState::Bounce]);
        let mut actual = vec![0; len];
        memory.read_at(0, &mut actual);
        assert_eq!(&actual[..payload.len()], &payload);
        assert!(actual[payload.len()..].iter().all(|&byte| byte == sentinel));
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
        // First I/O on piece 0 succeeds while piece 0 remains Direct.
        let ok_chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: valid.address(),
            len,
            piece: 0,
        };
        transfer(
            file.raw_fd(),
            ok_chunk,
            &mut bounce,
            &mut states,
            len,
            issue,
        )
        .unwrap();
        assert_eq!(states, vec![PieceIoState::Direct]);
        assert!(bounce.is_none());

        // A later EFAULT on an unmapped address in a Direct piece must return
        // Os(EFAULT) cleanly without trying to copy into a bounce buffer.
        let bad_chunk = Chunk {
            job: 2,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: ALIGNMENT, // unmapped low address
            len,
            piece: 0,
        };
        let err = transfer(
            file.raw_fd(),
            bad_chunk,
            &mut bounce,
            &mut states,
            len,
            issue,
        )
        .unwrap_err();
        assert_eq!(err, IoError::Os(libc::EFAULT));
        assert!(bounce.is_none());
        assert_eq!(states, vec![PieceIoState::Direct]);
    }

    #[test]
    fn mid_piece_mapped_efault_after_direct_success_demotes_to_bounce() {
        let _log_guard = BOUNCE_LOG_TESTS.lock();
        let scratch = ScratchFile::new("mid-piece-efault");
        let len = ALIGNMENT;
        let file = DiskFile::create(&scratch.0, (2 * len) as u64).unwrap();
        let mut memory = Memory::map(2 * len).unwrap();
        let first = vec![0x3cu8; len];
        let second = vec![0x9au8; len];
        memory.write_at(0, &first);
        memory.write_at(len, &second);

        let mut bounce = None;
        let mut states = Vec::new();
        // First chunk succeeds directly on piece 0.
        transfer(
            file.raw_fd(),
            Chunk {
                job: 1,
                io_index: 0,
                direction: Direction::Write,
                file_offset: 0,
                address: memory.address(),
                len,
                piece: 0,
            },
            &mut bounce,
            &mut states,
            len,
            issue,
        )
        .unwrap();
        assert_eq!(states, vec![PieceIoState::Direct]);
        assert!(bounce.is_none());

        // Second chunk on the same piece hits EFAULT on mapped memory (simulating
        // a mid-piece VMA boundary into device-pinned memory) and demotes to bounce.
        transfer(
            file.raw_fd(),
            Chunk {
                job: 2,
                io_index: 0,
                direction: Direction::Write,
                file_offset: len as u64,
                address: memory.address() + len,
                len,
                piece: 0,
            },
            &mut bounce,
            &mut states,
            len,
            |_, _| Err(io::Error::from_raw_os_error(libc::EFAULT)),
        )
        .unwrap();
        assert_eq!(states, vec![PieceIoState::Bounce]);
        assert!(bounce.is_some());
        let disk = std::fs::read(&scratch.0).unwrap();
        assert_eq!(&disk[..len], &first);
        assert_eq!(&disk[len..], &second);
    }

    #[test]
    fn unmapped_first_access_propagates_efault_without_bouncing() {
        let scratch = ScratchFile::new("unmapped-first-access");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let chunk = Chunk {
            job: 1,
            io_index: 0,
            direction: Direction::Write,
            file_offset: 0,
            address: 0,
            len: ALIGNMENT,
            piece: 0,
        };
        let mut bounce = None;
        let mut states = Vec::new();
        assert_eq!(
            transfer(
                file.raw_fd(),
                chunk,
                &mut bounce,
                &mut states,
                ALIGNMENT,
                issue
            ),
            Err(IoError::Os(libc::EFAULT))
        );
        assert!(bounce.is_none());
        assert_eq!(states, [PieceIoState::Direct]);
    }

    #[test]
    fn real_mixed_rw_ro_vma_rejects_ro_read_with_efault_on_direct_and_bounced_pieces() {
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let scratch = ScratchFile::new("psync-mixed-rw-ro");
        let file = DiskFile::create(&scratch.0, (2 * page_size) as u64).unwrap();
        let mut memory = Memory::map(2 * page_size).unwrap();
        let first = vec![0x24u8; page_size];
        let second = vec![0x8bu8; page_size];
        memory.write_at(0, &first);
        memory.write_at(page_size, &second);
        // SAFETY: second page is owned by `memory`.
        assert_eq!(
            unsafe {
                libc::mprotect(
                    (memory.address() + page_size) as *mut libc::c_void,
                    page_size,
                    libc::PROT_READ,
                )
            },
            0
        );

        let mut bounce = None;
        let mut states = Vec::new();
        // Write spanning RW prefix + RO suffix succeeds directly.
        transfer(
            file.raw_fd(),
            Chunk {
                job: 1,
                io_index: 0,
                direction: Direction::Write,
                file_offset: 0,
                address: memory.address(),
                len: 2 * page_size,
                piece: 0,
            },
            &mut bounce,
            &mut states,
            2 * page_size,
            issue,
        )
        .unwrap();
        assert_eq!(states, [PieceIoState::Direct]);

        // Read into RO page on Direct piece must fail with EFAULT without demoting.
        let ro_read = Chunk {
            job: 2,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: memory.address() + page_size,
            len: page_size,
            piece: 0,
        };
        assert_eq!(
            transfer(
                file.raw_fd(),
                ro_read,
                &mut bounce,
                &mut states,
                2 * page_size,
                issue,
            ),
            Err(IoError::Os(libc::EFAULT))
        );
        assert_eq!(states, [PieceIoState::Direct]);
        assert!(bounce.is_none());

        // Force piece 0 onto the Bounce route (simulating prior device-pinned EFAULT),
        // then verify RO reads still propagate EFAULT cleanly and RW reads succeed.
        states[0] = PieceIoState::Bounce;
        assert_eq!(
            transfer(
                file.raw_fd(),
                ro_read,
                &mut bounce,
                &mut states,
                2 * page_size,
                issue,
            ),
            Err(IoError::Os(libc::EFAULT))
        );
        memory.write_at(0, &vec![0u8; page_size]);
        transfer(
            file.raw_fd(),
            Chunk {
                job: 3,
                io_index: 0,
                direction: Direction::Read,
                file_offset: page_size as u64,
                address: memory.address(),
                len: page_size,
                piece: 0,
            },
            &mut bounce,
            &mut states,
            2 * page_size,
            issue,
        )
        .unwrap();
        let mut actual = vec![0u8; page_size];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, second);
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
            piece: 0,
        };
        for done in [0, ALIGNMENT / 2] {
            assert_eq!(
                transfer_raw(-1, chunk, |_, _| Ok(done)).1,
                Err(IoError::Os(libc::EBADF))
            );
        }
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
            piece: 0,
        };
        let short_len = ALIGNMENT / 2;
        // SAFETY: `fd` is open for writing and the sizes fit off_t.
        assert_eq!(unsafe { libc::ftruncate(fd, short_len as _) }, 0);
        let eof = transfer_raw(fd, chunk, issue).1.unwrap_err();
        let non_eof = transfer_raw(fd, chunk, |fd, req| {
            let done = issue(fd, req)?;
            assert_eq!(done, short_len);
            // Grow the file after the short read, before EOF confirmation.
            assert_eq!(unsafe { libc::ftruncate(fd, ALIGNMENT as _) }, 0);
            Ok(done)
        })
        .1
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
            piece: 0,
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
            std::time::Instant::now(),
        );
        queues.release_write();
        queues.release_write();
        let limits = Limits {
            depth: 1,
            write_depth: 1,
        };
        let issued = queues.next(limits).unwrap();
        let moved = ALIGNMENT / 2;
        let result = transfer_raw(-1, issued, |_, _| Ok(moved)).1;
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
    fn transfer_retries_ebusy() {
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            address: 0,
            len: ALIGNMENT,
            piece: 0,
        };
        let mut busy = true;
        assert_eq!(
            transfer_raw(-1, chunk, |_, req| {
                if std::mem::take(&mut busy) {
                    Err(io::Error::from_raw_os_error(libc::EBUSY))
                } else {
                    Ok(req.len)
                }
            })
            .1,
            Ok(())
        );
    }

    #[test]
    fn bounced_read_preserves_eof_over_inaccessible_destination() {
        let scratch = ScratchFile::new("bounced-eof-over-efault");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap()
            .set_len(ALIGNMENT as u64)
            .unwrap();
        let bounce = BounceMemory::map(2 * ALIGNMENT).unwrap();
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: 0,
            // Invalid destination address: copy_to_caller would fail with EFAULT,
            // but the backing file's confirmed EOF must take precedence.
            address: ALIGNMENT,
            len: 2 * ALIGNMENT,
            piece: 0,
        };
        let bounce_bytes = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(
            transfer_bounced(file.raw_fd(), chunk, &bounce, &bounce_bytes),
            (
                ALIGNMENT,
                Err(IoError::Short {
                    expected: 2 * ALIGNMENT,
                    done: ALIGNMENT,
                    eof: true,
                })
            )
        );
        assert_eq!(bounce_bytes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn coalesced_write_credits_completed_prefix_rows_on_eio_and_short_write() {
        let timeout = Duration::from_secs(10);
        let len = 3 * ALIGNMENT;
        let scratch = ScratchFile::new("coalesced-write-prefix-credit");
        let file = Arc::new(DiskFile::create(&scratch.0, len as u64).unwrap());
        let memory = Memory::map(len).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), len);
        let job = || Job {
            direction: Direction::Write,
            ios: (0..3)
                .map(|i| Io {
                    file_offset: (i * ALIGNMENT) as u64,
                    address: memory.address() + i * ALIGNMENT,
                    len: ALIGNMENT,
                })
                .collect(),
        };

        // Job 1: aligned 4 KiB write followed by EIO -> Row 0 Ok, Rows 1..2 Failed.
        // Job 2: terminal unaligned 4.5 KiB short write -> Row 0 Ok, Rows 1..2 Failed.
        let (tx1, rx1) = mpsc::channel();
        let job1 = executor
            .submit(job(), move |report| tx1.send(report).unwrap())
            .unwrap();
        let (tx2, rx2) = mpsc::channel();
        executor
            .submit(job(), move |report| tx2.send(report).unwrap())
            .unwrap();
        {
            let mut queues = shared.queues.lock();
            queues.release_write();
            queues.release_write();
        }
        let mut job1_attempt = 0usize;
        executor
            .spawn("test-psync-prefix".to_owned(), move |shared| {
                run_worker(shared, &file, len, |fd, req| {
                    if req.job == job1.0 {
                        job1_attempt += 1;
                        if job1_attempt == 1 {
                            issue(
                                fd,
                                Chunk {
                                    len: ALIGNMENT,
                                    ..req
                                },
                            )
                        } else {
                            Err(io::Error::from_raw_os_error(libc::EIO))
                        }
                    } else {
                        Ok(ALIGNMENT + 512)
                    }
                });
            })
            .unwrap();

        let rep1 = rx1.recv_timeout(timeout).unwrap();
        assert_eq!(rep1.outcome, Err(IoError::Os(libc::EIO)));
        assert_eq!(
            rep1.rows,
            [RowOutcome::Ok, RowOutcome::Failed, RowOutcome::Failed]
        );
        let rep2 = rx2.recv_timeout(timeout).unwrap();
        assert_eq!(
            rep2.outcome,
            Err(IoError::Short {
                expected: len,
                done: ALIGNMENT + 512,
                eof: false,
            })
        );
        assert_eq!(
            rep2.rows,
            [RowOutcome::Ok, RowOutcome::Failed, RowOutcome::Failed]
        );
        assert_eq!(executor.close(timeout), Ok(()));
    }
}
