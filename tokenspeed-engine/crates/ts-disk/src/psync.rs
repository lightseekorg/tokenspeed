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
    file::{DiskFile, ALIGNMENT},
    memory::Memory,
};

/// Upper bound on transient `EINTR`/`EAGAIN` retries per chunk so a broken
/// device cannot livelock `Executor::close`.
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
    loop {
        let (chunk, cancelled, refunded_writes, panics) = {
            let mut queues = shared.queues.lock();
            loop {
                let mut cancelled = Vec::new();
                let refunded_before = queues.refunded_write_bytes();
                if let Some(chunk) = queues.next_or_cancel(shared.limits, &mut cancelled) {
                    let refunded = queues.refunded_write_bytes() > refunded_before;
                    let panics = queues.drain_deferred_panics();
                    break (Some(chunk), cancelled, refunded, panics);
                }
                let refunded = queues.refunded_write_bytes() > refunded_before;
                let panics = queues.drain_deferred_panics();
                if !cancelled.is_empty() || refunded || !panics.is_empty() {
                    break (None, cancelled, refunded, panics);
                }
                if queues.closing() && queues.drained() {
                    return;
                }
                shared.work.wait(&mut queues);
            }
        };
        if !cancelled.is_empty() || refunded_writes {
            shared.work.notify_all();
        }
        if !cancelled.is_empty() {
            dispatch::report(cancelled);
        }
        dispatch::drop_panic_payloads(panics);
        let Some(chunk) = chunk else {
            continue;
        };
        let mut should_retry = || {
            let (stopped, refunded_writes, panics) = {
                let mut queues = shared.queues.lock();
                let refunded_before = queues.refunded_write_bytes();
                let stopped = queues.job_stopped(chunk.job);
                let refunded = queues.refunded_write_bytes() > refunded_before;
                let panics = queues.drain_deferred_panics();
                (stopped, refunded, panics)
            };
            if refunded_writes {
                shared.work.notify_all();
            }
            dispatch::drop_panic_payloads(panics);
            !stopped
        };
        let result = transfer(
            file.raw_fd(),
            chunk,
            &mut bounce,
            &mut piece_states,
            max_io_bytes,
            &mut should_retry,
        );
        let finished = shared.queues.lock().finish(chunk, result);
        shared.work.notify_all();
        if let Some(retired) = finished {
            dispatch::report(vec![retired]);
        }
    }
}

fn transfer(
    fd: RawFd,
    chunk: Chunk,
    bounce: &mut Option<Memory>,
    piece_states: &mut Vec<PieceIoState>,
    max_io_bytes: usize,
    should_retry: &mut impl FnMut() -> bool,
) -> Result<(), IoError> {
    transfer_with_io(
        fd,
        chunk,
        bounce,
        piece_states,
        max_io_bytes,
        should_retry,
        |fd, dir, addr, len, offset| {
            // SAFETY: the chunk lies in memory the executor's caller keeps mapped
            // (`Executor::start`); the file stays open while this thread runs.
            let done = unsafe {
                match dir {
                    Direction::Read => libc::pread(fd, addr as *mut libc::c_void, len, offset),
                    Direction::Write => libc::pwrite(fd, addr as *const libc::c_void, len, offset),
                }
            };
            usize::try_from(done).map_err(|_| {
                io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO)
            })
        },
    )
}

fn transfer_with_io(
    fd: RawFd,
    chunk: Chunk,
    bounce: &mut Option<Memory>,
    piece_states: &mut Vec<PieceIoState>,
    max_io_bytes: usize,
    should_retry: &mut impl FnMut() -> bool,
    mut io_op: impl FnMut(RawFd, Direction, usize, usize, libc::off_t) -> Result<usize, i32>,
) -> Result<(), IoError> {
    let piece_idx = usize::from(chunk.buffer);
    if piece_idx >= piece_states.len() {
        piece_states.resize(piece_idx + 1, PieceIoState::Unknown);
    }
    match piece_states[piece_idx] {
        PieceIoState::Direct => transfer_raw_with_io(fd, chunk, should_retry, &mut io_op),
        PieceIoState::Bounce => {
            let buf = ensure_bounce(bounce, max_io_bytes.max(chunk.len))?;
            transfer_bounced_with_io(fd, chunk, buf, should_retry, &mut io_op)
        }
        PieceIoState::Unknown => match transfer_raw_with_io(fd, chunk, should_retry, &mut io_op) {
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
                if !should_retry() {
                    return Err(IoError::Cancelled);
                }
                transfer_bounced_with_io(fd, chunk, buf, should_retry, &mut io_op)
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

fn transfer_bounced_with_io(
    fd: RawFd,
    chunk: Chunk,
    bounce: &Memory,
    should_retry: &mut impl FnMut() -> bool,
    io_op: &mut impl FnMut(RawFd, Direction, usize, usize, libc::off_t) -> Result<usize, i32>,
) -> Result<(), IoError> {
    debug_assert!(chunk.len <= bounce.size());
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
    transfer_raw_with_io(fd, bounce_chunk, should_retry, io_op)?;
    if chunk.direction == Direction::Read {
        // SAFETY: `bounce` holds the bytes read from disk; `Executor::start`
        // requires every registered piece to stay CPU-writable until `close`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bounce.address() as *const u8,
                chunk.address as *mut u8,
                chunk.len,
            );
        }
    }
    Ok(())
}

fn transfer_raw_with_io(
    fd: RawFd,
    chunk: Chunk,
    should_retry: &mut impl FnMut() -> bool,
    io_op: &mut impl FnMut(RawFd, Direction, usize, usize, libc::off_t) -> Result<usize, i32>,
) -> Result<(), IoError> {
    let base_offset = libc::off_t::try_from(chunk.file_offset).expect("files are below 2^63 bytes");
    let mut moved = 0usize;
    let mut retries = 0u8;
    while moved < chunk.len {
        if (moved > 0 || retries > 0) && !should_retry() {
            return Err(IoError::Cancelled);
        }
        let remaining = chunk.len - moved;
        let offset = base_offset + moved as libc::off_t;
        let done = match io_op(
            fd,
            chunk.direction,
            chunk.address + moved,
            remaining,
            offset,
        ) {
            Ok(done) => done,
            Err(errno) => {
                if (errno == libc::EINTR || errno == libc::EAGAIN)
                    && retries < MAX_TRANSIENT_RETRIES
                {
                    retries += 1;
                    if errno == libc::EAGAIN {
                        thread::yield_now();
                    }
                    continue;
                }
                return Err(IoError::Os(errno));
            }
        };
        if done == 0 {
            return Err(IoError::Short {
                expected: chunk.len,
                done: moved,
            });
        }
        if done > remaining {
            return Err(IoError::Os(libc::EIO));
        }
        moved += done;
        retries = 0;
        // O_DIRECT cannot resume from an unaligned offset; report the real
        // short I/O rather than letting the next syscall fail with EINVAL.
        if moved < chunk.len && done % ALIGNMENT != 0 {
            return Err(IoError::Short {
                expected: chunk.len,
                done: moved,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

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
            direction: Direction::Write,
            file_offset: 0,
            address: src.address(),
            len,
            buffer: 0,
        };
        transfer(
            file.raw_fd(),
            write_chunk,
            &mut bounce,
            &mut states,
            len,
            &mut || true,
        )
        .unwrap();
        assert!(bounce.is_some());

        let read_chunk = Chunk {
            job: 2,
            direction: Direction::Read,
            file_offset: 0,
            address: dst.address(),
            len,
            buffer: 0,
        };
        transfer(
            file.raw_fd(),
            read_chunk,
            &mut bounce,
            &mut states,
            len,
            &mut || true,
        )
        .unwrap();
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
            direction: Direction::Write,
            file_offset: 0,
            address: valid.address(),
            len,
            buffer: 0,
        };
        transfer(
            file.raw_fd(),
            ok_chunk,
            &mut bounce,
            &mut states,
            len,
            &mut || true,
        )
        .unwrap();
        assert_eq!(states, vec![PieceIoState::Direct]);
        assert!(bounce.is_none());

        // A later EFAULT on a Direct piece (e.g. invalid address) must return
        // Os(EFAULT) cleanly without trying to copy into a bounce buffer.
        let bad_chunk = Chunk {
            job: 2,
            direction: Direction::Write,
            file_offset: 0,
            address: ALIGNMENT, // unmapped low address
            len,
            buffer: 0,
        };
        let err = transfer(
            file.raw_fd(),
            bad_chunk,
            &mut bounce,
            &mut states,
            len,
            &mut || true,
        )
        .unwrap_err();
        assert_eq!(err, IoError::Os(libc::EFAULT));
        assert!(bounce.is_none());
    }

    #[test]
    fn retry_cutoff_stops_after_aligned_short_read_eintr_and_first_efault() {
        let mem = Memory::map(2 * ALIGNMENT).unwrap();
        let chunk = Chunk {
            job: 1,
            direction: Direction::Read,
            file_offset: 0,
            address: mem.address(),
            len: 2 * ALIGNMENT,
            buffer: 0,
        };

        // 1. Aligned short read followed by cutoff -> no second syscall.
        let mut calls = 0usize;
        let mut bounce = None;
        let mut states = vec![PieceIoState::Direct];
        let open = std::cell::Cell::new(true);
        let err = transfer_with_io(
            -1,
            chunk,
            &mut bounce,
            &mut states,
            2 * ALIGNMENT,
            &mut || open.get(),
            |_, _, _, _, _| {
                calls += 1;
                open.set(false);
                Ok(ALIGNMENT)
            },
        )
        .unwrap_err();
        assert_eq!(err, IoError::Cancelled);
        assert_eq!(calls, 1);

        // 2. Transient EINTR followed by cutoff -> no retry syscall.
        calls = 0;
        open.set(true);
        let err = transfer_with_io(
            -1,
            chunk,
            &mut bounce,
            &mut states,
            2 * ALIGNMENT,
            &mut || open.get(),
            |_, _, _, _, _| {
                calls += 1;
                open.set(false);
                Err(libc::EINTR)
            },
        )
        .unwrap_err();
        assert_eq!(err, IoError::Cancelled);
        assert_eq!(calls, 1);

        // 3. First-access EFAULT followed by cutoff -> piece demotes to Bounce,
        //    but no bounce syscall is issued after cutoff.
        calls = 0;
        open.set(true);
        states[0] = PieceIoState::Unknown;
        let err = transfer_with_io(
            -1,
            chunk,
            &mut bounce,
            &mut states,
            2 * ALIGNMENT,
            &mut || open.get(),
            |_, _, _, _, _| {
                calls += 1;
                open.set(false);
                Err(libc::EFAULT)
            },
        )
        .unwrap_err();
        assert_eq!(err, IoError::Cancelled);
        assert_eq!(calls, 1);
        assert_eq!(states[0], PieceIoState::Bounce);
    }
}
