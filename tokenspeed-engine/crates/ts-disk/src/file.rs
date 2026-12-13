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

//! The Disk tier's file: one per cache-owning rank, opened for direct I/O,
//! exclusively locked for the process lifetime, and preallocated up front.
//! Its contents never outlive the process that wrote them: a restart reuses
//! the file and ignores what is in it.

use std::{
    fs::{self, File, OpenOptions},
    io,
    os::unix::{
        fs::{MetadataExt, OpenOptionsExt},
        io::{AsRawFd, RawFd},
    },
    path::{Path, PathBuf},
};

use crate::{
    dispatch::Chunk,
    executor::{Direction, IoError},
};

/// The alignment of every direct-I/O offset, address and length: the
/// logical block size of 4Kn devices and a multiple of 512e devices'.
pub const ALIGNMENT: usize = 4096;

const MAX_LOCK_RETRIES: usize = 8;

/// A file the Disk tier owns, open for direct I/O under an exclusive lock.
#[derive(Debug)]
pub struct DiskFile {
    file: File,
    path: PathBuf,
    size: u64,
}

/// Why the file could not be prepared.
#[derive(Debug, thiserror::Error)]
pub enum FileError {
    /// The size is zero, unaligned or past the file offsets the OS takes.
    #[error("a Disk tier file of {0} bytes is not a positive multiple of {ALIGNMENT} below 2^63")]
    Size(u64),
    /// The file did not open for direct I/O.
    #[error("opening {path} for direct I/O: {source}")]
    Open {
        /// The file.
        path: PathBuf,
        /// Why.
        source: io::Error,
    },
    /// Another live instance holds the file lock, or locking failed.
    #[error("locking {path} exclusively (another rank or process owns this Disk file): {source}")]
    Lock {
        /// The locked path.
        path: PathBuf,
        /// Why.
        source: io::Error,
    },
    /// The file system did not allocate the file.
    #[error("allocating {size} bytes of {path}: {source}")]
    Allocate {
        /// The file.
        path: PathBuf,
        /// The bytes asked for.
        size: u64,
        /// Why.
        source: io::Error,
    },
}

impl DiskFile {
    /// Open or create `path` for direct I/O, acquire a non-blocking exclusive
    /// `flock`, precheck available space via `fstatvfs` on the locked descriptor
    /// for any unallocated delta, and preallocate `size` bytes. Existing files
    /// larger than `size` are reused without truncation (`Executor` bounds I/O
    /// to `size`), and what an existing file holds is ignored.
    pub fn create(path: &Path, size: u64) -> Result<Self, FileError> {
        let Ok(length) = libc::off_t::try_from(size) else {
            return Err(FileError::Size(size));
        };
        if size == 0 || !size.is_multiple_of(ALIGNMENT as u64) {
            return Err(FileError::Size(size));
        }
        let (file, meta) = open_and_lock(path)?;
        let disk_file = Self {
            file,
            path: path.to_owned(),
            size,
        };
        // `st_blocks` sums allocated 512-byte sectors across the whole file
        // (including any extents past `size`), so `size - allocated` is a
        // lower-bound estimate of additional space needed on reused sparse or
        // oversized files; `fallocate` below enforces the exact allocation.
        let allocated = meta.blocks().saturating_mul(512);
        let initially_empty = meta.len() == 0 && allocated == 0;
        let needed = size.saturating_sub(allocated);
        if needed > 0 {
            check_free_space(disk_file.raw_fd(), needed).map_err(|source| FileError::Allocate {
                path: path.to_owned(),
                size,
                source,
            })?;
        }
        // Allocate the extents now, so a write never fails for space and
        // never pays for allocation.
        let alloc_err = loop {
            // SAFETY: fallocate on a descriptor this function owns; no memory is
            // involved.
            if unsafe { libc::fallocate(disk_file.raw_fd(), 0, 0, length) } == 0 {
                break None;
            }
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break Some(error);
        };
        if let Some(source) = alloc_err {
            if initially_empty {
                // Release any partially allocated extents on a fresh file.
                let _ = disk_file.file.set_len(0);
            }
            return Err(FileError::Allocate {
                path: path.to_owned(),
                size,
                source,
            });
        }
        Ok(disk_file)
    }

    /// The bytes the tier may use.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Where the file is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}

impl Drop for DiskFile {
    fn drop(&mut self) {
        // Release the open-file-description flock explicitly before closing our
        // descriptor so a fork-only child that inherited it cannot keep the
        // backing file locked after clean shutdown or startup rollback.
        // Unretired teardowns preserve the lock by forgetting `DiskFile`.
        unlock_fd(self.file.as_raw_fd());
    }
}

/// Confirm EOF after a short direct read.
pub(crate) fn reached_eof(fd: RawFd, end: u64) -> Result<bool, IoError> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    let mut retries = 0usize;
    loop {
        // SAFETY: fstat accepts any descriptor and writes a stat on success.
        if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } == 0 {
            break;
        }
        let errno = io::Error::last_os_error()
            .raw_os_error()
            .expect("fstat sets errno");
        if errno == libc::EINTR && retries < 64 {
            retries += 1;
            continue;
        }
        return Err(IoError::Os(errno));
    }
    // SAFETY: fstat succeeded.
    let stat = unsafe { stat.assume_init() };
    // DiskFile is always a regular file.
    let size = u64::try_from(stat.st_size).unwrap_or(0);
    Ok(end >= size)
}

pub(crate) fn short_io(fd: RawFd, chunk: Chunk, done: usize) -> Result<(), IoError> {
    short_io_with(chunk, done, |end| reached_eof(fd, end))
}

fn short_io_with(
    chunk: Chunk,
    done: usize,
    probe: impl FnOnce(u64) -> Result<bool, IoError>,
) -> Result<(), IoError> {
    let eof = match chunk.direction {
        Direction::Read => probe(chunk.file_offset + done as u64)?,
        Direction::Write => false,
    };
    Err(IoError::Short {
        expected: chunk.len,
        done,
        eof,
    })
}

/// RAII guard releasing a newly acquired `flock` if path verification retries
/// or fails before constructing [`DiskFile`].
struct LockedFile(Option<File>);

impl Drop for LockedFile {
    fn drop(&mut self) {
        if let Some(file) = &self.0 {
            unlock_fd(file.as_raw_fd());
        }
    }
}

/// Open `path` with `O_DIRECT | O_NOFOLLOW` and acquire an exclusive `flock`,
/// retrying if `path` was unlinked or replaced between `open` and `flock`.
fn open_and_lock(path: &Path) -> Result<(File, fs::Metadata), FileError> {
    for _ in 0..MAX_LOCK_RETRIES {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_DIRECT | libc::O_NOFOLLOW)
            .open(path)
            .map_err(|source| FileError::Open {
                path: path.to_owned(),
                source,
            })?;
        lock_fd(file.as_raw_fd()).map_err(|source| FileError::Lock {
            path: path.to_owned(),
            source,
        })?;
        let mut locked = LockedFile(Some(file));
        let fd_meta = locked
            .0
            .as_ref()
            .expect("locked file")
            .metadata()
            .map_err(|source| FileError::Lock {
                path: path.to_owned(),
                source,
            })?;
        if fd_meta.nlink() == 0 {
            continue;
        }
        match fs::symlink_metadata(path) {
            Ok(path_meta)
                if path_meta.dev() == fd_meta.dev() && path_meta.ino() == fd_meta.ino() =>
            {
                return Ok((locked.0.take().expect("locked file"), fd_meta));
            }
            Ok(_) => continue,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(FileError::Lock {
                    path: path.to_owned(),
                    source,
                });
            }
        }
    }
    Err(FileError::Lock {
        path: path.to_owned(),
        source: io::Error::new(
            io::ErrorKind::WouldBlock,
            "concurrent unlink/replace contended with DiskFile lock acquisition",
        ),
    })
}

fn lock_fd(fd: RawFd) -> io::Result<()> {
    loop {
        // SAFETY: `fd` is a valid open file descriptor owned by the caller.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(error);
    }
}

fn unlock_fd(fd: RawFd) {
    let mut retries = 0usize;
    loop {
        // SAFETY: `fd` is a valid open file descriptor owned by the caller.
        if unsafe { libc::flock(fd, libc::LOCK_UN) } == 0 {
            return;
        }
        if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted && retries < 64 {
            retries += 1;
            continue;
        }
        return;
    }
}

fn check_free_space(fd: RawFd, additional_bytes: u64) -> io::Result<()> {
    if additional_bytes == 0 {
        return Ok(());
    }
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    loop {
        // SAFETY: `fd` is an open file descriptor owned by the caller and
        // `fstatvfs` initializes `stats` on 0, querying the file's actual mount
        // even when `path` is a single-file bind mount across filesystems.
        if unsafe { libc::fstatvfs(fd, stats.as_mut_ptr()) } == 0 {
            break;
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(error);
    }
    // SAFETY: `fstatvfs` returned 0 above.
    let stats = unsafe { stats.assume_init() };
    check_statvfs_space(&stats, additional_bytes)
}

fn check_statvfs_space(stats: &libc::statvfs, additional_bytes: u64) -> io::Result<()> {
    if stats.f_blocks == 0 {
        // Unlimited mounts such as unconstrained tmpfs report `f_blocks == 0`
        // and `f_bfree == 0`; treat capacity info as unavailable and let
        // `fallocate` decide.
        return Ok(());
    }
    let unit = if stats.f_frsize != 0 {
        stats.f_frsize as u128
    } else {
        stats.f_bsize as u128
    };
    // Use `f_bfree` as an upper-bound precheck so impossible allocations fail
    // before `fallocate` partially allocates extents, while allowing processes
    // granted reserved-block access via root, `CAP_SYS_RESOURCE`, or ext4
    // `resuid`/`resgid` to be judged authoritatively by `fallocate`.
    let available = (stats.f_bfree as u128).saturating_mul(unit);
    if u128::from(additional_bytes) > available {
        return Err(io::Error::from_raw_os_error(libc::ENOSPC));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Instant};

    use super::*;
    use crate::{
        dispatch::{self, Limits, Queues},
        executor::RowOutcome,
    };

    fn scratch_path(name: &str) -> PathBuf {
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        dir.join(format!("ts-disk-file-{}-{name}", std::process::id()))
    }

    /// Return `None` when the scratch directory does not support `O_DIRECT`
    /// (for example `tmpfs` on some container runners).
    fn create_or_skip(path: &Path, size: u64) -> Option<DiskFile> {
        match DiskFile::create(path, size) {
            Ok(file) => Some(file),
            Err(FileError::Open { source, .. }) if source.raw_os_error() == Some(libc::EINVAL) => {
                let _ = fs::remove_file(path);
                None
            }
            Err(err) => panic!("unexpected DiskFile::create error: {err:?}"),
        }
    }

    #[test]
    fn eof_probe_reports_bad_descriptor() {
        assert_eq!(reached_eof(-1, 0), Err(IoError::Os(libc::EBADF)));
    }

    #[test]
    fn short_read_stat_fault_confirms_row_failure_and_trips_read_breaker() {
        let mut queues = Queues::default();
        let limits = Limits {
            depth: 1,
            write_depth: 1,
        };
        let chunk = Chunk {
            job: 0,
            io_index: 0,
            direction: Direction::Read,
            file_offset: ALIGNMENT as u64,
            address: 0,
            len: ALIGNMENT,
            piece: 0,
        };
        let (tx, rx) = mpsc::channel();
        for fault_count in 1..=4 {
            let tx = tx.clone();
            queues.admit(
                Direction::Read,
                [chunk],
                Box::new(move |report| tx.send(report).unwrap()),
                Instant::now(),
            );
            let issued = queues.next(limits).unwrap();
            let result = short_io_with(issued, ALIGNMENT / 2, |end| {
                assert_eq!(end, (ALIGNMENT + ALIGNMENT / 2) as u64);
                Err(IoError::Os(libc::EIO))
            });
            let mut finished = Vec::new();
            queues.finish(issued, result, &mut finished);
            dispatch::report(finished);
            let report = rx.try_recv().unwrap();
            assert_eq!(report.outcome, Err(IoError::Os(libc::EIO)));
            assert_eq!(report.rows, [RowOutcome::Failed]);
            assert_eq!(queues.degraded(), fault_count == 4);
        }
    }

    #[test]
    fn disk_file_enforces_exclusive_lock_and_reuses_without_truncating_existing_file() {
        let path = scratch_path("exclusive-lock");
        let _ = fs::remove_file(&path);
        let Some(first) = create_or_skip(&path, 2 * ALIGNMENT as u64) else {
            return;
        };
        let first_block = vec![0x11; ALIGNMENT];
        let second_block = vec![0x6b; ALIGNMENT];
        let payload = [first_block.as_slice(), second_block.as_slice()].concat();
        fs::write(&path, &payload).unwrap();
        let err = DiskFile::create(&path, 2 * ALIGNMENT as u64).unwrap_err();
        assert!(matches!(err, FileError::Lock { .. }), "unexpected: {err:?}");
        drop(first);

        // Reopening with a smaller logical size reuses the backing file without
        // truncating on-disk extents while exposing the new logical bound.
        let reopened = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        assert_eq!(reopened.size(), ALIGNMENT as u64);
        assert_eq!(fs::metadata(&path).unwrap().len(), 2 * ALIGNMENT as u64);
        let on_disk = fs::read(&path).unwrap();
        assert_eq!(&on_disk[ALIGNMENT..2 * ALIGNMENT], second_block.as_slice());
        drop(reopened);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn disk_file_clean_drop_unlocks_inherited_open_file_description() {
        use std::os::fd::{FromRawFd, OwnedFd};

        let path = scratch_path("unlock-inherited-ofd");
        let _ = fs::remove_file(&path);
        let Some(first) = create_or_skip(&path, ALIGNMENT as u64) else {
            return;
        };
        // Duplicate the open file description just like a fork-only child that
        // inherits the descriptor without calling `execve`.
        // SAFETY: `first.raw_fd()` is a live open file descriptor.
        let dup_fd = unsafe { libc::dup(first.raw_fd()) };
        assert!(dup_fd >= 0);
        // SAFETY: `dup` returned a new owned file descriptor.
        let _inherited = unsafe { OwnedFd::from_raw_fd(dup_fd) };

        assert!(matches!(
            DiskFile::create(&path, ALIGNMENT as u64),
            Err(FileError::Lock { .. })
        ));
        drop(first);

        // Clean drop must explicitly `LOCK_UN` so reopening succeeds even while
        // the inherited open file description stays open.
        let reopened = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        drop(reopened);
        drop(_inherited);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn fstatvfs_zero_total_blocks_defers_capacity_check_to_fallocate() {
        // SAFETY: zeroed `libc::statvfs` is a valid POD struct.
        let mut unlimited: libc::statvfs = unsafe { std::mem::zeroed() };
        unlimited.f_frsize = ALIGNMENT as u64;
        unlimited.f_blocks = 0;
        unlimited.f_bfree = 0;
        assert!(check_statvfs_space(&unlimited, 64 * ALIGNMENT as u64).is_ok());

        let mut bounded = unlimited;
        bounded.f_blocks = 16;
        bounded.f_bfree = 2;
        assert!(check_statvfs_space(&bounded, 2 * ALIGNMENT as u64).is_ok());
        assert_eq!(
            check_statvfs_space(&bounded, 3 * ALIGNMENT as u64)
                .unwrap_err()
                .raw_os_error(),
            Some(libc::ENOSPC)
        );
    }

    #[test]
    fn disk_file_rejects_oversized_space_before_partial_fallocate() {
        let path = scratch_path("space-precheck");
        let _ = fs::remove_file(&path);
        // Almost `i64::MAX` aligned to 4 KiB exceeds any real filesystem's free
        // blocks and must fail fast in `fstatvfs` without allocating blocks.
        let huge = ((i64::MAX as u64) / ALIGNMENT as u64) * ALIGNMENT as u64;
        match DiskFile::create(&path, huge) {
            Err(FileError::Open { source, .. }) if source.raw_os_error() == Some(libc::EINVAL) => {
                let _ = fs::remove_file(&path);
                return;
            }
            Err(FileError::Allocate { source, .. }) => {
                assert_eq!(source.raw_os_error(), Some(libc::ENOSPC));
            }
            other => panic!("expected ENOSPC Allocate error, got {other:?}"),
        }
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
        let _ = fs::remove_file(&path);
    }
}
