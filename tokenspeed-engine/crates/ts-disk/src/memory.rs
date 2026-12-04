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

//! Page-aligned anonymous memory, mapped for the process: the staging a
//! peer push reads disk blocks into before it sends them.

use std::{
    fs::File,
    io::{self, BufRead, BufReader},
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    ptr::NonNull,
};

/// Whether Linux VMAs cover the entire range, regardless of access permissions.
pub(crate) fn is_range_mapped(address: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    // SAFETY: sysconf takes a constant and does not dereference a pointer.
    let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .expect("sysconf(_SC_PAGESIZE)");
    assert!(
        page_size.is_power_of_two(),
        "page size must be a power of two"
    );
    let page_mask = page_size - 1;
    let page_start = address & !page_mask;
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let Some(aligned_end) = end.checked_add(page_mask).map(|end| end & !page_mask) else {
        return false;
    };
    let aligned_len = aligned_end - page_start;
    // SAFETY: msync takes a virtual address and length, which need not be mapped.
    // With flags 0 it checks VMA coverage without accessing pages or syncing data.
    unsafe { libc::msync(page_start as *mut libc::c_void, aligned_len, 0) == 0 }
}

/// Whether Linux VMAs currently cover the entire range with the required CPU
/// access permission (`w` when `writable` is true for disk reads, or `r` when
/// `writable` is false for disk writes).
///
/// This is a point-in-time snapshot; callers must keep registered regions
/// mapped with stable permissions until retirement. Falls back to coverage-only
/// [`is_range_mapped`] if `/proc/self/maps` cannot be read; bounce transfers
/// still perform fault-safe copies through [`BounceMemory`].
pub(crate) fn is_range_accessible(address: usize, len: usize, writable: bool) -> bool {
    if len == 0 {
        return false;
    }
    // SAFETY: sysconf takes a constant and does not dereference a pointer.
    let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .expect("sysconf(_SC_PAGESIZE)");
    assert!(
        page_size.is_power_of_two(),
        "page size must be a power of two"
    );
    let page_mask = page_size - 1;
    let page_start = address & !page_mask;
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let Some(aligned_end) = end.checked_add(page_mask).map(|end| end & !page_mask) else {
        return false;
    };
    let Ok(maps) = File::open("/proc/self/maps") else {
        return is_range_mapped(address, len);
    };
    is_range_accessible_in_reader(BufReader::new(maps), page_start, aligned_end, writable)
        .unwrap_or_else(|| is_range_mapped(address, len))
}

fn is_range_accessible_in_reader(
    reader: impl BufRead,
    page_start: usize,
    aligned_end: usize,
    writable: bool,
) -> Option<bool> {
    let mut covered = page_start;
    for line in reader.lines() {
        let Ok(line) = line else {
            return None;
        };
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Some((vma_start, vma_end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(vma_start), Ok(vma_end)) = (
            usize::from_str_radix(vma_start, 16),
            usize::from_str_radix(vma_end, 16),
        ) else {
            continue;
        };
        if vma_end <= covered {
            continue;
        }
        if vma_start > covered {
            return Some(false);
        }
        let perm_bytes = perms.as_bytes();
        let has_read = perm_bytes.first() == Some(&b'r');
        let has_write = perm_bytes.get(1) == Some(&b'w');
        if if writable { !has_write } else { !has_read } {
            return Some(false);
        }
        covered = vma_end.min(aligned_end);
        if covered == aligned_end {
            return Some(true);
        }
    }
    Some(false)
}

/// Maximum number of contiguous `memfd` shards used when a finite soft
/// `RLIMIT_FSIZE` cap is smaller than the requested bounce pool.
const MAX_BOUNCE_SHARDS: usize = 64;

/// Page-aligned bounce storage backed by one or more contiguous `memfd`
/// `MAP_SHARED` mappings.
///
/// Direct I/O (`O_DIRECT` / `io_uring` fixed buffers) targets the mapped
/// address, while copies to and from caller addresses go through `pread` /
/// `pwrite` on the backing `memfd`(s). Because the kernel copies via
/// `copy_to_user` / `copy_from_user`, device-pinned `VM_PFNMAP`/`VM_IO`
/// mappings remain supported while unmapped, insufficient-permission,
/// `PROT_NONE`, or concurrently unmapped caller ranges return `EFAULT` instead
/// of `SIGSEGV`. The syscalls operate on whichever mapping occupies the caller
/// address at syscall time without retaining VMA identity from
/// `/proc/self/maps`; callers must still keep registered regions stably mapped
/// until retirement. When a soft `RLIMIT_FSIZE` cap is smaller than `size`, the
/// mapping is transparently sharded across up to [`MAX_BOUNCE_SHARDS`]
/// page-aligned `memfd` files mapped contiguously, and `ftruncate` blocks
/// synchronous `SIGXFSZ` on the allocating thread so live limit changes still
/// fail cleanly with `EFBIG`.
#[derive(Debug)]
pub(crate) struct BounceMemory {
    base: NonNull<u8>,
    size: usize,
    shard_size: usize,
    fds: Vec<OwnedFd>,
    #[cfg(test)]
    lifetime: std::sync::Arc<()>,
}

// SAFETY: the mapping and memfd(s) are owned by this value and only accessed on
// disjoint slots by the owning worker.
unsafe impl Send for BounceMemory {}
// SAFETY: shared references only read immutable address/size metadata or issue
// positioned pread/pwrite syscalls on disjoint offsets.
unsafe impl Sync for BounceMemory {}

struct MmapGuard {
    base: NonNull<u8>,
    size: usize,
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping reserved by `BounceMemory::map` on error.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.size);
        }
    }
}

/// Temporarily blocks `SIGXFSZ` on the calling thread while `ftruncate` runs
/// so a concurrent drop in the process-wide `RLIMIT_FSIZE` returns `EFBIG`
/// cleanly instead of terminating the process with the default signal action.
struct BlockSigxfsz {
    old_mask: libc::sigset_t,
    was_blocked: bool,
}

impl BlockSigxfsz {
    fn enter() -> io::Result<Self> {
        // SAFETY: `sigset_t` is POD and initialized immediately via `sigemptyset`.
        let mut block: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut old_mask: libc::sigset_t = unsafe { std::mem::zeroed() };
        // SAFETY: initializes `block` to contain only `SIGXFSZ`.
        unsafe {
            libc::sigemptyset(&mut block);
            libc::sigaddset(&mut block, libc::SIGXFSZ);
        }
        // SAFETY: blocks `SIGXFSZ` on the current thread only and saves the prior mask.
        let rc = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &block, &mut old_mask) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        // SAFETY: `old_mask` was initialized by `pthread_sigmask` above.
        let was_blocked = unsafe { libc::sigismember(&old_mask, libc::SIGXFSZ) == 1 };
        Ok(Self {
            old_mask,
            was_blocked,
        })
    }

    fn drain_if_unblocked(&self) {
        if self.was_blocked {
            return;
        }
        // SAFETY: `sigset_t` is POD and initialized via `sigemptyset`.
        let mut wait_set: libc::sigset_t = unsafe { std::mem::zeroed() };
        let zero = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: non-blocking `sigtimedwait` drains the synchronous
        // thread-directed `SIGXFSZ` queued by our failed `ftruncate` before
        // `Drop` restores the thread's original signal mask.
        unsafe {
            libc::sigemptyset(&mut wait_set);
            libc::sigaddset(&mut wait_set, libc::SIGXFSZ);
            for _ in 0..64 {
                if libc::sigtimedwait(&wait_set, std::ptr::null_mut(), &zero) >= 0 {
                    break;
                }
                if io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break;
                }
            }
        }
    }
}

impl Drop for BlockSigxfsz {
    fn drop(&mut self) {
        // SAFETY: restores the exact thread signal mask recorded by `enter`.
        unsafe {
            let _ = libc::pthread_sigmask(libc::SIG_SETMASK, &self.old_mask, std::ptr::null_mut());
        }
    }
}

fn create_memfd_sized(size: usize) -> io::Result<OwnedFd> {
    let off_size = libc::off_t::try_from(size)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bounce mapping too large"))?;
    // SAFETY: static NUL-terminated name with MFD_CLOEXEC.
    let raw_fd = unsafe { libc::memfd_create(c"ts-disk-bounce".as_ptr(), libc::MFD_CLOEXEC) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw_fd` is a fresh descriptor just returned by memfd_create.
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let sig_guard = BlockSigxfsz::enter()?;
    loop {
        // SAFETY: `fd` is owned and `off_size` is positive.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), off_size) } == 0 {
            break;
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if error.raw_os_error() == Some(libc::EFBIG) {
            sig_guard.drain_if_unblocked();
        }
        return Err(error);
    }
    Ok(fd)
}

fn soft_fsize_limit() -> io::Result<Option<u64>> {
    let mut limit = libc::rlimit {
        rlim_cur: libc::RLIM_INFINITY,
        rlim_max: libc::RLIM_INFINITY,
    };
    // SAFETY: `limit` is valid writable storage for getrlimit.
    if unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if limit.rlim_cur == libc::RLIM_INFINITY {
        return Ok(None);
    }
    #[allow(clippy::useless_conversion)]
    let bytes = u64::try_from(limit.rlim_cur).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "RLIMIT_FSIZE soft limit exceeds u64 range",
        )
    })?;
    Ok(Some(bytes))
}

impl BounceMemory {
    pub(crate) fn map(size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an empty bounce mapping",
            ));
        }
        let fsize_limit = soft_fsize_limit()?;
        let (base, shard_size, fds) = if fsize_limit
            .is_none_or(|limit| u64::try_from(size).is_ok_and(|bytes| bytes <= limit))
        {
            let fd = create_memfd_sized(size)?;
            // SAFETY: maps the memfd we just sized; MAP_SHARED shares the exact
            // shmem page-cache pages between DMA/O_DIRECT and pread/pwrite copies.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let base = NonNull::new(base.cast()).expect("mmap returns a non-null mapping");
            (base, size, vec![fd])
        } else {
            let limit = fsize_limit.expect("checked Some");
            // SAFETY: sysconf takes a constant and does not dereference a pointer.
            let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
                .ok()
                .filter(|&p| p > 0 && p.is_power_of_two())
                .unwrap_or(4096);
            let shard_size = usize::try_from(limit).unwrap_or(usize::MAX) & !(page_size - 1);
            if shard_size == 0 || size.div_ceil(shard_size) > MAX_BOUNCE_SHARDS {
                return Err(io::Error::from_raw_os_error(libc::EFBIG));
            }
            // SAFETY: reserves a contiguous anonymous virtual address range of
            // `size` bytes to be populated with page-aligned MAP_SHARED shards.
            let raw_base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    size,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw_base == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let guard = MmapGuard {
                base: NonNull::new(raw_base.cast()).expect("mmap returns a non-null mapping"),
                size,
            };
            let mut fds = Vec::with_capacity(size.div_ceil(shard_size));
            let mut offset = 0usize;
            while offset < size {
                let len = (size - offset).min(shard_size);
                let fd = create_memfd_sized(len)?;
                // SAFETY: `offset` is a multiple of `page_size` and
                // `[offset, offset + len)` lies inside the reserved `guard` range.
                let mapped = unsafe {
                    libc::mmap(
                        guard.base.as_ptr().add(offset).cast(),
                        len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_FIXED,
                        fd.as_raw_fd(),
                        0,
                    )
                };
                if mapped == libc::MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }
                fds.push(fd);
                offset += len;
            }
            let base = guard.base;
            std::mem::forget(guard);
            (base, shard_size, fds)
        };
        #[cfg(target_os = "linux")]
        // SAFETY: `base..base+size` is the mapping just created above.
        unsafe {
            let _ = libc::madvise(base.as_ptr().cast(), size, libc::MADV_NOHUGEPAGE);
            if libc::madvise(base.as_ptr().cast(), size, libc::MADV_DONTFORK) != 0 {
                let error = io::Error::last_os_error();
                crate::dispatch::log_error_contained(|| {
                    tracing::warn!(
                        %error,
                        "madvise(MADV_DONTFORK) failed on disk bounce memory"
                    );
                });
            }
        }
        Ok(Self {
            base,
            size,
            shard_size,
            fds,
            #[cfg(test)]
            lifetime: std::sync::Arc::new(()),
        })
    }

    #[cfg(test)]
    pub(crate) fn lifetime(&self) -> std::sync::Weak<()> {
        std::sync::Arc::downgrade(&self.lifetime)
    }

    pub(crate) fn address(&self) -> usize {
        self.base.as_ptr() as usize
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Fault-safe copy from caller memory into this bounce pool at `offset`.
    pub(crate) fn copy_from_caller(
        &self,
        offset: usize,
        caller_address: usize,
        len: usize,
    ) -> Result<(), i32> {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.size),
            "bounce write past the mapping"
        );
        let mut copied = 0;
        while copied < len {
            let cur = offset + copied;
            let shard_idx = cur / self.shard_size;
            let shard_off = cur % self.shard_size;
            let step = (len - copied).min(self.shard_size - shard_off);
            let file_off = libc::off_t::try_from(shard_off).expect("bounce offset fits off_t");
            // SAFETY: `self.fds[shard_idx]` is owned and `pwrite` accesses
            // caller memory through kernel `copy_from_user`, returning EFAULT
            // on invalid pages.
            let written = unsafe {
                libc::pwrite(
                    self.fds[shard_idx].as_raw_fd(),
                    (caller_address + copied) as *const libc::c_void,
                    step,
                    file_off,
                )
            };
            if written < 0 {
                let errno = io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if errno == libc::EINTR {
                    continue;
                }
                return Err(errno);
            }
            if written == 0 {
                return Err(libc::EFAULT);
            }
            copied += written as usize;
        }
        Ok(())
    }

    /// Fault-safe copy from this bounce pool at `offset` into caller memory.
    pub(crate) fn copy_to_caller(
        &self,
        offset: usize,
        caller_address: usize,
        len: usize,
    ) -> Result<(), i32> {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.size),
            "bounce read past the mapping"
        );
        let mut copied = 0;
        while copied < len {
            let cur = offset + copied;
            let shard_idx = cur / self.shard_size;
            let shard_off = cur % self.shard_size;
            let step = (len - copied).min(self.shard_size - shard_off);
            let file_off = libc::off_t::try_from(shard_off).expect("bounce offset fits off_t");
            // SAFETY: `self.fds[shard_idx]` is owned and `pread` writes caller
            // memory through kernel `copy_to_user`, returning EFAULT on invalid
            // or read-only pages.
            let read = unsafe {
                libc::pread(
                    self.fds[shard_idx].as_raw_fd(),
                    (caller_address + copied) as *mut libc::c_void,
                    step,
                    file_off,
                )
            };
            if read < 0 {
                let errno = io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if errno == libc::EINTR {
                    continue;
                }
                return Err(errno);
            }
            if read == 0 {
                return Err(libc::EFAULT);
            }
            copied += read as usize;
        }
        Ok(())
    }
}

impl Drop for BounceMemory {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping created in `map`; `self.fds` drop after.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.size);
        }
    }
}

/// An anonymous private mapping, unmapped on drop.
#[derive(Debug)]
pub struct Memory {
    base: NonNull<u8>,
    size: usize,
}

// SAFETY: the mapping is plain memory owned by this value; the copies below
// take `&self`/`&mut self` like any buffer.
unsafe impl Send for Memory {}
// SAFETY: as above; shared references only read the address and size.
unsafe impl Sync for Memory {}

impl Memory {
    /// Map `size` bytes of zeroed memory.
    pub fn map(size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an empty mapping",
            ));
        }
        // SAFETY: a fresh anonymous mapping, owned by the returned value.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        #[cfg(target_os = "linux")]
        // SAFETY: `base..base+size` is the private mapping just created above
        // (without MAP_POPULATE, so no pages are faulted in yet). Applied to
        // every `ts_disk::Memory` allocation (such as peer-push staging rings):
        // disable THP so `io_uring_register_buffers` (`FOLL_LONGTERM`) does not
        // fail on transparent huge pages, and mark `MADV_DONTFORK` so a child
        // process cannot trigger COW on DMA-pinned pages.
        unsafe {
            let _ = libc::madvise(base, size, libc::MADV_NOHUGEPAGE);
            if libc::madvise(base, size, libc::MADV_DONTFORK) != 0 {
                tracing::warn!(
                    error = %io::Error::last_os_error(),
                    "madvise(MADV_DONTFORK) failed on disk staging memory"
                );
            }
        }
        Ok(Self {
            base: NonNull::new(base.cast()).expect("mmap returns a non-null mapping"),
            size,
        })
    }

    /// The mapping's first byte.
    pub fn address(&self) -> usize {
        self.base.as_ptr() as usize
    }

    /// Its length.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Copy `bytes` in at `offset`. No job may be using this range.
    pub fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.size),
            "a copy past the mapping"
        );
        // SAFETY: the range lies inside the mapping, checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.base.as_ptr().add(offset),
                bytes.len(),
            );
        }
    }

    /// Move `len` bytes between two (possibly overlapping) ranges inside this
    /// mapping (`memmove` semantics). Caller must ensure exclusive ownership
    /// of both source and destination sub-ranges (no concurrent I/O or DMA).
    pub fn move_within(&self, src_offset: usize, dst_offset: usize, len: usize) {
        if len == 0 || src_offset == dst_offset {
            return;
        }
        let src_end = src_offset
            .checked_add(len)
            .expect("source range overflow in Memory::move_within");
        let dst_end = dst_offset
            .checked_add(len)
            .expect("destination range overflow in Memory::move_within");
        assert!(
            src_end <= self.size && dst_end <= self.size,
            "move_within past the mapping"
        );
        // SAFETY: both ranges lie inside `self.base..self.base+self.size`,
        // verified above; `ptr::copy` handles arbitrary overlap.
        unsafe {
            std::ptr::copy(
                self.base.as_ptr().add(src_offset),
                self.base.as_ptr().add(dst_offset),
                len,
            );
        }
    }

    /// Copy `len` bytes between two non-overlapping ranges inside this mapping.
    /// Caller must ensure exclusive ownership of both source and destination
    /// sub-ranges (no concurrent I/O or DMA touching either range).
    pub fn copy_within(&self, src_offset: usize, dst_offset: usize, len: usize) {
        let src_end = src_offset
            .checked_add(len)
            .expect("source range overflow in Memory::copy_within");
        let dst_end = dst_offset
            .checked_add(len)
            .expect("destination range overflow in Memory::copy_within");
        assert!(
            src_end <= self.size && dst_end <= self.size,
            "copy_within past the mapping"
        );
        assert!(
            src_end <= dst_offset || dst_end <= src_offset,
            "copy_within ranges overlap"
        );
        // SAFETY: both ranges lie inside `self.base..self.base+self.size` and
        // are non-overlapping, verified by the assertions above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.base.as_ptr().add(src_offset),
                self.base.as_ptr().add(dst_offset),
                len,
            );
        }
    }

    /// Copy out `bytes.len()` bytes at `offset`. No job may be writing this
    /// range.
    pub fn read_at(&self, offset: usize, bytes: &mut [u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.size),
            "a copy past the mapping"
        );
        // SAFETY: the range lies inside the mapping, checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.base.as_ptr().add(offset),
                bytes.as_mut_ptr(),
                bytes.len(),
            );
        }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly the mapping `map` created.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Memory;

    #[test]
    fn copy_within_and_move_within_handle_disjoint_and_overlapping_ranges() {
        let mut mem = Memory::map(4096).unwrap();
        let pattern: Vec<u8> = (0u8..=255).collect();
        mem.write_at(128, &pattern);

        // Disjoint copy_within.
        mem.copy_within(128, 1024, pattern.len());
        let mut out = vec![0u8; pattern.len()];
        mem.read_at(1024, &mut out);
        assert_eq!(out, pattern);

        // Overlapping backward move_within (mirrors in-place span compaction).
        mem.move_within(128, 64, pattern.len());
        mem.read_at(64, &mut out);
        assert_eq!(out, pattern);

        // Overlapping forward move_within.
        mem.move_within(64, 100, pattern.len());
        mem.read_at(100, &mut out);
        assert_eq!(out, pattern);

        // Zero-length and self-move are no-ops.
        mem.move_within(100, 100, pattern.len());
        mem.move_within(100, 200, 0);
        mem.read_at(100, &mut out);
        assert_eq!(out, pattern);
    }

    #[test]
    fn range_accessibility_checks_direction_permissions_and_adjacent_vmas() {
        use super::is_range_accessible_in_reader;
        use std::io::Cursor;

        let maps = "\
00001000-00002000 -w-p 00000000 00:00 0\n\
00002000-00003000 rw-p 00000000 00:00 0\n\
00003000-00004000 r--p 00000000 00:00 0\n\
00004000-00005000 ---p 00000000 00:00 0\n\
00006000-00007000 rw-p 00000000 00:00 0\n";

        let check = |start, end, writable| {
            is_range_accessible_in_reader(Cursor::new(maps), start, end, writable).unwrap()
        };

        // Write-only VMA: valid for disk Read (writable=true), invalid for disk Write.
        assert!(check(0x1000, 0x2000, true));
        assert!(!check(0x1000, 0x2000, false));

        // Adjacent -w-p + rw-p: valid for disk Read across boundary, invalid for disk Write.
        assert!(check(0x1000, 0x3000, true));
        assert!(!check(0x1000, 0x3000, false));

        // Read-only VMA: valid for disk Write (writable=false), invalid for disk Read.
        assert!(!check(0x3000, 0x4000, true));
        assert!(check(0x3000, 0x4000, false));

        // Adjacent rw-p + r--p: valid for disk Write across boundary, invalid for disk Read.
        assert!(!check(0x2000, 0x4000, true));
        assert!(check(0x2000, 0x4000, false));

        // PROT_NONE VMA: invalid for both directions.
        assert!(!check(0x4000, 0x5000, true));
        assert!(!check(0x4000, 0x5000, false));

        // Gap between 0x5000 and 0x6000: invalid for both directions.
        assert!(!check(0x2000, 0x7000, false));
        assert!(!check(0x5000, 0x7000, true));

        // Isolated rw-p VMA: valid for both directions.
        assert!(check(0x6000, 0x7000, true));
        assert!(check(0x6000, 0x7000, false));
    }

    #[test]
    fn bounce_memory_respects_rlimit_fsize_without_sigxfsz() {
        // Mutating RLIMIT_FSIZE affects the whole process; run in an isolated
        // subprocess so other tests never see the lowered limit.
        const SUBPROCESS_ENV: &str = "TS_DISK_RUN_FSIZE_SUBPROCESS";
        if std::env::var_os(SUBPROCESS_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "memory::tests::bounce_memory_respects_rlimit_fsize_without_sigxfsz",
                    "--nocapture",
                ])
                .env(SUBPROCESS_ENV, "1")
                .output()
                .expect("spawn isolated fsize test subprocess");
            assert!(
                output.status.success(),
                "isolated fsize test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let mut original = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: original is valid writable storage for getrlimit.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut original) },
            0
        );

        // 1. Soft limit smaller than one page returns EFBIG cleanly without SIGXFSZ,
        //    both through BounceMemory::map and when create_memfd_sized hits ftruncate
        //    directly (simulating a concurrent RLIMIT_FSIZE drop after getrlimit).
        let tiny = libc::rlimit {
            rlim_cur: 0,
            rlim_max: original.rlim_max,
        };
        // SAFETY: isolated subprocess.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &tiny) }, 0);
        assert_eq!(super::soft_fsize_limit().unwrap(), Some(0));
        let err = super::BounceMemory::map(page_size).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EFBIG));
        let direct_err = super::create_memfd_sized(page_size).unwrap_err();
        assert_eq!(direct_err.raw_os_error(), Some(libc::EFBIG));

        // 2. Soft limit of 2 pages shards a 4-page BounceMemory cleanly across 2 memfds
        //    and copies across the shard boundary without SIGXFSZ.
        let sharded_limit = libc::rlimit {
            rlim_cur: (2 * page_size) as libc::rlim_t,
            rlim_max: original.rlim_max,
        };
        // SAFETY: isolated subprocess.
        assert_eq!(
            unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &sharded_limit) },
            0
        );
        let bounce = super::BounceMemory::map(4 * page_size).unwrap();
        assert_eq!(bounce.fds.len(), 2);
        assert_eq!(bounce.size(), 4 * page_size);
        let mut src = Memory::map(4 * page_size).unwrap();
        let dst = Memory::map(4 * page_size).unwrap();
        let pattern: Vec<u8> = (0..4 * page_size)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        src.write_at(0, &pattern);
        bounce
            .copy_from_caller(0, src.address(), pattern.len())
            .unwrap();
        // Verify mapped memory reflects sharded pwrite across the shard boundary.
        let mapped_view =
            // SAFETY: bounce mapping is valid for 4 * page_size bytes.
            unsafe { std::slice::from_raw_parts(bounce.address() as *const u8, pattern.len()) };
        assert_eq!(mapped_view, pattern.as_slice());
        // Copy back across the shard boundary via pread.
        bounce
            .copy_to_caller(page_size, dst.address(), 2 * page_size)
            .unwrap();
        let mut out = vec![0u8; 2 * page_size];
        dst.read_at(0, &mut out);
        assert_eq!(out, &pattern[page_size..3 * page_size]);
    }
}
