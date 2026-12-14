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

/// Page-aligned bounce storage backed by a `memfd` `MAP_SHARED` mapping.
///
/// Direct I/O (`O_DIRECT` / `io_uring` fixed buffers) targets the mapped
/// address, while copies to and from caller addresses go through `pread` /
/// `pwrite` on the backing `memfd`. Because the kernel copies via
/// `copy_to_user` / `copy_from_user`, device-pinned `VM_PFNMAP`/`VM_IO`
/// mappings remain supported while unmapped, insufficient-permission, or
/// `PROT_NONE` caller ranges return `EFAULT` instead of `SIGSEGV`.
#[derive(Debug)]
pub(crate) struct BounceMemory {
    base: NonNull<u8>,
    size: usize,
    fd: OwnedFd,
    #[cfg(test)]
    lifetime: std::sync::Arc<()>,
}

// SAFETY: the mapping and memfd are owned by this value and only accessed on
// disjoint slots by the owning worker.
unsafe impl Send for BounceMemory {}
// SAFETY: shared references only read immutable address/size metadata or issue
// positioned pread/pwrite syscalls on disjoint offsets.
unsafe impl Sync for BounceMemory {}

impl BounceMemory {
    pub(crate) fn map(size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an empty bounce mapping",
            ));
        }
        let off_size = libc::off_t::try_from(size)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bounce mapping too large"))?;
        let mut fsize_limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // Check RLIMIT_FSIZE before ftruncate so an oversized bounce mapping
        // returns EFBIG instead of raising default-fatal SIGXFSZ.
        // SAFETY: `fsize_limit` is a valid out-pointer for `RLIMIT_FSIZE`.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut fsize_limit) },
            0,
            "getrlimit(RLIMIT_FSIZE)"
        );
        if fsize_limit.rlim_cur != libc::RLIM_INFINITY && (size as u64) > fsize_limit.rlim_cur {
            return Err(io::Error::from_raw_os_error(libc::EFBIG));
        }
        // SAFETY: static NUL-terminated name with MFD_CLOEXEC.
        let raw_fd = unsafe { libc::memfd_create(c"ts-disk-bounce".as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw_fd` is a fresh descriptor just returned by memfd_create.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        loop {
            // SAFETY: `fd` is owned and `off_size` is positive.
            if unsafe { libc::ftruncate(fd.as_raw_fd(), off_size) } == 0 {
                break;
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(error);
        }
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
        let base = NonNull::new(base.cast::<u8>()).expect("mmap returns a non-null mapping");
        #[cfg(target_os = "linux")]
        // SAFETY: `base..base+size` is the mapping just created above.
        unsafe {
            let _ = libc::madvise(base.as_ptr().cast(), size, libc::MADV_NOHUGEPAGE);
            if libc::madvise(base.as_ptr().cast(), size, libc::MADV_DONTFORK) != 0 {
                let error = io::Error::last_os_error();
                tracing::warn!(%error, "madvise(MADV_DONTFORK) failed on disk bounce memory");
            }
        }
        Ok(Self {
            base,
            size,
            fd,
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
    /// Returns `(bytes_copied, outcome)` so partial transfers before a fault
    /// (e.g., `EFAULT` on a later page) are still accounted.
    pub(crate) fn copy_from_caller(
        &self,
        offset: usize,
        caller_address: usize,
        len: usize,
    ) -> (usize, Result<(), i32>) {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.size),
            "bounce write past the mapping"
        );
        let mut copied = 0;
        while copied < len {
            let file_off =
                libc::off_t::try_from(offset + copied).expect("bounce offset fits off_t");
            // SAFETY: `self.fd` is owned and `pwrite` accesses caller memory
            // through kernel `copy_from_user`, returning EFAULT on invalid pages.
            let written = unsafe {
                libc::pwrite(
                    self.fd.as_raw_fd(),
                    (caller_address + copied) as *const libc::c_void,
                    len - copied,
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
                return (copied, Err(errno));
            }
            if written == 0 {
                return (copied, Err(libc::EFAULT));
            }
            copied += written as usize;
        }
        (copied, Ok(()))
    }

    /// Fault-safe copy from this bounce pool at `offset` into caller memory.
    /// Returns `(bytes_copied, outcome)` so partial transfers before a fault
    /// (e.g., `EFAULT` on a later page) are still accounted.
    pub(crate) fn copy_to_caller(
        &self,
        offset: usize,
        caller_address: usize,
        len: usize,
    ) -> (usize, Result<(), i32>) {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.size),
            "bounce read past the mapping"
        );
        let mut copied = 0;
        while copied < len {
            let file_off =
                libc::off_t::try_from(offset + copied).expect("bounce offset fits off_t");
            // SAFETY: `self.fd` is owned and `pread` writes caller memory
            // through kernel `copy_to_user`, returning EFAULT on invalid or
            // read-only pages.
            let read = unsafe {
                libc::pread(
                    self.fd.as_raw_fd(),
                    (caller_address + copied) as *mut libc::c_void,
                    len - copied,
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
                return (copied, Err(errno));
            }
            if read == 0 {
                return (copied, Err(libc::EFAULT));
            }
            copied += read as usize;
        }
        (copied, Ok(()))
    }
}

impl Drop for BounceMemory {
    fn drop(&mut self) {
        // SAFETY: unmaps the mapping created in `map`; `self.fd` drops after.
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
    fn bounce_memory_copies_roundtrip_and_returns_efault_on_invalid_address() {
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .expect("positive page size")
            .max(4096);
        let total = 2 * page_size;
        let bounce = super::BounceMemory::map(total).unwrap();
        let mut src = Memory::map(total).unwrap();
        let dst = Memory::map(total).unwrap();
        let pattern: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        src.write_at(0, &pattern);
        assert_eq!(
            bounce.copy_from_caller(0, src.address(), pattern.len()),
            (pattern.len(), Ok(()))
        );
        assert_eq!(
            bounce.copy_to_caller(0, dst.address(), pattern.len()),
            (pattern.len(), Ok(()))
        );
        let mut out = vec![0u8; pattern.len()];
        dst.read_at(0, &mut out);
        assert_eq!(out, pattern);
        assert_eq!(
            bounce.copy_from_caller(0, page_size, page_size),
            (0, Err(libc::EFAULT))
        );
        assert_eq!(
            bounce.copy_to_caller(0, page_size, page_size),
            (0, Err(libc::EFAULT))
        );

        // Partial copy before EFAULT on the second page reports bytes copied.
        let mut partial = Memory::map(total).unwrap();
        partial.write_at(0, &pattern);
        // SAFETY: protecting the second page of our owned anonymous mapping.
        assert_eq!(
            unsafe {
                libc::mprotect(
                    (partial.address() + page_size) as *mut libc::c_void,
                    page_size,
                    libc::PROT_NONE,
                )
            },
            0
        );
        assert_eq!(
            bounce.copy_from_caller(0, partial.address(), total),
            (page_size, Err(libc::EFAULT))
        );
        assert_eq!(
            bounce.copy_to_caller(0, partial.address(), total),
            (page_size, Err(libc::EFAULT))
        );
    }
}
