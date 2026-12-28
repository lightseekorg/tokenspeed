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
    path::Path,
    ptr::NonNull,
};

/// The system page size, a power of two.
///
/// # Panics
///
/// If `sysconf(_SC_PAGESIZE)` fails or reports a size that is not a power of
/// two.
pub(crate) fn page_size() -> usize {
    // SAFETY: sysconf takes a constant and does not dereference a pointer.
    let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .expect("sysconf(_SC_PAGESIZE)");
    assert!(
        page_size.is_power_of_two(),
        "page size must be a power of two"
    );
    page_size
}

/// Whether Linux VMAs cover the entire range, regardless of access permissions.
pub(crate) fn is_range_mapped(address: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let page_size = page_size();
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
    let page_size = page_size();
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

/// Classification of whether a virtual-memory range overlaps Linux `VM_HUGETLB`
/// pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HugeTlbKind {
    /// Confirmed not to overlap any `VM_HUGETLB` mapping (either every
    /// overlapping VMA in `/proc/self/maps` is anonymous with device `00:00`
    /// and inode `0`, or `/proc/self/smaps` was read cleanly with no
    /// `VmFlags: ht` overlap).
    Ordinary,
    /// Confirmed to overlap a `VM_HUGETLB` mapping (`VmFlags: ... ht ...` in
    /// `/proc/self/smaps`).
    HugeTlb,
    /// Could not be determined because `/proc/self/smaps` could not be opened
    /// or read after `/proc/self/maps` did not rule out file-backed overlap.
    /// Callers skip `IORING_REGISTER_BUFFERS` (routing to `DirectUnfixed`) to
    /// avoid risking a Linux 5.10 HugeTLB registration stall, while keeping
    /// staging-ring allocation on ordinary pages.
    Unknown,
}

impl HugeTlbKind {
    /// Whether this range should bypass `io_uring` fixed-buffer registration.
    pub const fn skip_fixed_registration(self) -> bool {
        matches!(self, Self::HugeTlb | Self::Unknown)
    }
}

/// Whether `[address, address + len)` is confirmed to overlap a Linux
/// `VM_HUGETLB` mapping.
///
/// Returns `false` for empty or overflowing ranges, or when `/proc/self/smaps`
/// cannot be read.
pub fn is_hugetlb_range(address: usize, len: usize) -> bool {
    hugetlb_range_kinds(&[(address, len)]).first() == Some(&HugeTlbKind::HugeTlb)
}

/// Per-range classification indicating whether each `[address, address + len)`
/// range overlaps a Linux `VM_HUGETLB` mapping (`VmFlags: ... ht ...` in
/// `/proc/self/smaps`).
///
/// Linux 5.10's `IORING_REGISTER_BUFFERS` spends quadratic kernel CPU time
/// across HugeTLB iovecs in one ring, stalling multi-10 GiB pools for
/// minutes. Routing HugeTLB (and unverified [`HugeTlbKind::Unknown`]) pieces
/// to `DirectUnfixed` skips that fixed-buffer registration stall and starts on
/// the unregistered `O_DIRECT` path (falling back lazily to bounce I/O only on
/// runtime `-EFAULT`).
///
/// Pre-filters against `/proc/self/maps` first (no page-table walk): pure
/// anonymous mappings carry device `00:00` and inode `0`, whereas Linux
/// HugeTLB mappings (anonymous `MAP_HUGETLB` `/anon_hugepage (deleted)`,
/// `hugetlbfs`/`memfd`, and SysV `SHM_HUGETLB` — whose first segment in an IPC
/// namespace has `shmid`/inode `0` with a non-zero device such as `00:01`)
/// carry a non-zero device or inode. Queried ranges that overlap only
/// `dev == 00:00 && inode == 0` VMAs return [`HugeTlbKind::Ordinary`] without
/// opening `/proc/self/smaps`.
///
/// If `/proc/self/smaps` cannot be opened or read, any valid range not already
/// ruled out as anonymous by `/proc/self/maps` returns [`HugeTlbKind::Unknown`]
/// with a warning so `io_uring` safely bypasses fixed registration instead of
/// risking a Linux 5.10 stall.
pub(crate) fn hugetlb_range_kinds(ranges: &[(usize, usize)]) -> Vec<HugeTlbKind> {
    hugetlb_range_kinds_from_paths(
        ranges,
        Path::new("/proc/self/maps"),
        Path::new("/proc/self/smaps"),
    )
}

fn hugetlb_range_kinds_from_paths(
    ranges: &[(usize, usize)],
    maps_path: &Path,
    smaps_path: &Path,
) -> Vec<HugeTlbKind> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let Some(max_end) = ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .filter_map(|&(start, len)| start.checked_add(len))
        .max()
    else {
        return vec![HugeTlbKind::Ordinary; ranges.len()];
    };
    let maps_file_backed = File::open(maps_path)
        .and_then(|maps| maps_file_backed_mask(BufReader::new(maps), ranges, max_end))
        .ok();
    if let Some(mask) = &maps_file_backed {
        if !mask.iter().any(|&file_backed| file_backed) {
            return vec![HugeTlbKind::Ordinary; ranges.len()];
        }
    }
    let fallback_unknown = || -> Vec<HugeTlbKind> {
        ranges
            .iter()
            .enumerate()
            .map(|(idx, &(start, len))| {
                if len == 0
                    || start.checked_add(len).is_none()
                    || maps_file_backed.as_ref().is_some_and(|mask| !mask[idx])
                {
                    HugeTlbKind::Ordinary
                } else {
                    HugeTlbKind::Unknown
                }
            })
            .collect()
    };
    let smaps = match File::open(smaps_path) {
        Ok(file) => file,
        Err(error) => {
            tracing::warn!(
                %error,
                "failed to open /proc/self/smaps; treating unverified ranges as unknown HugeTLB backing"
            );
            return fallback_unknown();
        }
    };
    let hugetlb_vmas = match hugetlb_vmas_in_reader(BufReader::new(smaps), Some(max_end)) {
        Ok(vmas) => vmas,
        Err(error) => {
            tracing::warn!(
                %error,
                "failed to read /proc/self/smaps; treating unverified ranges as unknown HugeTLB backing"
            );
            return fallback_unknown();
        }
    };
    mark_overlapping_ranges(ranges, &hugetlb_vmas)
        .into_iter()
        .map(|is_huge| {
            if is_huge {
                HugeTlbKind::HugeTlb
            } else {
                HugeTlbKind::Ordinary
            }
        })
        .collect()
}

fn parse_maps_vma_entry(line: &[u8]) -> Option<(usize, usize, bool)> {
    let mut fields = line
        .split(|&b| b.is_ascii_whitespace())
        .filter(|field| !field.is_empty());
    let range = fields.next()?;
    let perms = fields.next()?;
    if perms.len() != 4
        || !matches!(perms[0], b'r' | b'-')
        || !matches!(perms[1], b'w' | b'-')
        || !matches!(perms[2], b'x' | b'-')
        || !matches!(perms[3], b'p' | b's')
    {
        return None;
    }
    let dash = range.iter().position(|&b| b == b'-')?;
    let vma_start = std::str::from_utf8(&range[..dash]).ok()?;
    let vma_end = std::str::from_utf8(&range[dash + 1..]).ok()?;
    let vma_start = usize::from_str_radix(vma_start, 16).ok()?;
    let vma_end = usize::from_str_radix(vma_end, 16).ok()?;
    if vma_start >= vma_end {
        return None;
    }
    let _offset = fields.next();
    let dev = fields.next();
    let inode = fields.next();
    // Pure anonymous VMAs have device `00:00` and inode `0`. Linux HugeTLB
    // mappings (anonymous MAP_HUGETLB `/anon_hugepage`, hugetlbfs/memfd files,
    // and SysV SHM_HUGETLB whose first segment in an IPC namespace reports
    // shmid/inode `0` on a non-zero device such as `00:01`) always carry a
    // non-zero device or inode. Treat missing or unexpected columns
    // conservatively as file-backed so `/proc/self/smaps` runs.
    let file_backed = dev != Some(b"00:00") || inode != Some(b"0");
    Some((vma_start, vma_end, file_backed))
}

fn parse_vma_header(line: &[u8]) -> Option<(usize, usize)> {
    parse_maps_vma_entry(line).map(|(start, end, _)| (start, end))
}

fn maps_file_backed_mask(
    mut reader: impl BufRead,
    ranges: &[(usize, usize)],
    max_end: usize,
) -> io::Result<Vec<bool>> {
    let Some(min_start) = ranges
        .iter()
        .filter(|&&(start, len)| len > 0 && start.checked_add(len).is_some())
        .map(|&(start, _)| start)
        .min()
    else {
        return Ok(vec![false; ranges.len()]);
    };
    let mut file_backed_vmas = Vec::new();
    let mut line = Vec::with_capacity(256);
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let Some((vma_start, vma_end, file_backed)) = parse_maps_vma_entry(&line) else {
            continue;
        };
        if vma_start >= max_end {
            break;
        }
        if file_backed && vma_end > min_start {
            file_backed_vmas.push((vma_start, vma_end));
        }
    }
    if file_backed_vmas.is_empty() {
        return Ok(vec![false; ranges.len()]);
    }
    let merged = merge_sorted_intervals(file_backed_vmas);
    Ok(mark_overlapping_ranges(ranges, &merged))
}

fn merge_sorted_intervals(mut intervals: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}

fn hugetlb_vmas_in_reader(
    mut reader: impl BufRead,
    max_end: Option<usize>,
) -> io::Result<Vec<(usize, usize)>> {
    let mut current_vma = None;
    let mut hugetlb_vmas = Vec::new();
    let mut line = Vec::with_capacity(256);
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if let Some(vma) = parse_vma_header(&line) {
            if max_end.is_some_and(|limit| vma.0 >= limit) {
                break;
            }
            current_vma = Some(vma);
        } else if let Some(flags) = line.strip_prefix(b"VmFlags:") {
            if let Some(vma) = current_vma.take() {
                if flags
                    .split(|&b| b.is_ascii_whitespace())
                    .any(|flag| flag == b"ht")
                {
                    hugetlb_vmas.push(vma);
                }
            }
        }
    }
    Ok(merge_sorted_intervals(hugetlb_vmas))
}

pub(crate) fn mark_overlapping_ranges(
    ranges: &[(usize, usize)],
    sorted_vmas: &[(usize, usize)],
) -> Vec<bool> {
    if sorted_vmas.is_empty() {
        return vec![false; ranges.len()];
    }
    ranges
        .iter()
        .map(|&(start, len)| {
            if len == 0 {
                return false;
            }
            let Some(end) = start.checked_add(len) else {
                return false;
            };
            let idx = sorted_vmas.partition_point(|&(_, vma_end)| vma_end <= start);
            idx < sorted_vmas.len() && sorted_vmas[idx].0 < end
        })
        .collect()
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
        assert_eq!(
            // SAFETY: `fsize_limit` is a valid out-pointer for `RLIMIT_FSIZE`.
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
    mapped_len: usize,
    hugetlb: bool,
}

// SAFETY: the mapping is plain memory owned by this value; the copies below
// take `&self`/`&mut self` like any buffer.
unsafe impl Send for Memory {}
// SAFETY: as above; shared references only read the address and size.
unsafe impl Sync for Memory {}

/// Linux 2 MiB explicit HugeTLB page size.
#[cfg(target_os = "linux")]
const HUGEPAGE_2M: usize = 2 << 20;

/// Fault one byte per 2 MiB page via `readv` from `/dev/zero`.
///
/// Unlike a userspace store, a kernel copy returns `EFAULT` (or a short read)
/// if the cgroup hugetlb quota or NUMA mempolicy rejects the allocation,
/// instead of terminating the process with `SIGBUS`.
///
/// # Safety
///
/// `base..base + mapped_len` must be a mapped region exclusively owned by the
/// caller (with no concurrent readers or writers), and `mapped_len` must be a
/// multiple of [`HUGEPAGE_2M`]. All writes go through the kernel via
/// `/dev/zero` `readv`, so any non-writable or unbacked page is reported as an
/// I/O error (for example `EFAULT`) rather than raising `SIGBUS` or `SIGSEGV`.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn prefault_hugetlb_pages(
    base: NonNull<u8>,
    mapped_len: usize,
) -> io::Result<()> {
    debug_assert_eq!(mapped_len % HUGEPAGE_2M, 0);
    const MAX_BATCH_PAGES: usize = 1024;
    let zeros = File::open("/dev/zero")?;
    let mut iovs = Vec::with_capacity(MAX_BATCH_PAGES);
    let mut offset = 0usize;
    while offset < mapped_len {
        iovs.clear();
        while offset < mapped_len && iovs.len() < MAX_BATCH_PAGES {
            // SAFETY: `offset < mapped_len` within the caller-owned mapped
            // region `base..base + mapped_len`.
            let ptr = unsafe { base.as_ptr().add(offset) }.cast::<libc::c_void>();
            iovs.push(libc::iovec {
                iov_base: ptr,
                iov_len: 1,
            });
            offset += HUGEPAGE_2M;
        }
        let mut done = 0usize;
        while done < iovs.len() {
            let remaining = &iovs[done..];
            let iovcnt = libc::c_int::try_from(remaining.len())
                .expect("batch capped at MAX_BATCH_PAGES <= IOV_MAX");
            // SAFETY: `zeros` is an open `/dev/zero` fd and each `iovec`
            // targets 1 byte inside the caller's exclusively owned mapping;
            // kernel `readv` returns an error (such as `EFAULT`) on any
            // non-writable or unbacked page.
            let n = unsafe { libc::readv(zeros.as_raw_fd(), remaining.as_ptr(), iovcnt) };
            if n < 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(error);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short /dev/zero read while prefaulting 2 MiB HugeTLB pages",
                ));
            }
            done += n as usize;
        }
    }
    Ok(())
}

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
            mapped_len: size,
            hugetlb: false,
        })
    }

    /// Map `size` bytes backed by 2 MiB Linux HugeTLB pages, prefaulted so
    /// pool/cgroup/NUMA exhaustion surfaces as an error rather than `SIGBUS`.
    ///
    /// The underlying mapping is rounded up to a 2 MiB multiple (used for
    /// `madvise` and `munmap`), while [`Memory::size`] preserves the requested
    /// logical `size`.
    pub fn map_hugetlb(size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an empty mapping",
            ));
        }
        #[cfg(target_os = "linux")]
        {
            let mapped_len = size.checked_next_multiple_of(HUGEPAGE_2M).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "HugeTLB mapping size overflows",
                )
            })?;
            // SAFETY: fresh anonymous 2 MiB HugeTLB mapping owned by `mem`.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    mapped_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_HUGETLB
                        | libc::MAP_HUGE_2MB,
                    -1,
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            // Wrap immediately so any error during madvise/prefault unmaps the
            // full `mapped_len` without leaking HugeTLB pages.
            let mem = Self {
                base: NonNull::new(base.cast()).expect("mmap returns a non-null mapping"),
                size,
                mapped_len,
                hugetlb: true,
            };
            // SAFETY: `base..base+mapped_len` is the HugeTLB mapping just created.
            unsafe {
                if libc::madvise(base, mapped_len, libc::MADV_DONTFORK) != 0 {
                    tracing::warn!(
                        error = %io::Error::last_os_error(),
                        "madvise(MADV_DONTFORK) failed on HugeTLB disk staging memory"
                    );
                }
            }
            // SAFETY: `mem.base..mem.base + mapped_len` is the writable 2 MiB-
            // aligned mapping just created above and exclusively owned by `mem`.
            unsafe { prefault_hugetlb_pages(mem.base, mapped_len) }?;
            Ok(mem)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "2 MiB HugeTLB mapping is only supported on Linux",
            ))
        }
    }

    /// Map `size` bytes backed by 2 MiB HugeTLB pages when available, falling
    /// back to standard anonymous pages [`Memory::map`] on failure.
    pub fn map_prefer_hugetlb(size: usize) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "an empty mapping",
            ));
        }
        match Self::map_hugetlb(size) {
            Ok(mem) => Ok(mem),
            Err(error) => {
                tracing::warn!(
                    bytes = size,
                    %error,
                    "2 MiB HugeTLB staging allocation unavailable; falling back to standard pages"
                );
                Self::map(size)
            }
        }
    }

    /// Whether this mapping is backed by explicit Linux HugeTLB pages.
    pub fn is_hugetlb(&self) -> bool {
        self.hugetlb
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
        // SAFETY: unmaps the exact `mapped_len` created in `map`/`map_hugetlb`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast(), self.mapped_len);
        }
    }
}

#[cfg(test)]
pub(crate) static HUGETLB_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    fn hugetlb_smaps_parser_detects_ht_flag_and_range_overlaps() {
        use super::{hugetlb_vmas_in_reader, mark_overlapping_ranges, merge_sorted_intervals};
        use std::io::Cursor;

        // Include raw non-UTF-8 bytes in both ordinary and HugeTLB pathnames,
        // a VMA without VmFlags, THP (hg), and adjacent/nested HugeTLB ranges.
        let mut smaps = Vec::new();
        smaps.extend_from_slice(
            b"7f0000000000-7f0000200000 r--p 00000000 00:00 0 /tmp/bad\xffname\n",
        );
        smaps.extend_from_slice(b"Size:               2048 kB\n");
        smaps.extend_from_slice(b"7f0000200000-7f0000400000 rw-p 00000000 00:00 0\n");
        smaps.extend_from_slice(b"Size:               2048 kB\n");
        smaps.extend_from_slice(b"VmFlags: rd wr mr mw me ac hg sd\n");
        smaps.extend_from_slice(
            b"7f0000400000-7f0000800000 rw-p 00000000 00:0e 12345 /anon_hugepage (deleted)\n",
        );
        smaps.extend_from_slice(b"Size:               4096 kB\n");
        smaps.extend_from_slice(b"KernelPageSize:     2048 kB\n");
        smaps.extend_from_slice(b"VmFlags: rd wr mr mw me de ht\n");
        smaps.extend_from_slice(
            b"7f0000800000-7f0000c00000 rw-s 00000000 00:10 67890 /mnt/huge/\xfe\xffpool\n",
        );
        smaps.extend_from_slice(b"Size:               4096 kB\n");
        smaps.extend_from_slice(b"KernelPageSize:     2048 kB\n");
        smaps.extend_from_slice(b"VmFlags: rd wr sh mr mw me ms ht\n");
        smaps.extend_from_slice(
            b"7f0001000000-7f0041000000 rw-p 00000000 00:0e 99999 /anon_hugepage (deleted)\n",
        );
        smaps.extend_from_slice(b"Size:            1048576 kB\n");
        smaps.extend_from_slice(b"KernelPageSize:  1048576 kB\n");
        smaps.extend_from_slice(b"VmFlags: rd wr mr mw me de ht\n");

        let vmas = hugetlb_vmas_in_reader(Cursor::new(&smaps), None).unwrap();
        // Adjacent [0x400000, 0x800000) and [0x800000, 0xc00000) merge cleanly.
        assert_eq!(
            vmas,
            vec![
                (0x7f00_0040_0000, 0x7f00_00c0_0000),
                (0x7f00_0100_0000, 0x7f00_4100_0000),
            ]
        );
        // `max_end` stops scanning once VMAs pass the highest queried end.
        assert_eq!(
            hugetlb_vmas_in_reader(Cursor::new(&smaps), Some(0x7f00_0100_0000)).unwrap(),
            vec![(0x7f00_0040_0000, 0x7f00_00c0_0000)]
        );

        let ranges = [
            (0x7f00_0000_0000, 0x20_0000), // missing VmFlags + non-UTF-8 path -> false
            (0x7f00_0020_0000, 0x20_0000), // THP (hg), not HugeTLB -> false
            (0x7f00_0040_0000, 0x40_0000), // exact anonymous 2 MiB HugeTLB -> true
            (0x7f00_0030_0000, 0x20_0000), // partial overlap into HugeTLB head -> true
            (0x7f00_00b0_0000, 0x20_0000), // partial overlap on HugeTLB tail -> true
            (0x7f00_0030_0000, 0xa0_0000), // strictly enclosing HugeTLB VMA -> true
            (0x7f00_0080_0000, 0x10_0000), // file-backed hugetlbfs (non-UTF-8 path) -> true
            (0x7f00_00c0_0000, 0x40_0000), // exact gap between adjacent VMAs -> false
            (0x7f00_0100_0000, 0x1000),    // 1 GiB HugeTLB -> true
            (0x7f00_0040_0000, 0),         // zero-length -> false
            (usize::MAX - 0xfff, 0x2000),  // arithmetic overflow -> false
        ];
        assert_eq!(
            mark_overlapping_ranges(&ranges, &vmas),
            vec![false, false, true, true, true, true, true, false, true, false, false]
        );

        // Nested/overlapping intervals merge before binary search.
        let merged = merge_sorted_intervals(vec![(0x2000, 0x3000), (0x1000, 0x5000)]);
        assert_eq!(merged, vec![(0x1000, 0x5000)]);
        assert_eq!(
            mark_overlapping_ranges(&[(0x3500, 0x500), (0x5000, 0x1000)], &merged),
            vec![true, false]
        );
    }

    #[test]
    fn bounce_memory_copies_roundtrip_and_returns_efault_on_invalid_address() {
        let page_size = crate::memory::page_size().max(4096);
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
        assert_eq!(
            bounce.copy_from_caller(0, partial.address(), total),
            (page_size, Err(libc::EFAULT))
        );
        assert_eq!(
            bounce.copy_to_caller(0, partial.address(), total),
            (page_size, Err(libc::EFAULT))
        );
    }

    #[test]
    fn map_hugetlb_rejects_invalid_sizes_and_prefer_hugetlb_round_trips() {
        let _hugetlb_lock = super::HUGETLB_TESTS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            Memory::map_hugetlb(0).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            Memory::map_prefer_hugetlb(0).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        #[cfg(target_os = "linux")]
        assert_eq!(
            Memory::map_hugetlb(usize::MAX).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );

        // Non-2 MiB-aligned logical size: succeeds via HugeTLB when 2 MiB pages
        // are provisioned, or falls back cleanly to standard anonymous pages.
        let logical = (3 << 20) + 4096;
        let mut mem = Memory::map_prefer_hugetlb(logical).unwrap();
        assert_eq!(mem.size(), logical);
        assert_eq!(
            mem.is_hugetlb(),
            super::is_hugetlb_range(mem.address(), mem.size())
        );

        let pattern: Vec<u8> = (0..4096).map(|i| ((i * 29 + 11) & 0xff) as u8).collect();
        mem.write_at(0, &pattern);
        mem.write_at(logical - pattern.len(), &pattern);
        let mut head = vec![0u8; pattern.len()];
        let mut tail = vec![0u8; pattern.len()];
        mem.read_at(0, &mut head);
        mem.read_at(logical - pattern.len(), &mut tail);
        assert_eq!(head, pattern);
        assert_eq!(tail, pattern);
        drop(mem);

        // On hosts with provisioned 2 MiB HugeTLB pages, verify direct
        // `map_hugetlb` reports `is_hugetlb() == true`, preserves logical size,
        // and releases pages cleanly on drop.
        #[cfg(target_os = "linux")]
        match Memory::map_hugetlb(logical) {
            Ok(mut huge) => {
                assert!(huge.is_hugetlb());
                assert_eq!(huge.size(), logical);
                assert!(super::is_hugetlb_range(huge.address(), huge.size()));
                assert!(huge.mapped_len >= logical);
                assert_eq!(huge.mapped_len % super::HUGEPAGE_2M, 0);
                huge.write_at(logical - pattern.len(), &pattern);
                let mut got = vec![0u8; pattern.len()];
                huge.read_at(logical - pattern.len(), &mut got);
                assert_eq!(got, pattern);
            }
            Err(error) => {
                eprintln!(
                    "skipping direct Memory::map_hugetlb check: 2 MiB HugeTLB unavailable ({error})"
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_hugetlb_pages_touches_writable_pages_and_reports_efault() {
        // Exercises `/dev/zero` `readv` prefaulting and mid-batch `-EFAULT`
        // error propagation deterministically on hosts with 0 HugePages.
        let total = 2 * super::HUGEPAGE_2M;
        let mut mem = Memory::map(total).unwrap();
        mem.write_at(0, &[0xAB]);
        mem.write_at(super::HUGEPAGE_2M, &[0xCD]);
        let base = std::ptr::NonNull::new(mem.address() as *mut u8).unwrap();
        // SAFETY: `mem` is a freshly mapped, exclusively owned writable region
        // whose length `2 * HUGEPAGE_2M` is a multiple of `HUGEPAGE_2M`.
        unsafe { super::prefault_hugetlb_pages(base, total) }.unwrap();
        let mut check = [0u8; 1];
        mem.read_at(0, &mut check);
        assert_eq!(check[0], 0);
        mem.read_at(super::HUGEPAGE_2M, &mut check);
        assert_eq!(check[0], 0);

        // Protect the second 2 MiB slice read-only so the second iovec faults
        // inside kernel `readv` and returns `EFAULT` rather than crashing.
        assert_eq!(
            // SAFETY: changing protection on the second half of our owned mapping.
            unsafe {
                libc::mprotect(
                    (mem.address() + super::HUGEPAGE_2M) as *mut libc::c_void,
                    super::HUGEPAGE_2M,
                    libc::PROT_READ,
                )
            },
            0
        );
        // SAFETY: `base..base + total` is mapped, exclusively owned by `mem`
        // with no concurrent access, and `total` is a multiple of `HUGEPAGE_2M`;
        // `prefault_hugetlb_pages` writes strictly through kernel `readv` and
        // reports non-writable pages as `EFAULT`.
        let err = unsafe { super::prefault_hugetlb_pages(base, total) }.unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EFAULT));
    }

    #[test]
    fn maps_prefilter_skips_anonymous_vmas_and_flags_file_backed_overlaps() {
        use std::io::Cursor;

        let mut maps = Vec::new();
        maps.extend_from_slice(
            b"00001000-00002000 r-xp 00000000 08:01 12345 /usr/lib/libfoo.so\n\
              00004000-00008000 rw-p 00000000 00:00 0\n\
              00008000-0000c000 rw-p 00000000 00:00 0 [heap]\n\
              00010000-00012000 rw-s 00000000 00:0e 98765 /anon_hugepage (deleted)\n\
              00014000-00016000 rw-s 00000000 00:01 0 /SYSV00000000 (deleted)\n\
              00020000-00022000 rw-p 00000000 08:01 55555 /tmp/nonutf8-\xff-file\n\
              00030000-00032000 rw-p\n\
              00040000-00042000 rw-s 00000000 00:0e 77777 /anon_hugepage (deleted)\n",
        );

        let check = |ranges: &[(usize, usize)]| {
            let max_end = ranges
                .iter()
                .filter(|&&(_, len)| len > 0)
                .filter_map(|&(s, l)| s.checked_add(l))
                .max()
                .unwrap_or(0);
            super::maps_file_backed_mask(Cursor::new(&maps), ranges, max_end)
                .unwrap()
                .into_iter()
                .any(|hit| hit)
        };

        // Pure anonymous ranges (inode 0) skip `/proc/self/smaps`, even when
        // unrelated file-backed VMAs exist before and after them.
        assert!(!check(&[(0x4000, 0x4000)]));
        assert!(!check(&[(0x4000, 0x8000)]));
        // Unmapped gap between VMAs also skips `smaps`.
        assert!(!check(&[(0x0000c000, 0x4000)]));
        // Empty / overflowing ranges skip `smaps`.
        assert!(!check(&[(0x10000, 0), (usize::MAX, 0x1000)]));

        // Anonymous MAP_HUGETLB VMA (`dev != 00:00` and `inode != 0`) triggers `smaps`.
        assert!(check(&[(0x10000, 0x1000)]));
        // SysV SHM_HUGETLB segment with shmid/inode 0 but non-zero device (`00:01`)
        // must also trigger `smaps`.
        assert!(check(&[(0x14000, 0x1000)]));
        // Mixed anonymous + HugeTLB query triggers `smaps` only for the latter.
        assert_eq!(
            super::maps_file_backed_mask(
                Cursor::new(&maps),
                &[(0x4000, 0x4000), (0x11000, 0x1000)],
                0x12000,
            )
            .unwrap(),
            vec![false, true]
        );
        // Non-UTF-8 file-backed path parses safely and triggers `smaps`.
        assert!(check(&[(0x20000, 0x1000)]));
        // Missing inode column is treated conservatively as file-backed.
        assert!(check(&[(0x30000, 0x1000)]));
        // Early stop does not mistake a later file-backed VMA past `max_end`.
        assert!(!check(&[(0x00004000, 0x4000), (0x00022000, 0x2000)]));
    }

    #[test]
    fn smaps_failure_marks_unverified_ranges_unknown_to_skip_fixed_registration() {
        use super::HugeTlbKind;
        use std::path::Path;

        let anon = Memory::map(4096).unwrap();
        let file_backed = super::BounceMemory::map(4096).unwrap();
        let missing = Path::new("/proc/self/nonexistent-ts-disk-test-path");
        let real_maps = Path::new("/proc/self/maps");

        // When `/proc/self/maps` succeeds and `/proc/self/smaps` fails:
        // anonymous range is proven Ordinary, while file-backed (memfd) range
        // cannot be verified and becomes Unknown (skipping fixed registration).
        let mixed = super::hugetlb_range_kinds_from_paths(
            &[
                (anon.address(), anon.size()),
                (file_backed.address(), file_backed.size()),
                (0x1000, 0),
            ],
            real_maps,
            missing,
        );
        assert_eq!(
            mixed,
            vec![
                HugeTlbKind::Ordinary,
                HugeTlbKind::Unknown,
                HugeTlbKind::Ordinary
            ]
        );
        assert!(!mixed[0].skip_fixed_registration());
        assert!(mixed[1].skip_fixed_registration());

        // When both `/proc/self/maps` and `/proc/self/smaps` fail, every valid
        // range becomes Unknown so `io_uring` never risks registering HugeTLB.
        let both_missing = super::hugetlb_range_kinds_from_paths(
            &[(anon.address(), anon.size()), (usize::MAX, 4096)],
            missing,
            missing,
        );
        assert_eq!(
            both_missing,
            vec![HugeTlbKind::Unknown, HugeTlbKind::Ordinary]
        );
        assert!(both_missing[0].skip_fixed_registration());
    }
}
