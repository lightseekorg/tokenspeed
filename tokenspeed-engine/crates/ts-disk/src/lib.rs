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

//! Block I/O between registered memory and one local file, for the Disk
//! cache tier (`docs/rfcs/0006-disk-tier.md`).
//!
//! A job moves aligned ranges between the file and the memory the executor
//! was started with: the Host cache pool, which reads land in and writes
//! come from, and a peer push ring. Two backends run the same jobs and are
//! chosen explicitly: io_uring with per-piece fixed buffers where supported,
//! or a pool of threads calling `pread` and `pwrite`. Both open the file
//! with `O_DIRECT`, so every offset, address and length is a multiple of
//! [`ALIGNMENT`].
//!
//! Reads go ahead of writes. Writes clean the Host tier in the background:
//! they are paced to a byte budget, which protects the SSD's endurance, and
//! take at most a bounded share of the queue. A job reports once, after
//! every I/O it issued retired; memory an unfinished job names must not be
//! reused before then. Neither backend can stop an I/O the kernel already
//! has.
//!
//! The registered memory must stay mapped until [`Executor::close`] returns
//! `Ok(())` or a drained fault where [`CloseError::is_memory_safe_to_unmap`]
//! is true. After a caller wait timeout returns [`CloseError::TimedOut`], call
//! close again to confirm shutdown. If the executor is dropped or shut down
//! with unretired I/O or reaper start failure, keep the memory mapped for the
//! life of the process.

// The crate is the boundary to the kernel's I/O interfaces: it reads and
// writes memory by address.
#![allow(unsafe_code)]

mod bounce;
mod dispatch;
pub mod executor;
pub mod file;
pub mod memory;
mod psync;
mod uring;

pub use executor::{
    classify_hugetlb_pieces, Backend, CloseError, Direction, Executor, ExecutorConfig, Io, IoError,
    Job, JobId, JobReport, Pressure, RegistrationMode, RowOutcome, StartError, Stats, SubmitError,
    CLOSE_TIMEOUT,
};
pub use file::{DiskFile, FileError, ALIGNMENT};
pub use memory::{is_hugetlb_range, HugeTlbKind, Memory};
