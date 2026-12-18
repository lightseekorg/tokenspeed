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

//! The Mooncake transfer engine and store client, owned by the engine host.
//!
//! `tokenspeed-mooncake` ships `libtokenspeed_transfer_engine.so` beside its
//! Python module: TokenSpeed's C entry points
//! (`mooncake/include/transfer_engine_tokenspeed.h`), which behave as the
//! Python `TransferEngine` methods TokenSpeed calls. The store client comes
//! from the same wheel's `libmooncake_store.so` ([`store`]). The libraries
//! are loaded at run time, so building the host needs no Mooncake, an engine
//! without PD never loads the first and one without the L3 store never loads
//! the second.
//!
//! The synchronous WRITE entries must retire all work submitted by the call
//! before returning, including partial submission and errors. A failed write
//! can have modified part of the destination.

// The crate is the FFI boundary to the library.
#![allow(unsafe_code)]

use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

pub mod store;

#[cfg(test)]
#[path = "../tests/unit/engine.rs"]
mod tests;

/// The ABI of the entry points this crate calls.
const ABI_VERSION: c_int = 1;

/// The library's file name inside the `mooncake` package.
pub const LIBRARY_NAME: &str = "libtokenspeed_transfer_engine.so";

/// A failure of the transfer engine.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The library did not load or lacks an entry point.
    #[error("loading {path}: {source}")]
    Load {
        /// Where it was looked for.
        path: PathBuf,
        /// Why it failed.
        source: libloading::Error,
    },
    /// The library implements another ABI.
    #[error("{path} implements ABI {found}, this host needs {ABI_VERSION}")]
    Abi {
        /// The library.
        path: PathBuf,
        /// Its ABI.
        found: c_int,
    },
    /// The engine did not start.
    #[error("the transfer engine did not start on {0}")]
    Create(String),
    /// An argument holds a NUL byte.
    #[error("{0} holds a NUL byte")]
    Nul(&'static str),
    /// A memory registration failed.
    #[error("registering {length} bytes at {addr:#x} failed ({status})")]
    Register {
        /// The region.
        addr: usize,
        /// Its length.
        length: usize,
        /// The engine's status.
        status: c_int,
    },
    /// A deregistration failed.
    #[error("deregistering {addr:#x} failed ({status})")]
    Unregister {
        /// The region.
        addr: usize,
        /// The engine's status.
        status: c_int,
    },
    /// The library lacks the one-sided READ entries.
    #[error("{0} has no one-sided READ entry points")]
    NoReads(PathBuf),
    /// A transfer failed or timed out.
    #[error("transfer to {target} failed ({status})")]
    Transfer {
        /// The peer session.
        target: String,
        /// The engine's status.
        status: c_int,
    },
    /// The owner cancelled before admitting this native write.
    #[error("write cancelled before native submission")]
    WriteCancelled,
    /// A write descriptor cannot be represented by the transport.
    #[error("invalid write descriptor: {0}")]
    InvalidWrite(&'static str),
    /// The columns of a transfer disagree.
    #[error("transfer columns disagree: {0}")]
    Shape(&'static str),
    /// The store client did not connect.
    #[error("the store client did not connect to {master} ({status})")]
    Setup {
        /// The master's address.
        master: String,
        /// The client's status.
        status: c_int,
    },
    /// A store call failed as a whole.
    #[error("{call} failed ({status})")]
    Call {
        /// The call.
        call: &'static str,
        /// Its status.
        status: i64,
    },
}

type Create =
    unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *const c_char) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type RpcPort = unsafe extern "C" fn(*mut c_void) -> c_int;
type Register = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
type Unregister = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type Write = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const u64,
    *const u64,
    *const u64,
    usize,
) -> c_int;
type Read = Write;
type WritePages = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const i64,
    *const i64,
    usize,
    *const i64,
    usize,
    usize,
) -> c_int;

/// The loaded library.
pub struct Library {
    path: PathBuf,
    create: Create,
    destroy: Destroy,
    rpc_port: RpcPort,
    register: Register,
    unregister: Unregister,
    write: Write,
    write_pages: WritePages,
    /// The one-sided READs, added after ABI version 1 without changing it:
    /// absent from an older library.
    read: Option<Read>,
    read_pages: Option<WritePages>,
    /// Keeps the functions above mapped.
    // Provider threads and process-wide native state can outlive an engine.
    _library: std::mem::ManuallyDrop<libloading::Library>,
}

impl Library {
    /// Load the library at `path`.
    pub fn load(path: &Path) -> Result<Arc<Self>, Error> {
        let load_error = |source| Error::Load {
            path: path.to_owned(),
            source,
        };
        // SAFETY: loading runs the library's initializers, which only set up
        // the engine's statics.
        let library = std::mem::ManuallyDrop::new(
            unsafe { libloading::Library::new(path) }.map_err(load_error)?,
        );
        // SAFETY: each symbol has the C signature of
        // transfer_engine_tokenspeed.h at ABI_VERSION, checked first.
        unsafe {
            let abi: libloading::Symbol<unsafe extern "C" fn() -> c_int> = library
                .get(b"ts_mooncake_abi_version")
                .map_err(load_error)?;
            let found = abi();
            if found != ABI_VERSION {
                return Err(Error::Abi {
                    path: path.to_owned(),
                    found,
                });
            }
            Ok(Arc::new(Self {
                path: path.to_owned(),
                create: *library.get(b"ts_mooncake_create").map_err(load_error)?,
                destroy: *library.get(b"ts_mooncake_destroy").map_err(load_error)?,
                rpc_port: *library.get(b"ts_mooncake_rpc_port").map_err(load_error)?,
                register: *library.get(b"ts_mooncake_register").map_err(load_error)?,
                unregister: *library.get(b"ts_mooncake_unregister").map_err(load_error)?,
                write: *library.get(b"ts_mooncake_write").map_err(load_error)?,
                write_pages: *library
                    .get(b"ts_mooncake_write_pages")
                    .map_err(load_error)?,
                read: library.get::<Read>(b"ts_mooncake_read").ok().map(|f| *f),
                read_pages: library
                    .get::<WritePages>(b"ts_mooncake_read_pages")
                    .ok()
                    .map(|f| *f),
                _library: library,
            }))
        }
    }

    /// Where the library was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the library has the one-sided READ entries.
    pub fn reads(&self) -> bool {
        self.read.is_some() && self.read_pages.is_some()
    }
}

fn c_string(value: &str, name: &'static str) -> Result<CString, Error> {
    CString::new(value).map_err(|_| Error::Nul(name))
}

/// A started transfer engine.
///
/// Every operation may be called from several threads at once, as the
/// Python binding's are.
pub struct Engine {
    max_page_address: u64,
    library: Arc<Library>,
    raw: NonNull<c_void>,
    session_id: String,
    registered: Mutex<Registrations>,
    quarantined: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct Registrations {
    regions: Vec<Registration>,
    bytes: u64,
}

struct Registration {
    addr: usize,
    length: usize,
    _owner: Option<Arc<dyn Send + Sync>>,
}

// SAFETY: the engine's entry points lock what they share (the segment-handle
// cache) and the engine itself is thread-safe, as the Python binding relies
// on from its transfer worker threads.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

impl Engine {
    /// Start an engine on `hostname`, through peer-to-peer handshakes over
    /// `protocol`, on the devices `device_filter` names (comma-separated; empty
    /// for all). Its session id is `hostname:rpc_port`, with an IPv6 host in
    /// brackets.
    pub fn start(
        library: Arc<Library>,
        hostname: &str,
        protocol: &str,
        device_filter: &str,
    ) -> Result<Self, Error> {
        let host = c_string(hostname, "hostname")?;
        let metadata = c_string("P2PHANDSHAKE", "metadata server")?;
        let protocol = c_string(protocol, "protocol")?;
        let devices = c_string(device_filter, "device filter")?;
        // SAFETY: the strings outlive the call.
        let raw = unsafe {
            (library.create)(
                host.as_ptr(),
                metadata.as_ptr(),
                protocol.as_ptr(),
                devices.as_ptr(),
            )
        };
        let raw = NonNull::new(raw).ok_or_else(|| Error::Create(hostname.to_owned()))?;
        // SAFETY: `raw` is a started engine.
        let port = unsafe { (library.rpc_port)(raw.as_ptr()) };
        if port < 0 {
            // SAFETY: `raw` was just returned by `create` and is not wrapped in `Self` yet.
            unsafe { (library.destroy)(raw.as_ptr()) };
            return Err(Error::Create(hostname.to_owned()));
        }
        let session_id = if hostname.contains(':') && !hostname.starts_with('[') {
            format!("[{hostname}]:{port}")
        } else {
            format!("{hostname}:{port}")
        };
        Ok(Self {
            // Ascend Direct's page ABI checks signed 64-bit addresses. Other
            // devices can use the high bit of an address in a signed row.
            max_page_address: if protocol.to_bytes() == b"ascend_direct" {
                i64::MAX as u64
            } else {
                u64::MAX
            },
            library,
            raw,
            session_id,
            registered: Mutex::default(),
            quarantined: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// The id peers address this engine's memory by.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Register `length` bytes at `addr` (device or host memory) as a
    /// transfer source or destination.
    pub fn register(&self, addr: usize, length: usize) -> Result<(), Error> {
        self.register_region(addr, length, None)
    }

    /// Register a region and retain its backing allocation through native teardown.
    pub fn register_owned(
        &self,
        addr: usize,
        length: usize,
        owner: Arc<dyn Send + Sync>,
    ) -> Result<(), Error> {
        self.register_region(addr, length, Some(owner))
    }

    fn register_region(
        &self,
        addr: usize,
        length: usize,
        owner: Option<Arc<dyn Send + Sync>>,
    ) -> Result<(), Error> {
        let mut registered = self.registered.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the engine only records the range; the caller keeps it
        // mapped until it is deregistered.
        let status =
            unsafe { (self.library.register)(self.raw.as_ptr(), addr as *mut c_void, length) };
        if status != 0 {
            tracing::error!(addr, length, status, "Mooncake registration failed");
            return Err(Error::Register {
                addr,
                length,
                status,
            });
        }
        registered.regions.push(Registration {
            addr,
            length,
            _owner: owner,
        });
        registered.bytes += length as u64;
        tracing::info!(
            addr,
            length,
            registered_bytes = registered.bytes,
            "Mooncake region registered"
        );
        Ok(())
    }

    /// Retain the native handle and all registered owners until process exit.
    pub fn quarantine(&self) {
        let _registered = self.registered.lock().unwrap_or_else(|e| e.into_inner());
        self.quarantined
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Undo [`Engine::register`].
    pub fn unregister(&self, addr: usize) -> Result<(), Error> {
        let mut registered = self.registered.lock().unwrap_or_else(|e| e.into_inner());
        if self.quarantined.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::Unregister { addr, status: -1 });
        }
        // SAFETY: as in `register`.
        let status = unsafe { (self.library.unregister)(self.raw.as_ptr(), addr as *mut c_void) };
        if status != 0 {
            tracing::error!(
                addr,
                status,
                "Mooncake unregister failed, retaining registration"
            );
            return Err(Error::Unregister { addr, status });
        }
        let removed = registered
            .regions
            .iter()
            .rposition(|entry| entry.addr == addr)
            .map(|index| registered.regions.remove(index));
        if let Some(entry) = &removed {
            registered.bytes -= entry.length as u64;
        }
        tracing::info!(
            addr,
            status,
            length = removed.as_ref().map(|entry| entry.length),
            registered_bytes = registered.bytes,
            "Mooncake region unregistered"
        );
        drop(registered);
        drop(removed);
        Ok(())
    }

    /// WRITE spans to the peer session `target` and wait: span i copies
    /// `lengths[i]` bytes from local `sources[i]` to the peer's
    /// `destinations[i]`.
    pub fn write(
        &self,
        target: &str,
        sources: &[u64],
        destinations: &[u64],
        lengths: &[u64],
    ) -> Result<(), Error> {
        if sources.len() != destinations.len() || sources.len() != lengths.len() {
            return Err(Error::Shape("sources, destinations and lengths"));
        }
        let mut total = 0u64;
        for ((&src, &dst), &len) in sources.iter().zip(destinations).zip(lengths) {
            if len == 0 {
                continue;
            }
            if src == 0
                || dst == 0
                || src.checked_add(len).is_none()
                || dst.checked_add(len).is_none()
            {
                return Err(Error::InvalidWrite("span address range"));
            }
            total = total
                .checked_add(len)
                .filter(|&n| n <= i64::MAX as u64)
                .ok_or(Error::InvalidWrite("span batch length"))?;
        }
        let target_c = c_string(target, "target")?;
        // SAFETY: the columns hold `sources.len()` entries each and outlive
        // the call; the addresses are registered by the two engines.
        let status = unsafe {
            (self.library.write)(
                self.raw.as_ptr(),
                target_c.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                lengths.as_ptr(),
                sources.len(),
            )
        };
        if status != 0 {
            return Err(Error::Transfer {
                target: target.to_owned(),
                status,
            });
        }
        Ok(())
    }

    /// WRITE a pages x fields grid to `target` and wait; see
    /// [`PageGrid`].
    pub fn write_pages(
        &self,
        target: &str,
        grid: &PageGrid,
        max_batch_size: usize,
    ) -> Result<(), Error> {
        if grid.src_pages.len() != grid.dst_pages.len() {
            return Err(Error::Shape("source and destination pages"));
        }
        let target_c = c_string(target, "target")?;
        self.submit_page_grid(&target_c, grid, max_batch_size)
    }

    /// Validate the full grid and ask its owner once before the synchronous
    /// WRITE. Mooncake finishes an admitted grid in internal batches of at most
    /// `max_batch_size` descriptors (zero means one batch).
    pub fn write_pages_while(
        &self,
        target: &str,
        grid: &PageGrid,
        max_batch_size: usize,
        may_submit: impl FnOnce() -> bool,
    ) -> Result<(), Error> {
        let target_c = c_string(target, "target")?;
        if grid.checked_write_count(self.max_page_address)? == 0 {
            return Ok(());
        }
        if !may_submit() {
            return Err(Error::WriteCancelled);
        }
        self.submit_page_grid(&target_c, grid, max_batch_size)
    }

    fn submit_page_grid(
        &self,
        target_c: &CStr,
        grid: &PageGrid,
        max_batch_size: usize,
    ) -> Result<(), Error> {
        // SAFETY: callers validated the page column lengths. All three
        // columns outlive the synchronous call; each field contains five i64s.
        let status = unsafe {
            (self.library.write_pages)(
                self.raw.as_ptr(),
                target_c.as_ptr(),
                grid.src_pages.as_ptr(),
                grid.dst_pages.as_ptr(),
                grid.src_pages.len(),
                grid.fields.as_flattened().as_ptr(),
                grid.fields.len(),
                max_batch_size,
            )
        };
        if status != 0 {
            return Err(Error::Transfer {
                target: target_c.to_string_lossy().into_owned(),
                status,
            });
        }
        Ok(())
    }
}

impl Engine {
    /// READ spans from the peer session `target` and wait: span i copies
    /// `lengths[i]` bytes from the peer's `sources[i]` to local
    /// `destinations[i]`.
    pub fn read(
        &self,
        target: &str,
        sources: &[u64],
        destinations: &[u64],
        lengths: &[u64],
    ) -> Result<(), Error> {
        let read = self
            .library
            .read
            .ok_or_else(|| Error::NoReads(self.library.path.clone()))?;
        if sources.len() != destinations.len() || sources.len() != lengths.len() {
            return Err(Error::Shape("sources, destinations and lengths"));
        }
        let target_c = c_string(target, "target")?;
        // SAFETY: the columns hold `sources.len()` entries each and outlive
        // the call; the addresses are registered by the two engines.
        let status = unsafe {
            read(
                self.raw.as_ptr(),
                target_c.as_ptr(),
                sources.as_ptr(),
                destinations.as_ptr(),
                lengths.as_ptr(),
                sources.len(),
            )
        };
        if status != 0 {
            return Err(Error::Transfer {
                target: target.to_owned(),
                status,
            });
        }
        Ok(())
    }

    /// READ a pages x fields grid from `target` and wait: span (f, i) copies
    /// `fields[f][4]` bytes from the peer's `fields[f][0] + src_pages[i] *
    /// fields[f][1]` to local `fields[f][2] + dst_pages[i] * fields[f][3]`
    /// (see [`PageGrid`], whose source is the peer's here).
    pub fn read_pages(
        &self,
        target: &str,
        grid: &PageGrid,
        max_batch_size: usize,
    ) -> Result<(), Error> {
        let read_pages = self
            .library
            .read_pages
            .ok_or_else(|| Error::NoReads(self.library.path.clone()))?;
        if grid.src_pages.len() != grid.dst_pages.len() {
            return Err(Error::Shape("source and destination pages"));
        }
        let target_c = c_string(target, "target")?;
        let fields: Vec<i64> = grid.fields.iter().flatten().copied().collect();
        // SAFETY: as in `write_pages`; `fields` holds five values per field.
        let status = unsafe {
            read_pages(
                self.raw.as_ptr(),
                target_c.as_ptr(),
                grid.src_pages.as_ptr(),
                grid.dst_pages.as_ptr(),
                grid.src_pages.len(),
                fields.as_ptr(),
                grid.fields.len(),
                max_batch_size,
            )
        };
        if status != 0 {
            return Err(Error::Transfer {
                target: target.to_owned(),
                status,
            });
        }
        Ok(())
    }
}

static TEARDOWN_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a native unregister failed during engine teardown in this process.
pub fn teardown_failed() -> bool {
    TEARDOWN_FAILED.load(std::sync::atomic::Ordering::Acquire)
}

impl Drop for Engine {
    fn drop(&mut self) {
        let registered =
            std::mem::take(self.registered.get_mut().unwrap_or_else(|e| e.into_inner()));
        if self.quarantined.load(std::sync::atomic::Ordering::Acquire) {
            std::mem::forget(registered);
            return;
        }
        // Keep owners alive through native destruction.
        let mut remaining = registered.bytes;
        for entry in registered.regions.iter().rev() {
            // SAFETY: this address was registered on this live engine.
            let status =
                unsafe { (self.library.unregister)(self.raw.as_ptr(), entry.addr as *mut c_void) };
            if status != 0 {
                tracing::error!(
                    addr = entry.addr,
                    length = entry.length,
                    status,
                    registered_bytes = remaining,
                    "Mooncake unregister failed during shutdown"
                );
                *self.quarantined.get_mut() = true;
                std::mem::forget(registered);
                TEARDOWN_FAILED.store(true, std::sync::atomic::Ordering::Release);
                return;
            }
            remaining -= entry.length as u64;
            tracing::info!(
                addr = entry.addr,
                length = entry.length,
                status,
                registered_bytes = remaining,
                "Mooncake region unregistered during shutdown"
            );
        }
        // SAFETY: `raw` is this engine's, destroyed once.
        unsafe { (self.library.destroy)(self.raw.as_ptr()) };
    }
}

/// One page-gathered WRITE: span (f, i) copies `fields[f][4]` bytes from
/// `fields[f][0] + src_pages[i] * fields[f][1]` to
/// `fields[f][2] + dst_pages[i] * fields[f][3]`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PageGrid {
    /// Local pages.
    pub src_pages: Vec<i64>,
    /// The peer's pages, one per local page.
    pub dst_pages: Vec<i64>,
    /// Per field: source base, source page stride, destination base,
    /// destination page stride, length.
    pub fields: Vec<[i64; 5]>,
}

impl PageGrid {
    fn checked_write_count(&self, max_address: u64) -> Result<usize, Error> {
        if self.src_pages.len() != self.dst_pages.len() {
            return Err(Error::Shape("source and destination pages"));
        }
        if self.src_pages.is_empty() || self.fields.is_empty() {
            return Ok(0);
        }
        // With nonnegative strides, the largest page bounds every address in
        // a column. Validate the entire grid before passing it to Mooncake.
        let max_page = |pages: &[i64]| {
            pages.iter().try_fold(0, |max, &page| {
                u64::try_from(page)
                    .map(|value| max.max(value))
                    .map_err(|_| Error::InvalidWrite("negative page index"))
            })
        };
        let src_max = max_page(&self.src_pages)?;
        let dst_max = max_page(&self.dst_pages)?;
        let mut total = 0u128;
        for &[src, src_stride, dst, dst_stride, len] in &self.fields {
            if len <= 0 {
                return Err(Error::InvalidWrite("nonpositive page length"));
            }
            total += (len as u128) * self.src_pages.len() as u128;
            if total > i64::MAX as u128 {
                return Err(Error::InvalidWrite("page grid length"));
            }
            for (base, stride, max) in [(src, src_stride, src_max), (dst, dst_stride, dst_max)] {
                if base == 0 || stride < 0 {
                    return Err(Error::InvalidWrite("page base or stride"));
                }
                let end = (base as u64) as u128 + (max as u128) * stride as u128 + len as u128;
                if end > u128::from(max_address) {
                    return Err(Error::InvalidWrite("page address overflow"));
                }
            }
        }
        self.src_pages
            .len()
            .checked_mul(self.fields.len())
            .ok_or(Error::InvalidWrite("page descriptor count"))
    }
}
