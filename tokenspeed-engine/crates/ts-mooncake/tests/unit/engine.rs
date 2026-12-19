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

//! The real engine wrapper with only its native network calls replaced.

use std::{cell::RefCell, ffi::CStr};

use super::*;

unsafe extern "C" fn create(
    host: *const c_char,
    metadata: *const c_char,
    protocol: *const c_char,
    devices: *const c_char,
) -> *mut c_void {
    // SAFETY: Engine::start holds each C string for the call.
    let arguments = [host, metadata, protocol, devices]
        .map(|value| unsafe { CStr::from_ptr(value).to_str().unwrap().to_owned() });
    Box::into_raw(Box::new(arguments)).cast()
}

unsafe extern "C" fn destroy(raw: *mut c_void) {
    // SAFETY: create allocated this box; Engine::drop destroys it once.
    drop(unsafe { Box::from_raw(raw.cast::<[String; 4]>()) });
}

unsafe extern "C" fn rpc_port(_: *mut c_void) -> c_int {
    4321
}

unsafe extern "C" fn register(_: *mut c_void, _: *mut c_void, _: usize) -> c_int {
    0
}

unsafe extern "C" fn unregister(_: *mut c_void, _: *mut c_void) -> c_int {
    0
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Unregister(usize),
    Destroy,
    ReleaseBuffer,
}

thread_local! {
    static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
}

fn tracked_engine() -> Engine {
    unsafe extern "C" fn tracked_destroy(raw: *mut c_void) {
        EVENTS.with_borrow_mut(|events| events.push(Event::Destroy));
        // SAFETY: forwarded from the caller, which passes a handle it owns.
        unsafe { destroy(raw) };
    }
    unsafe extern "C" fn tracked_unregister(_: *mut c_void, addr: *mut c_void) -> c_int {
        EVENTS.with_borrow_mut(|events| events.push(Event::Unregister(addr as usize)));
        0
    }
    let mut library = library();
    let functions = Arc::get_mut(&mut library).unwrap();
    functions.destroy = tracked_destroy;
    functions.unregister = tracked_unregister;
    Engine::start(library, "127.0.0.1", "ascend_direct", "").unwrap()
}

#[test]
fn drop_unregisters_in_reverse_order_then_destroys_before_freeing_owned_memory() {
    struct Buffer([u8; 4096]);
    impl Drop for Buffer {
        fn drop(&mut self) {
            EVENTS.with_borrow_mut(|events| events.push(Event::ReleaseBuffer));
        }
    }
    let engine = tracked_engine();
    let buffer = Arc::new(Buffer([0; 4096]));
    let addr = buffer.0.as_ptr() as usize;
    engine.register(0x1000, 4096).unwrap();
    engine.register_owned(addr, 4096, buffer).unwrap();
    engine.register(0x3000, 4096).unwrap();
    drop(engine);
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [
            Event::Unregister(0x3000),
            Event::Unregister(addr),
            Event::Unregister(0x1000),
            Event::Destroy,
            Event::ReleaseBuffer,
        ]
    );
}

#[test]
fn explicit_unregister_leaves_only_remaining_addresses_for_drop() {
    let engine = tracked_engine();
    for addr in [0x1000, 0x2000, 0x3000, 0x4000] {
        engine.register(addr, 4096).unwrap();
    }
    engine.unregister(0x2000).unwrap();
    drop(engine);
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [
            Event::Unregister(0x2000),
            Event::Unregister(0x4000),
            Event::Unregister(0x3000),
            Event::Unregister(0x1000),
            Event::Destroy,
        ]
    );
}

unsafe extern "C" fn write(
    _: *mut c_void,
    _: *const c_char,
    _: *const u64,
    _: *const u64,
    _: *const u64,
    _: usize,
) -> c_int {
    0
}

type PageWrite = (String, PageGrid, usize);
thread_local! {
    // Each synchronous ABI call runs on its test's thread.
    static PAGE_WRITES: std::cell::RefCell<Vec<PageWrite>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe extern "C" fn write_pages(
    _: *mut c_void,
    target: *const c_char,
    src_pages: *const i64,
    dst_pages: *const i64,
    num_pages: usize,
    fields: *const i64,
    num_fields: usize,
    max_batch_size: usize,
) -> c_int {
    // SAFETY: the wrapper supplies the target C string, num_pages indices in
    // each page column, and num_fields contiguous five-element field rows.
    let call = unsafe {
        (
            CStr::from_ptr(target).to_str().unwrap().to_owned(),
            PageGrid {
                src_pages: std::slice::from_raw_parts(src_pages, num_pages).to_vec(),
                dst_pages: std::slice::from_raw_parts(dst_pages, num_pages).to_vec(),
                fields: std::slice::from_raw_parts(fields.cast::<[i64; 5]>(), num_fields).to_vec(),
            },
            max_batch_size,
        )
    };
    PAGE_WRITES.with_borrow_mut(|calls| calls.push(call));
    0
}

/// The last span READ: (target, sources, destinations, lengths), as the C
/// entry point names them: `sources` on the peer, `destinations` local.
type SpanRead = (String, Vec<u64>, Vec<u64>, Vec<u64>);
static LAST_SPAN_READ: std::sync::Mutex<Option<SpanRead>> = std::sync::Mutex::new(None);

unsafe extern "C" fn read(
    _: *mut c_void,
    target: *const c_char,
    sources: *const u64,
    destinations: *const u64,
    lengths: *const u64,
    count: usize,
) -> c_int {
    // SAFETY: Engine::read passes columns of `count` entries.
    let read = unsafe {
        (
            CStr::from_ptr(target).to_str().unwrap().to_owned(),
            std::slice::from_raw_parts(sources, count).to_vec(),
            std::slice::from_raw_parts(destinations, count).to_vec(),
            std::slice::from_raw_parts(lengths, count).to_vec(),
        )
    };
    *LAST_SPAN_READ.lock().unwrap() = Some(read);
    0
}

/// The last page READ: (target, source pages, destination pages, fields,
/// batch size).
type PageRead = (String, Vec<i64>, Vec<i64>, Vec<i64>, usize);
static LAST_PAGE_READ: std::sync::Mutex<Option<PageRead>> = std::sync::Mutex::new(None);

unsafe extern "C" fn read_pages(
    _: *mut c_void,
    target: *const c_char,
    src_pages: *const i64,
    dst_pages: *const i64,
    num_pages: usize,
    fields: *const i64,
    num_fields: usize,
    max_batch_size: usize,
) -> c_int {
    // SAFETY: Engine::read_pages passes columns of the counts it states.
    let read = unsafe {
        (
            CStr::from_ptr(target).to_str().unwrap().to_owned(),
            std::slice::from_raw_parts(src_pages, num_pages).to_vec(),
            std::slice::from_raw_parts(dst_pages, num_pages).to_vec(),
            std::slice::from_raw_parts(fields, num_fields * 5).to_vec(),
            max_batch_size,
        )
    };
    *LAST_PAGE_READ.lock().unwrap() = Some(read);
    0
}

/// A library of ABI version 1 from before the READ entries.
fn library() -> Arc<Library> {
    Arc::new(Library {
        path: PathBuf::from("test-process"),
        create,
        destroy,
        rpc_port,
        register,
        unregister,
        write,
        write_pages,
        read: None,
        read_pages: None,
        // All function pointers above live in this test process.
        _library: std::mem::ManuallyDrop::new(libloading::os::unix::Library::this().into()),
    })
}

/// A library with the READ entries.
fn library_with_reads() -> Arc<Library> {
    Arc::new(Library {
        path: PathBuf::from("test-process"),
        create,
        destroy,
        rpc_port,
        register,
        unregister,
        write,
        write_pages,
        read: Some(read),
        read_pages: Some(read_pages),
        _library: std::mem::ManuallyDrop::new(libloading::os::unix::Library::this().into()),
    })
}

#[test]
fn a_library_without_reads_refuses_a_read_and_says_so() {
    let library = library();
    assert!(!library.reads());
    let engine = Engine::start(library, "127.0.0.1", "rdma", "").unwrap();
    assert!(matches!(
        engine.read_pages("peer:1", &PageGrid::default(), 0),
        Err(Error::NoReads(_))
    ));
    assert!(matches!(
        engine.read("peer:1", &[], &[], &[]),
        Err(Error::NoReads(_))
    ));
}

#[test]
fn a_span_read_takes_the_peers_addresses_as_its_sources() {
    let engine = Engine::start(library_with_reads(), "127.0.0.1", "rdma", "").unwrap();
    engine
        .read("peer:1", &[0x1000, 0x2000], &[0x9000, 0xa000], &[64, 32])
        .unwrap();
    assert_eq!(
        LAST_SPAN_READ.lock().unwrap().clone(),
        Some((
            "peer:1".to_owned(),
            vec![0x1000, 0x2000],
            vec![0x9000, 0xa000],
            vec![64, 32]
        )),
        "the C entry point takes the peer's sources first and the local destinations second"
    );
}

#[test]
fn a_page_read_takes_the_peers_pages_as_its_source() {
    let library = library_with_reads();
    assert!(library.reads());
    let engine = Engine::start(library, "127.0.0.1", "rdma", "").unwrap();
    let grid = PageGrid {
        src_pages: vec![7, 9],
        dst_pages: vec![1, 2],
        fields: vec![[1000, 64, 2000, 32, 16]],
    };
    engine.read_pages("peer:1", &grid, 8).unwrap();
    assert_eq!(
        LAST_PAGE_READ.lock().unwrap().clone(),
        Some((
            "peer:1".to_owned(),
            vec![7, 9],
            vec![1, 2],
            vec![1000, 64, 2000, 32, 16],
            8
        ))
    );
}

#[test]
fn selected_protocol_reaches_the_native_engine() {
    for protocol in ["rdma", "ascend_direct"] {
        let engine = Engine::start(library(), "127.0.0.1", protocol, "device0").unwrap();
        // SAFETY: the fake native engine owns these arguments until drop.
        let arguments = unsafe { engine.raw.cast::<[String; 4]>().as_ref() };
        assert_eq!(
            arguments,
            &["127.0.0.1", "P2PHANDSHAKE", protocol, "device0"]
        );
        assert_eq!(engine.session_id(), "127.0.0.1:4321");
    }
}

#[test]
fn an_admitted_grid_is_one_native_write_and_the_next_grid_can_be_cancelled() {
    let engine = Engine::start(library(), "127.0.0.1", "ascend_direct", "").unwrap();
    let grid = PageGrid {
        src_pages: (0..4097).collect(),
        dst_pages: (0..4097).rev().collect(),
        fields: (0..32)
            .map(|f| {
                [
                    1_000_000 + f * 500_000,
                    64,
                    20_000_000 + f * 500_000,
                    96,
                    f + 1,
                ]
            })
            .collect(),
    };
    let next_grid = PageGrid {
        src_pages: vec![3],
        dst_pages: vec![8],
        fields: vec![[1000, 16, 2000, 32, 8]],
    };
    for limit in [0, 1, 4096, usize::MAX] {
        let mut checks = 0;
        let mut may_submit = || {
            checks += 1;
            checks == 1
        };
        engine
            .write_pages_while("peer:1", &grid, limit, &mut may_submit)
            .unwrap();
        assert!(matches!(
            engine.write_pages_while("peer:1", &next_grid, limit, may_submit),
            Err(Error::WriteCancelled)
        ));
        assert_eq!(checks, 2);
        let calls = PAGE_WRITES.take();
        assert_eq!(calls.len(), 1);
        let (target, submitted, native_limit) = &calls[0];
        assert_eq!(target, "peer:1");
        assert_eq!(submitted, &grid);
        assert_eq!(*native_limit, limit);
    }
}

#[test]
fn an_empty_page_write_skips_admission_and_native_submission() {
    let engine = Engine::start(library(), "127.0.0.1", "ascend_direct", "").unwrap();
    for grid in [
        PageGrid {
            fields: vec![[1000, 4, 2000, 8, 3]],
            ..PageGrid::default()
        },
        PageGrid {
            src_pages: vec![0],
            dst_pages: vec![1],
            fields: Vec::new(),
        },
    ] {
        engine
            .write_pages_while("peer:1", &grid, 1, || {
                panic!("empty grid reached admission")
            })
            .unwrap();
    }
    assert!(PAGE_WRITES.take().is_empty());
}

#[test]
fn a_native_page_write_error_preserves_the_target_and_status() {
    unsafe extern "C" fn fail_page_write(
        _: *mut c_void,
        _: *const c_char,
        _: *const i64,
        _: *const i64,
        _: usize,
        _: *const i64,
        _: usize,
        _: usize,
    ) -> c_int {
        -37
    }
    let mut lib = library();
    Arc::get_mut(&mut lib).unwrap().write_pages = fail_page_write;
    let engine = Engine::start(lib, "127.0.0.1", "ascend_direct", "").unwrap();
    let grid = PageGrid {
        src_pages: vec![0, 1],
        dst_pages: vec![1, 0],
        fields: vec![[1000, 4, 2000, 8, 3]],
    };
    let result = engine.write_pages_while("peer:1", &grid, 1, || true);
    assert!(matches!(result, Err(Error::Transfer { target, status: -37 }) if target == "peer:1"));
}

#[test]
fn page_writes_validate_the_entire_grid_before_admission() {
    let mut grid = PageGrid {
        src_pages: vec![0, 1],
        dst_pages: vec![0, 2],
        fields: vec![[10, 1, 20, 1, 1], [30, 1, i64::MAX - 2, 1, 1]],
    };
    let ascend = Engine::start(library(), "127.0.0.1", "ascend_direct", "").unwrap();
    let rdma = Engine::start(library(), "127.0.0.1", "rdma", "").unwrap();
    let no_calls = || panic!("invalid grid reached admission");
    assert!(matches!(
        ascend.write_pages_while("peer:1", &grid, 1, no_calls),
        Err(Error::InvalidWrite(_))
    ));
    assert!(PAGE_WRITES.take().is_empty());
    // The unsigned device address range is valid for RDMA.
    grid.fields[1][0] = i64::MIN + 32;
    rdma.write_pages_while("peer:1", &grid, 1, || true).unwrap();
    assert_eq!(PAGE_WRITES.take(), [("peer:1".to_owned(), grid.clone(), 1)]);
    grid.dst_pages[1] = -1;
    assert!(matches!(
        rdma.write_pages_while("peer:1", &grid, 1, no_calls),
        Err(Error::InvalidWrite(_))
    ));
    grid.dst_pages.pop();
    assert!(matches!(
        rdma.write_pages_while("peer:1", &grid, 1, no_calls),
        Err(Error::Shape(_))
    ));
    assert!(PAGE_WRITES.take().is_empty());
}

#[test]
fn protocol_with_a_nul_is_rejected_before_native_initialization() {
    assert!(matches!(
        Engine::start(library(), "127.0.0.1", "rdma\0ascend_direct", ""),
        Err(Error::Nul("protocol"))
    ));
}

#[test]
fn negative_rpc_port_destroys_native_handle_and_returns_create_error() {
    static DESTROYED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    unsafe extern "C" fn bad_port(_: *mut c_void) -> c_int {
        -1
    }
    unsafe extern "C" fn tracked_destroy(raw: *mut c_void) {
        DESTROYED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: forwarded from the caller, which passes a handle it owns.
        unsafe { destroy(raw) };
    }
    DESTROYED.store(0, std::sync::atomic::Ordering::SeqCst);
    let bad_lib = Arc::new(Library {
        path: PathBuf::from("test-process"),
        create,
        destroy: tracked_destroy,
        rpc_port: bad_port,
        register,
        unregister,
        write,
        write_pages,
        read: None,
        read_pages: None,
        _library: std::mem::ManuallyDrop::new(libloading::os::unix::Library::this().into()),
    });
    assert!(matches!(
        Engine::start(bad_lib, "127.0.0.1", "rdma", ""),
        Err(Error::Create(host)) if host == "127.0.0.1"
    ));
    assert_eq!(
        DESTROYED.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "failed rpc_port startup must destroy the native handle once without leaking"
    );
}

#[test]
fn uncertain_engine_retains_its_owner_and_never_calls_native_teardown() {
    let engine = tracked_engine();
    let owner = Arc::new([0u8; 64]);
    let weak = Arc::downgrade(&owner);
    let addr = owner.as_ptr() as usize;
    engine.register_owned(addr, 64, owner).unwrap();
    engine.quarantine();
    assert!(engine.unregister(addr).is_err());
    drop(engine);
    assert!(EVENTS.with_borrow(Vec::is_empty));
    assert!(weak.upgrade().is_some());
}

#[test]
fn failed_unregister_during_drop_retains_the_owner_and_skips_destroy() {
    unsafe extern "C" fn refuse_unregister(_: *mut c_void, addr: *mut c_void) -> c_int {
        EVENTS.with_borrow_mut(|events| events.push(Event::Unregister(addr as usize)));
        -1
    }
    let mut engine = tracked_engine();
    Arc::get_mut(&mut engine.library).unwrap().unregister = refuse_unregister;
    let owner = Arc::new([0u8; 64]);
    let weak = Arc::downgrade(&owner);
    let addr = owner.as_ptr() as usize;
    engine.register_owned(addr, 64, owner).unwrap();
    drop(engine);
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [Event::Unregister(addr)]
    );
    assert!(weak.upgrade().is_some());
    assert!(teardown_failed());
}

#[test]
fn two_engines_retain_an_overlapping_region_until_both_have_destroyed() {
    let first = tracked_engine();
    let second = tracked_engine();
    let owner = Arc::new([0u8; 64]);
    let weak = Arc::downgrade(&owner);
    let addr = owner.as_ptr() as usize;
    first.register_owned(addr, 64, owner.clone()).unwrap();
    second.register_owned(addr, 64, owner).unwrap();
    drop(first);
    assert!(weak.upgrade().is_some());
    drop(second);
    assert!(weak.upgrade().is_none());
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [
            Event::Unregister(addr),
            Event::Destroy,
            Event::Unregister(addr),
            Event::Destroy
        ],
    );
}

#[test]
fn registered_bytes_follow_explicit_release_and_failed_cleanup() {
    let mut engine = tracked_engine();
    engine.register(0x1000, 2048).unwrap();
    engine.register(0x2000, 17).unwrap();
    let bytes = |engine: &Engine| engine.registered.lock().unwrap().bytes;
    assert_eq!(bytes(&engine), 2065);
    engine.unregister(0x1000).unwrap();
    assert_eq!(bytes(&engine), 17);
    unsafe extern "C" fn refuse(_: *mut c_void, _: *mut c_void) -> c_int {
        7
    }
    Arc::get_mut(&mut engine.library).unwrap().unregister = refuse;
    assert!(engine.unregister(0x2000).is_err());
    assert_eq!(bytes(&engine), 17);
    Arc::get_mut(&mut engine.library).unwrap().unregister = unregister;
    engine.unregister(0x2000).unwrap();
    assert_eq!(bytes(&engine), 0);
    drop(engine);
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [Event::Unregister(0x1000), Event::Destroy]
    );
}

#[test]
fn partial_registration_rolls_back_only_live_regions_before_releasing_storage() {
    struct Owner;
    impl Drop for Owner {
        fn drop(&mut self) {
            EVENTS.with_borrow_mut(|events| events.push(Event::ReleaseBuffer));
        }
    }
    unsafe extern "C" fn refuse_tail(_: *mut c_void, _: *mut c_void, length: usize) -> c_int {
        if length == 17 {
            9
        } else {
            0
        }
    }
    let mut engine = tracked_engine();
    Arc::get_mut(&mut engine.library).unwrap().register = refuse_tail;
    let owner = Arc::new(Owner);
    engine.register_owned(0x1000, 4096, owner.clone()).unwrap();
    engine.register_owned(0x2000, 4096, owner.clone()).unwrap();
    assert!(matches!(
        engine.register_owned(0x3000, 17, owner),
        Err(Error::Register {
            addr: 0x3000,
            length: 17,
            status: 9
        })
    ));
    assert_eq!(engine.registered.lock().unwrap().bytes, 8192);
    drop(engine);
    assert_eq!(
        EVENTS.with_borrow_mut(std::mem::take),
        [
            Event::Unregister(0x2000),
            Event::Unregister(0x1000),
            Event::Destroy,
            Event::ReleaseBuffer
        ]
    );
}
