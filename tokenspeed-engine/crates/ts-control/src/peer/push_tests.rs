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

use super::*;
use std::{
    io::{Seek, SeekFrom, Write},
    sync::atomic::AtomicUsize,
};
use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};
use ts_l3::GroupLayout;

const CHUNK: usize = PUSH_SUBCHUNK_BYTES;
const SLOT: usize = 6 * CHUNK + 884_736;
const EPOCH: u64 = 7;
const GEN: u64 = 17;
const TEST_OFFER: (u64, u64, u64) = (1, EPOCH, 31);

fn pattern(mut state: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes()[..chunk.len()]);
    }
    out
}

fn checksum(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in data {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

struct Gate {
    open: Mutex<bool>,
    ready: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            ready: Condvar::new(),
        }
    }

    fn wait(&self) {
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut open = self.open.lock();
        while !*open {
            assert!(
                !self.ready.wait_until(&mut open, deadline).timed_out(),
                "test gate timed out"
            );
        }
    }

    fn release(&self) {
        *self.open.lock() = true;
        self.ready.notify_all();
    }
}

struct Seal {
    digests: Vec<u64>,
    block_late_reads: Option<Arc<Gate>>,
    sequence: Arc<AtomicUsize>,
    last_read: AtomicUsize,
}

impl SubchunkVerifier for Seal {
    fn verify(
        &self,
        shard: u32,
        slot_id: i32,
        slot_gen: u64,
        index: u64,
        offset: u64,
        data: &[u8],
    ) -> Result<(), PushError> {
        assert_eq!(
            (shard, slot_id, slot_gen, offset),
            (0, 1, GEN, index * CHUNK as u64)
        );
        if index == 4 {
            if let Some(gate) = &self.block_late_reads {
                gate.wait();
            }
        }
        if checksum(data) != self.digests[index as usize] {
            return Err(PushError::Seal(format!("sub-chunk {index} differs")));
        }
        let sequence = self.sequence.fetch_add(1, Ordering::SeqCst) + 1;
        if index == 6 {
            self.last_read.store(sequence, Ordering::SeqCst);
        }
        Ok(())
    }
}

struct TraceWriter {
    ring: Arc<Memory>,
    outputs: Vec<Mutex<Vec<u8>>>,
    started: AtomicUsize,
    last_finished: AtomicUsize,
    sequence: Arc<AtomicUsize>,
    tail_gate: Option<Arc<Gate>>,
    tail_started: AtomicBool,
    abort_ranks: usize,
    fanout: Option<(AtomicUsize, Gate)>,
}

impl TraceWriter {
    fn new(ring: Arc<Memory>, outputs: Vec<Mutex<Vec<u8>>>) -> Self {
        Self {
            ring,
            outputs,
            started: 0.into(),
            last_finished: 0.into(),
            sequence: Arc::default(),
            tail_gate: None,
            tail_started: false.into(),
            abort_ranks: 0,
            fanout: None,
        }
    }
}

impl PageWriter for TraceWriter {
    fn write_depth(&self) -> NonZeroUsize {
        if self.fanout.is_some() {
            NonZeroUsize::MIN
        } else {
            NonZeroUsize::MAX
        }
    }

    fn write(&self, session: &str, spans: &Spans) -> Result<(), String> {
        let rank: usize = session.parse().unwrap();
        if let Some((started, gate)) = &self.fanout {
            let bit = 1 << rank;
            if started.fetch_or(bit, Ordering::AcqRel) | bit == 0xff {
                gate.release();
            }
            gate.wait();
        }
        let sequence = self.sequence.fetch_add(1, Ordering::SeqCst) + 1;
        if spans.destinations.contains(&0) {
            let _ = self
                .started
                .compare_exchange(0, sequence, Ordering::SeqCst, Ordering::SeqCst);
        }
        if let Some(gate) = &self.tail_gate {
            if spans
                .destinations
                .iter()
                .any(|&addr| addr >= (6 * CHUNK) as u64)
            {
                self.tail_started.store(true, Ordering::Release);
                gate.wait();
            }
        }
        for ((&source, &destination), &len) in spans
            .sources
            .iter()
            .zip(&spans.destinations)
            .zip(&spans.lengths)
        {
            let offset = source as usize - self.ring.address();
            let mut output = self.outputs[rank].lock();
            self.ring
                .read_at(offset, &mut output[destination as usize..][..len as usize]);
        }
        self.last_finished.fetch_max(
            self.sequence.fetch_add(1, Ordering::SeqCst) + 1,
            Ordering::SeqCst,
        );
        if rank < self.abort_ranks && spans.destinations[0] >= CHUNK as u64 {
            return Err("injected WRITE failure after DMA retirement".into());
        }
        Ok(())
    }

    fn write_with_retirement(&self, session: &str, spans: &Spans) -> Result<(), WriteFailure> {
        self.write(session, spans).map_err(|reason| WriteFailure {
            reason,
            retired: true,
        })
    }
}

fn fixture(
    bytes: &[u8],
    slots: usize,
    blocks: i32,
    queue_depth: usize,
) -> (tempfile::TempDir, PushSource, Arc<Memory>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("disk");
    let block_bytes = bytes.len();
    let disk = DiskFile::create(&path, (block_bytes * (blocks as usize + 1)) as u64).unwrap();
    let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    let layout = HostLayout {
        lcm_block_bytes: block_bytes,
        num_lcm_blocks: blocks as usize,
        owner_rank: 0,
        tp_rank: 0,
        groups: vec![GroupLayout {
            packing: 1,
            block_bytes,
            shard_count: 1,
        }],
    };
    let range = layout.owned_range(0, 1).unwrap().unwrap();
    file.seek(SeekFrom::Start(range.offset as u64)).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_data().unwrap();
    let slot_bytes = block_bytes.min(CHUNK);
    let ring = Arc::new(Memory::map(slots * slot_bytes).unwrap());
    let executor = Arc::new(
        Executor::start(
            disk,
            &[(ring.address(), ring.size())],
            ExecutorConfig {
                backend: Backend::Psync,
                queue_depth,
                write_queue_depth: 1,
                max_io_bytes: CHUNK,
                write_bytes_per_second: u64::MAX / 2,
            },
        )
        .unwrap(),
    );
    let source = PushSource {
        pack_slots: 0,
        executor,
        disk_layout: layout,
        writer: Arc::new(TraceWriter::new(ring.clone(), Vec::new())),
        ring: ring.clone(),
        slot_bytes,
        read_ahead: 24,
        verifier: None,
    };
    (dir, source, ring)
}

fn endpoints(source: PushSource, blocks: i32) -> (PushEndpoint, PushEndpoint) {
    let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", TEST_OFFER.0).unwrap();
    holder.serve(source).unwrap();
    let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 2).unwrap();
    let pages: Vec<_> = (1..=blocks)
        .map(|block_id| PeerPageView {
            group_id: 0,
            tier: PeerTier::Disk,
            block_id,
            slot: block_id,
            slot_gen: GEN,
        })
        .collect();
    holder.activate_offer(TEST_OFFER.0, TEST_OFFER.1, TEST_OFFER.2, &pages);
    (holder, reader)
}

fn item(spans: Vec<PushSpan>) -> PushItem {
    PushItem {
        group: 0,
        block: 1,
        slot_gen: GEN,
        spans,
    }
}

fn span(offset: usize, address: usize, length: usize) -> PushSpan {
    PushSpan {
        offset: offset as u64,
        address: address as u64,
        length: length as u64,
    }
}

fn push_once(
    reader: &PushEndpoint,
    holder: &PushEndpoint,
    session: &str,
    items: Vec<PushItem>,
) -> Result<(), String> {
    reader.push(
        TEST_OFFER,
        holder.name(),
        session,
        Duration::from_secs(10),
        items,
    )
}

fn wait_for(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(6);
    while !condition() {
        assert!(Instant::now() < deadline, "test condition timed out");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn endpoint_releases_the_writer_while_the_ring_is_still_mapped() {
    struct Writer {
        ring: std::sync::Weak<Memory>,
        drops: mpsc::Sender<bool>,
    }
    impl PageWriter for Writer {
        fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
            unreachable!("this endpoint never receives a push")
        }
    }
    impl Drop for Writer {
        fn drop(&mut self) {
            let _ = self.drops.send(self.ring.upgrade().is_some());
        }
    }

    let (_dir, mut source, ring) = fixture(&[0; ALIGNMENT], 1, 1, 1);
    let weak_ring = Arc::downgrade(&ring);
    let (drops, observed) = mpsc::channel();
    source.writer = Arc::new(Writer {
        ring: weak_ring.clone(),
        drops,
    });
    drop(ring);
    let endpoint = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 1).unwrap();
    endpoint.serve(source).unwrap();
    drop(endpoint);
    assert!(observed.recv_timeout(Duration::from_secs(1)).unwrap());
    assert!(weak_ring.upgrade().is_none());
}

#[test]
fn holder_coalesces_only_within_a_reader_registration() {
    let page = 4096;
    let (_dir, source, _) = fixture(&vec![0; 2 * page], 1, 1, 1);
    let (endpoint, _reader) = endpoints(source, 1);
    let holder = endpoint.holder.lock().clone().unwrap();
    let (left, right) = (span(0, page, page), span(page, 2 * page, page));
    let (incarnation, epoch, offer_id) = TEST_OFFER;
    let plan = |items: &[PushItem]| {
        let mut plans = holder
            .state
            .plan(incarnation, epoch, offer_id, items)
            .unwrap();
        assert_eq!(plans.len(), 1);
        plans.pop().unwrap().batches
    };
    assert_eq!(
        plan(&[item(vec![left]), item(vec![right])]),
        vec![(0, vec![left]), (1, vec![right])]
    );
    assert_eq!(
        plan(&[item(vec![left, right])]),
        vec![(0, vec![span(0, page, 2 * page)])]
    );
}

#[test]
fn cancelled_chunk_leases_notify_slot_waiters() {
    let (_dir, source, _) = fixture(&[0; ALIGNMENT], 1, 1, 1);
    let slots = Slots::new(1, 1, vec![0], Duration::from_secs(1));
    let chunks = ChunkCache::default();
    let key = ChunkKey {
        incarnation: 1,
        epoch: EPOCH,
        shard: 0,
        slot_id: 1,
        slot_gen: GEN,
        index: 0,
    };
    let offset = source
        .disk_layout
        .owned_range(0, 1)
        .unwrap()
        .unwrap()
        .offset as u64;
    let (send, _events) = mpsc::channel();
    let done = EventSender::new(send, slots.clone());
    let acquire = |key| chunks.acquire(&slots, &source, key, offset, ALIGNMENT, (0, done.clone()));
    let first = acquire(key).unwrap();
    wait_for(|| slots.progress() == 2); // Read event and disk reference retirement.
    let last = acquire(key).unwrap();
    let other = ChunkKey { index: 1, ..key };
    assert!(acquire(other).is_none());
    let before = slots.progress();
    drop(first);
    assert_ne!(slots.progress(), before);
    let before = slots.progress();
    drop(last);
    assert_ne!(slots.progress(), before);
    assert!(acquire(other).is_some());
}

#[test]
fn streaming_tail_seals_and_done_waits_for_the_last_write() {
    let bytes = pattern(1, SLOT);
    let (_dir, mut source, ring) = fixture(&bytes, 8, 1, 1);
    let block_late_reads = Arc::new(Gate::new());
    let tail_gate = Arc::new(Gate::new());
    let sequence = Arc::new(AtomicUsize::new(0));
    let seal = Arc::new(Seal {
        digests: bytes.chunks(CHUNK).map(checksum).collect(),
        block_late_reads: Some(block_late_reads.clone()),
        sequence: sequence.clone(),
        last_read: 0.into(),
    });
    let mut writer = TraceWriter::new(ring, vec![Mutex::new(vec![0; SLOT])]);
    writer.sequence = sequence.clone();
    writer.tail_gate = Some(tail_gate.clone());
    let writer = Arc::new(writer);
    source.verifier = Some(seal.clone());
    source.writer = writer.clone();
    let (holder, reader) = endpoints(source, 1);
    let items = vec![item(vec![
        span(0, 0, CHUNK),
        span(CHUNK, CHUNK, CHUNK - 13),
        span(2 * CHUNK - 13, 2 * CHUNK - 13, SLOT - 2 * CHUNK + 13),
    ])];
    thread::scope(|scope| {
        let (done, completed) = mpsc::channel();
        let (holder, reader) = (&holder, &reader);
        scope.spawn(move || {
            let result = push_once(reader, holder, "0", items);
            let _ = done.send((result, sequence.fetch_add(1, Ordering::SeqCst) + 1));
        });
        wait_for(|| writer.started.load(Ordering::SeqCst) != 0);
        assert_eq!(seal.last_read.load(Ordering::SeqCst), 0);
        block_late_reads.release();
        wait_for(|| writer.tail_started.load(Ordering::Acquire));
        assert!(matches!(
            completed.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        tail_gate.release();
        let (result, done) = completed.recv_timeout(Duration::from_secs(5)).unwrap();
        result.unwrap();
        let started = writer.started.load(Ordering::SeqCst);
        let last_read = seal.last_read.load(Ordering::SeqCst);
        let last_write = writer.last_finished.load(Ordering::SeqCst);
        assert!(started < last_read);
        assert!(last_write < done);
    });
    assert_eq!(*writer.outputs[0].lock(), bytes);
    assert_eq!(holder.stats().physical_disk_read_bytes, SLOT as u64);
    assert_eq!(holder.stats().active_pinned_subchunks, 0);
}

#[test]
fn contiguous_peer_extents_merge_only_when_both_addresses_continue() {
    let spans = write_spans(
        4096,
        &[
            span(0, 512, 64),
            span(64, 576, 32),
            span(96, 768, 32),
            span(160, 800, 64),
        ],
    )
    .unwrap();
    assert_eq!(spans.sources, [4096, 4192, 4256]);
    assert_eq!(spans.destinations, [512, 768, 800]);
    assert_eq!(spans.lengths, [96, 32, 64]);
}

#[test]
fn eight_way_disk_reads_share_subchunks_with_and_without_aborts() {
    let bytes = pattern(2, SLOT);
    for abort_ranks in [0, 3] {
        let (_dir, mut source, ring) = fixture(&bytes, 8, 1, 2);
        let executor = source.executor.clone();
        let mut writer =
            TraceWriter::new(ring, (0..8).map(|_| Mutex::new(vec![0; SLOT])).collect());
        writer.abort_ranks = abort_ranks;
        writer.fanout = Some((AtomicUsize::new(0), Gate::new()));
        let writer = Arc::new(writer);
        source.writer = writer.clone();
        let (holder, reader) = endpoints(source, 1);
        thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|rank| {
                    let (holder, reader) = (&holder, &reader);
                    scope.spawn(move || {
                        thread::sleep(Duration::from_micros(rank as u64 * 400));
                        let spans = if rank == 7 {
                            vec![span(0, 0, SLOT)]
                        } else {
                            (0..SLOT)
                                .step_by(256 * 1024)
                                .filter(|&offset| offset / (32 * 1024) % 8 == 0)
                                .map(|offset| offset + rank * 32 * 1024)
                                .filter(|&offset| offset < SLOT)
                                .map(|offset| span(offset, offset, (SLOT - offset).min(32 * 1024)))
                                .collect()
                        };
                        let result =
                            push_once(reader, holder, &rank.to_string(), vec![item(spans.clone())]);
                        (result, spans)
                    })
                })
                .collect();
            for (rank, job) in jobs.into_iter().enumerate() {
                let (result, spans) = job.join().unwrap();
                assert_eq!(
                    result.is_err(),
                    rank < abort_ranks,
                    "rank {rank}: {result:?}"
                );
                if result.is_ok() {
                    let mut expected = vec![0; SLOT];
                    for span in spans {
                        let start = span.offset as usize;
                        expected[start..start + span.length as usize]
                            .copy_from_slice(&bytes[start..start + span.length as usize]);
                    }
                    assert_eq!(*writer.outputs[rank].lock(), expected);
                }
            }
        });
        let stats = holder.stats();
        let physical = executor.stats().read_bytes;
        assert_eq!(stats.physical_disk_read_bytes, physical);
        assert_eq!(physical, SLOT as u64);
        assert!(stats.shared_subchunk_hits >= 7);
        assert_eq!(stats.active_pinned_subchunks, 0);
        assert_eq!(holder.push_ring_slot_counts(), Some((8, 8)));
        // Force all slots to be reused, with the same holder worker pool.
        for _ in 0..2 {
            push_once(&reader, &holder, "7", vec![item(vec![span(0, 0, SLOT)])]).unwrap();
        }
        assert_eq!(holder.stats().active_pinned_subchunks, 0);
    }
}

#[test]
fn windowed_push_moves_8192_rows_over_loopback_and_checks_byte_overflow() {
    let bytes = pattern(3, ALIGNMENT);
    let (_dir, mut source, ring) = fixture(&bytes, 2, 1, 1);
    let writer = Arc::new(TraceWriter::new(
        ring,
        vec![Mutex::new(vec![0; 8192 * 512])],
    ));
    source.writer = writer.clone();
    let (holder, reader) = endpoints(source, 1);
    let spans: Vec<_> = (0..8192)
        .map(|row| span(row % 8 * 512, row * 512, 512))
        .collect();
    push_once(&reader, &holder, "0", vec![item(spans)]).unwrap();
    assert_eq!(*writer.outputs[0].lock(), bytes.repeat(1024));
    assert_eq!(holder.stats().rdma_written_bytes, 8192 * 512);
    let logical: Vec<_> = (0..8192).map(|_| span(0, 0, 768 * 1024)).collect();
    assert_eq!(requested_bytes(&[item(logical)]).unwrap(), 6_442_450_944);
    for overflow in [
        vec![PushSpan {
            offset: u64::MAX,
            address: 0,
            length: 2,
        }],
        vec![
            PushSpan {
                offset: 0,
                address: 0,
                length: u64::MAX,
            };
            2
        ],
    ] {
        assert!(matches!(
            requested_bytes(&[item(overflow)]),
            Err(PushError::Overflow)
        ));
    }
}

#[test]
fn legacy_frame_epoch_and_generation_rejections_precede_disk_io() {
    let bytes = pattern(4, ALIGNMENT);
    let (_dir, mut source, ring) = fixture(&bytes, 2, 1, 1);
    source.writer = Arc::new(TraceWriter::new(ring, vec![Mutex::new(vec![0; ALIGNMENT])]));
    let (holder, reader) = endpoints(source, 1);
    let legacy = vec![Bytes::from_static(b"p")];
    assert!(matches!(
        Message::parse(&legacy),
        Err(PushError::LegacyUnauthenticatedPushRejected)
    ));
    let (host, port) = split_endpoint(holder.name()).unwrap();
    reader
        .sockets
        .as_ref()
        .unwrap()
        .send(host, port, legacy)
        .unwrap();
    wait_for(|| holder.stats().legacy_rejections == 1);
    let valid = item(vec![span(0, 0, ALIGNMENT)]);
    let mut stale = valid.clone();
    stale.slot_gen -= 1;
    let old_epoch = (TEST_OFFER.0, TEST_OFFER.1 - 1, TEST_OFFER.2);
    assert!(push_once(&reader, &holder, "0", vec![stale]).is_err());
    assert!(reader
        .push(
            old_epoch,
            holder.name(),
            "0",
            Duration::from_secs(5),
            vec![valid.clone()]
        )
        .is_err());
    assert_eq!(holder.stats().physical_disk_read_bytes, 0);
    assert_eq!(holder.stats().rdma_written_bytes, 0);
    push_once(&reader, &holder, "0", vec![valid]).unwrap();
    assert_eq!(holder.stats().rdma_written_bytes, ALIGNMENT as u64);
}

#[test]
fn fenced_shared_lease_waits_for_all_leases_and_extends_bound() {
    let (_dir, source, _) = fixture(&[0; ALIGNMENT], 1, 1, 1);
    let bound = Duration::from_secs(10);
    let now = Instant::now();
    let clock = Arc::new(Mutex::new(now));
    let mut slots = Slots::new(1, 1, vec![0], bound);
    Arc::get_mut(&mut slots).unwrap().clock = Some(clock.clone());
    let chunks = ChunkCache::default();
    let offset = source
        .disk_layout
        .owned_range(0, 1)
        .unwrap()
        .unwrap()
        .offset as u64;
    let (send, _events) = mpsc::channel();
    let done = EventSender::new(send, slots.clone());
    let key = |index| ChunkKey {
        incarnation: 1,
        epoch: EPOCH,
        shard: 0,
        slot_id: 1,
        slot_gen: GEN,
        index,
    };

    // Case 1: healthy sibling outlives the initial fence bound; slot stays held
    // until sibling drops, then reclaims immediately without extending bound.
    let lease_a = chunks
        .acquire(
            &slots,
            &source,
            key(0),
            offset,
            ALIGNMENT,
            (0, done.clone()),
        )
        .unwrap();
    wait_for(|| slots.progress() == 2);
    let lease_b = chunks
        .acquire(
            &slots,
            &source,
            key(0),
            offset,
            ALIGNMENT,
            (1, done.clone()),
        )
        .unwrap();
    lease_a.fence();
    drop(lease_a);
    *clock.lock() = now + bound + Duration::from_secs(1);
    assert_eq!(slots.free_count(), 0);
    assert!(slots.try_take().is_none());
    drop(lease_b);
    assert_eq!(slots.free_count(), 1);

    // Case 2: a second sibling fences later; reusable_at extends via max().
    let t1 = *clock.lock();
    let before = slots.progress();
    let lease_a = chunks
        .acquire(
            &slots,
            &source,
            key(1),
            offset,
            ALIGNMENT,
            (0, done.clone()),
        )
        .unwrap();
    wait_for(|| slots.progress() >= before + 2);
    let lease_b = chunks
        .acquire(
            &slots,
            &source,
            key(1),
            offset,
            ALIGNMENT,
            (1, done.clone()),
        )
        .unwrap();
    lease_a.fence();
    drop(lease_a);
    let t2 = t1 + Duration::from_secs(5);
    *clock.lock() = t2;
    lease_b.fence();
    drop(lease_b);
    *clock.lock() = t1 + bound + Duration::from_secs(1);
    assert_eq!(slots.free_count(), 0);
    *clock.lock() = t2 + bound;
    assert_eq!(slots.free_count(), 1);
}

#[test]
fn sync_submit_error_returns_slot_without_quarantine_or_ring_leak() {
    let (_dir, source, ring) = fixture(&[0; ALIGNMENT], 1, 1, 1);
    let weak_ring = Arc::downgrade(&ring);
    let slots = Slots::new(1, 1, vec![0], Duration::from_secs(10));
    let chunks = ChunkCache::default();
    let offset = source
        .disk_layout
        .owned_range(0, 1)
        .unwrap()
        .unwrap()
        .offset as u64;
    source.executor.close(Duration::from_secs(5)).unwrap();
    let (send, events) = mpsc::channel();
    let done = EventSender::new(send, slots.clone());
    let key = ChunkKey {
        incarnation: 1,
        epoch: EPOCH,
        shard: 0,
        slot_id: 1,
        slot_gen: GEN,
        index: 0,
    };
    let lease = chunks
        .acquire(&slots, &source, key, offset, ALIGNMENT, (0, done))
        .unwrap();
    assert!(matches!(
        events.recv_timeout(Duration::from_secs(1)),
        Ok(Event::Read(0, false))
    ));
    drop(lease);
    assert_eq!(slots.free_count(), 1);
    assert!(slots.has_available_slots());
    assert_eq!(slots.pending_retirement(Instant::now()), (None, false));
    drop(chunks);
    drop(source);
    drop(ring);
    assert!(weak_ring.upgrade().is_none());
}

#[test]
fn mid_job_degraded_disk_executor_terminates_immediately() {
    use std::sync::atomic::AtomicUsize;

    struct DegradeAfterFirstWrite {
        executor: Arc<ts_disk::Executor>,
        writes: AtomicUsize,
    }
    impl PageWriter for DegradeAfterFirstWrite {
        fn write(&self, _session: &str, _spans: &Spans) -> Result<(), String> {
            if self.writes.fetch_add(1, Ordering::SeqCst) == 0 {
                self.executor.degrade();
            }
            Ok(())
        }
    }

    // Two blocks with 1 ring slot (`max_per_job = 1`) so the second sub-chunk
    // is not acquired until the first sub-chunk finishes writing and degrades Disk.
    let (_dir, mut source, _ring) = fixture(&[0x31u8; ALIGNMENT], 1, 2, 1);
    let writer = Arc::new(DegradeAfterFirstWrite {
        executor: source.executor.clone(),
        writes: AtomicUsize::new(0),
    });
    source.writer = writer.clone();
    let (holder, reader) = endpoints(source, 2);

    let items = vec![
        PushItem {
            slot_gen: GEN,
            group: 0,
            block: 1,
            spans: vec![PushSpan {
                offset: 0,
                address: 0,
                length: ALIGNMENT as u64,
            }],
        },
        PushItem {
            slot_gen: GEN,
            group: 0,
            block: 2,
            spans: vec![PushSpan {
                offset: 0,
                address: ALIGNMENT as u64,
                length: ALIGNMENT as u64,
            }],
        },
    ];
    let started = Instant::now();
    let result = reader.push(
        TEST_OFFER,
        holder.name(),
        "reader",
        Duration::from_secs(30),
        items,
    );
    assert!(result.is_err());
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "degraded executor must not strand push worker until deadline: elapsed={:?}",
        started.elapsed()
    );
    assert_eq!(writer.writes.load(Ordering::SeqCst), 1);
}

#[test]
fn cancel_offer_batch_invalidates_only_unshared_disk_slots() {
    use ts_scheduler::{PeerPageView, PeerTier};

    struct NoopWriter;
    impl PageWriter for NoopWriter {
        fn write(&self, _session: &str, _spans: &Spans) -> Result<(), String> {
            Ok(())
        }
    }

    let (_dir, mut source, _ring) = fixture(&[0x51u8; ALIGNMENT], 4, 2, 2);
    source.writer = Arc::new(NoopWriter);
    let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", TEST_OFFER.0).unwrap();
    holder.serve(source).unwrap();
    let page = |block| PeerPageView {
        group_id: 0,
        block_id: block,
        slot: 0,
        tier: PeerTier::Disk,
        slot_gen: GEN,
    };
    let offer_a = (TEST_OFFER.0, EPOCH, 10);
    let offer_b = (TEST_OFFER.0, EPOCH, 11);
    holder.activate_offer(offer_a.0, offer_a.1, offer_a.2, &[page(1), page(2)]);
    holder.activate_offer(offer_b.0, offer_b.1, offer_b.2, &[page(2)]);
    let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 2).unwrap();

    let item = |block| {
        vec![PushItem {
            slot_gen: GEN,
            group: 0,
            block,
            spans: vec![PushSpan {
                offset: 0,
                address: 0,
                length: ALIGNMENT as u64,
            }],
        }]
    };
    holder.set_chunk_cache_retention_for_test(Duration::from_secs(10));
    reader
        .push(
            offer_a,
            holder.name(),
            "reader",
            Duration::from_secs(5),
            item(1),
        )
        .unwrap();
    reader
        .push(
            offer_a,
            holder.name(),
            "reader",
            Duration::from_secs(5),
            item(2),
        )
        .unwrap();
    let stats_before = holder.stats();
    assert_eq!(
        stats_before.physical_disk_read_bytes,
        (ALIGNMENT * 2) as u64
    );

    // Revoking offer_a invalidates block 1 (unshared) while keeping block 2
    // cached because offer_b still references (0, 2) at the same generation.
    assert!(holder.cancel_offer(offer_a.0, offer_a.1, offer_a.2));
    // Re-activate block 1 under offer_c to observe whether block 1 was evicted.
    let offer_c = (TEST_OFFER.0, EPOCH, 12);
    holder.activate_offer(offer_c.0, offer_c.1, offer_c.2, &[page(1)]);

    reader
        .push(
            offer_b,
            holder.name(),
            "reader",
            Duration::from_secs(5),
            item(2),
        )
        .unwrap();
    let stats_after_shared = holder.stats();
    assert_eq!(
        stats_after_shared.shared_subchunk_hits,
        stats_before.shared_subchunk_hits + 1
    );
    assert_eq!(
        stats_after_shared.physical_disk_read_bytes,
        stats_before.physical_disk_read_bytes
    );

    reader
        .push(
            offer_c,
            holder.name(),
            "reader",
            Duration::from_secs(5),
            item(1),
        )
        .unwrap();
    let stats_after_evicted = holder.stats();
    assert_eq!(
        stats_after_evicted.physical_disk_read_bytes,
        stats_after_shared.physical_disk_read_bytes + ALIGNMENT as u64
    );
}

#[test]
fn async_disk_read_failure_evicts_poisoned_entry_from_chunk_cache() {
    use std::sync::atomic::AtomicUsize;

    struct FailFirstVerifier(AtomicUsize);
    impl SubchunkVerifier for FailFirstVerifier {
        fn verify(
            &self,
            _shard: u32,
            _slot_id: i32,
            _slot_gen: u64,
            _subchunk_idx: u64,
            _subchunk_offset: u64,
            _data: &[u8],
        ) -> Result<(), PushError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(PushError::Seal("transient bad read".into()))
            } else {
                Ok(())
            }
        }
    }

    let (_dir, mut source, _ring) = fixture(&[0x7Au8; ALIGNMENT], 2, 1, 2);
    source.verifier = Some(Arc::new(FailFirstVerifier(AtomicUsize::new(0))));
    let slots = Slots::new(2, 2, vec![0, 1], Duration::from_secs(10));
    let chunks = ChunkCache::default();
    let offset = source
        .disk_layout
        .owned_range(0, 1)
        .unwrap()
        .unwrap()
        .offset as u64;
    let (send, events) = mpsc::channel();
    let done = EventSender::new(send, slots.clone());
    let key = ChunkKey {
        incarnation: 1,
        epoch: EPOCH,
        shard: 0,
        slot_id: 1,
        slot_gen: GEN,
        index: 0,
    };

    let lease_a = chunks
        .acquire(&slots, &source, key, offset, ALIGNMENT, (0, done.clone()))
        .unwrap();
    assert!(matches!(
        events.recv_timeout(Duration::from_secs(5)),
        Ok(Event::Read(0, false))
    ));

    // Even while `lease_a` is still held, the failed entry must already have
    // been evicted so a concurrent acquire starts a fresh read instead of
    // hitting the poisoned cache entry or inflating `shared_subchunk_hits`.
    let lease_b = chunks
        .acquire(&slots, &source, key, offset, ALIGNMENT, (1, done))
        .unwrap();
    assert!(matches!(
        events.recv_timeout(Duration::from_secs(5)),
        Ok(Event::Read(1, true))
    ));
    assert_eq!(chunks.counters.hits.load(Ordering::Relaxed), 0);
    drop(lease_a);
    drop(lease_b);
}

#[test]
fn push_endpoint_drop_drains_active_outgoing_cancel_before_closing_sockets() {
    use std::sync::Barrier;

    struct BlockingWriter {
        started: Arc<Barrier>,
        release: Arc<Barrier>,
    }
    impl PageWriter for BlockingWriter {
        fn write(&self, _session: &str, _spans: &Spans) -> Result<(), String> {
            self.started.wait();
            self.release.wait();
            Ok(())
        }
    }

    let (_dir, mut source, _ring) = fixture(&[0x44u8; ALIGNMENT], 1, 1, 1);
    let started = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    source.writer = Arc::new(BlockingWriter {
        started: started.clone(),
        release: release.clone(),
    });
    let (holder, reader) = endpoints(source, 1);
    reader.set_cancel_timing_for_test(
        Duration::from_millis(5),
        Duration::from_millis(10),
        Duration::from_millis(20),
        Duration::from_secs(2),
    );
    let (done_tx, done_rx) = mpsc::channel();
    let sealed = Arc::new(AtomicBool::new(false));
    let cancelling = Arc::new(AtomicBool::new(false));
    reader.start_push_many(
        vec![PushTarget {
            endpoint: holder.name().to_owned(),
            session: "reader".into(),
            holder_incarnation: TEST_OFFER.0,
            holder_epoch: TEST_OFFER.1,
            offer_id: TEST_OFFER.2,
            items: vec![PushItem {
                slot_gen: GEN,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0,
                    length: ALIGNMENT as u64,
                }],
            }],
        }],
        Duration::from_secs(10),
        Instant::now() + Duration::from_secs(10),
        sealed,
        cancelling,
        Box::new(move |outcome| {
            let _ = done_tx.send(outcome);
        }),
    );
    // Wait until the remote holder has entered WRITE.
    started.wait();
    // Drop the reader endpoint on a background thread while WRITE is active,
    // then release the holder's WRITE so cancellation completes cleanly.
    let drop_thread = thread::spawn(move || drop(reader));
    thread::sleep(Duration::from_millis(30));
    // Reader drop must wait for the in-flight remote push rather than exiting immediately.
    assert!(!drop_thread.is_finished());
    release.wait();
    drop_thread.join().unwrap();
    let outcome = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(!matches!(outcome, PushOutcome::Unknown(_)));
}

#[test]
fn pack_slots_gather_mixed_runs_fence_unknown_and_fall_back_when_exhausted() {
    let block = pattern(0x55aa_1122, ALIGNMENT);
    let slot_bytes = ALIGNMENT;
    let mut ring = Memory::map(3 * slot_bytes).unwrap();
    // Populate slot 0 with the block pattern so gather_write_spans can copy from it.
    ring.write_at(0, &block);
    // 2 read slots (0, 1) + 1 pack slot (index 2) inside the 3-slot ring.
    let pack_slots = Slots::new(1, 1, vec![2], Duration::from_secs(1));
    let src_base = ring.address() as u64;

    // (a) Mixed contiguous run + fragmented destination-contiguous run + singleton:
    //   - dest 0..512   from src 0..512   (singleton, stays zero-copy)
    //   - dest 1024..1280 from src 2048..2304 } destination-contiguous fragmented run
    //   - dest 1280..1536 from src 512..768   } -> packed into pack_slot as 1024..1536
    //   - dest 2048..2560 from src 1024..1536 (singleton, stays zero-copy)
    let mut spans = Spans {
        sources: vec![src_base, src_base + 2048, src_base + 512, src_base + 1024],
        destinations: vec![0, 1024, 1280, 2048],
        lengths: vec![512, 256, 256, 512],
        host_bytes: 0,
    };
    let guard = gather_write_spans(&ring, &pack_slots, slot_bytes, &mut spans)
        .expect("pack slot should be acquired for fragmented run");
    assert_eq!(spans.lengths, vec![512, 512, 512]);
    assert_eq!(spans.destinations, vec![0, 1024, 2048]);
    assert_eq!(spans.sources[0], src_base);
    assert_eq!(spans.sources[1], (ring.address() + 2 * slot_bytes) as u64);
    assert_eq!(spans.sources[2], src_base + 1024);

    // Verify exact packed bytes from the pack slot match source order.
    let mut packed = vec![0u8; 512];
    ring.read_at(spans.sources[1] as usize - ring.address(), &mut packed);
    assert_eq!(&packed[..256], &block[2048..2304]);
    assert_eq!(&packed[256..512], &block[512..768]);

    // (c) Exhausted pack slots: while `guard` holds the only pack slot, a second
    // gather call must cleanly fall back to unpacked spans without modifying them.
    let mut fallback_spans = Spans {
        sources: vec![src_base + 2048, src_base + 512],
        destinations: vec![1024, 1280],
        lengths: vec![256, 256],
        host_bytes: 0,
    };
    assert!(
        gather_write_spans(&ring, &pack_slots, slot_bytes, &mut fallback_spans).is_none(),
        "exhausted pack_slots must fall back to unpacked spans"
    );
    assert_eq!(fallback_spans.lengths, vec![256, 256]);
    assert_eq!(
        fallback_spans.sources,
        vec![src_base + 2048, src_base + 512]
    );

    // Exceeding slot_bytes must also fall back to unpacked spans even when a slot is free.
    drop(guard);
    let mut oversized_spans = Spans {
        sources: vec![src_base + 2048, src_base],
        destinations: vec![0, (slot_bytes as u64) - 256],
        lengths: vec![(slot_bytes as u64) - 256, 512],
        host_bytes: 0,
    };
    assert!(
        gather_write_spans(&ring, &pack_slots, slot_bytes, &mut oversized_spans).is_none(),
        "packed run exceeding slot_bytes must fall back to unpacked spans"
    );
    assert_eq!(oversized_spans.lengths.len(), 2);

    // (b) End-to-end PushSource with pack_slots = 1: on WriteResult::Unknown, the pack
    // slot must stay fenced until the retirement bound before returning to the pool.
    struct UnknownCapturingWriter {
        observed_spans: Mutex<Vec<Vec<u64>>>,
    }
    impl PageWriter for UnknownCapturingWriter {
        fn write(&self, _session: &str, spans: &Spans) -> Result<(), String> {
            self.observed_spans.lock().push(spans.lengths.clone());
            Err("unretired write failure".into())
        }
        fn write_with_retirement(&self, session: &str, spans: &Spans) -> Result<(), WriteFailure> {
            self.write(session, spans).map_err(|reason| WriteFailure {
                reason,
                retired: false,
            })
        }
    }

    let (_dir2, mut source2, _ring2) = fixture(&block, 3, 1, 2);
    source2.pack_slots = 1;
    let writer = Arc::new(UnknownCapturingWriter {
        observed_spans: Mutex::new(Vec::new()),
    });
    source2.writer = writer.clone();
    let retirement_bound = Duration::from_millis(80);
    let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", TEST_OFFER.0).unwrap();
    holder.serve_bounded(source2, retirement_bound).unwrap();
    holder.activate_offer(
        TEST_OFFER.0,
        TEST_OFFER.1,
        TEST_OFFER.2,
        &[PeerPageView {
            group_id: 0,
            tier: PeerTier::Disk,
            block_id: 1,
            slot: 1,
            slot_gen: GEN,
        }],
    );
    let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 2).unwrap();
    let sealed = AtomicBool::new(false);
    let outcome = reader.push_many(
        vec![PushTarget {
            endpoint: holder.name().to_owned(),
            session: "reader".into(),
            holder_incarnation: TEST_OFFER.0,
            holder_epoch: TEST_OFFER.1,
            offer_id: TEST_OFFER.2,
            items: vec![PushItem {
                slot_gen: GEN,
                group: 0,
                block: 1,
                spans: vec![
                    PushSpan {
                        offset: 2048,
                        address: 1024,
                        length: 256,
                    },
                    PushSpan {
                        offset: 512,
                        address: 1280,
                        length: 256,
                    },
                ],
            }],
        }],
        Duration::from_secs(5),
        Instant::now() + Duration::from_secs(5),
        &sealed,
    );
    assert!(matches!(outcome, PushOutcome::Unknown(_)));
    // The two destination-contiguous fragmented spans must have been packed into one 512B span.
    assert_eq!(writer.observed_spans.lock().as_slice(), &[vec![512]]);
    // Immediately after Unknown write, the pack slot itself must be fenced (0 of 1 free).
    assert_eq!(
        holder.push_pack_slot_counts(),
        Some((0, 1)),
        "pack slot should remain fenced immediately after Unknown write"
    );
    thread::sleep(retirement_bound + Duration::from_millis(40));
    assert_eq!(
        holder.push_pack_slot_counts(),
        Some((1, 1)),
        "fenced pack slot should return once retirement_bound elapses"
    );
}

#[test]
fn cancel_epoch_before_first_offer_returns_unknown_instead_of_cancelled() {
    let block = pattern(0x1357_2468, ALIGNMENT);
    let (_dir, source, _ring) = fixture(&block, 2, 1, 2);
    // Restarted holder has bound and started serving, but has NOT activated any offer yet
    // (`HolderState::incarnation == 0`). A stale CancelEpoch from a prior incarnation must
    // fail closed with Message::Unknown rather than certifying retirement.
    let restarted = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 2).unwrap();
    restarted
        .serve_bounded(source, Duration::from_secs(1))
        .unwrap();
    let (reply_tx, reply_rx) = mpsc::channel();
    let mock = Sockets::start_at("127.0.0.1", 0, reply_tx).unwrap();
    let reply_addr = format!("127.0.0.1:{}", mock.port());
    send(
        &mock,
        restarted.name(),
        &Message::CancelEpoch {
            job: 42,
            reply_to: reply_addr,
            incarnation: 1,
        },
    );
    let reply = Message::decode(&reply_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    assert_eq!(
        reply,
        Some(Message::Unknown { job: 42 }),
        "unactivated restarted holder must fail closed on CancelEpoch"
    );
}
