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

//! Real demux, eight native schedulers and a separate eight-member TCP mesh.
//! The holder controls when the valid manifest goes on the wire. Device work
//! is a sleep so the test runs on a CPU-only builder.
use super::super::push::PushItem;
use super::super::{
    geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
    offers::{manifest, prefix},
    progress::Progress,
    registered::Member,
    start_endpoint,
    v1::Offer,
    PeerListener,
};
use super::*;
use parking_lot::Mutex;
use pyo3::{prelude::*, types::PyDict};
use std::{ffi::CString, thread, time::Duration};
use ts_collective::{Group, Listener, Mesh};
use ts_scheduler::{PeerPageView, PeerTier, RequestSpec};

struct NoPush;
impl PagePusher for NoPush {
    fn push(
        &self,
        _: (u64, u64, u64),
        _: &str,
        _: &str,
        _: Duration,
        _: Vec<PushItem>,
    ) -> Result<(), String> {
        panic!("device read issued a push")
    }
}

fn scheduler(name: &str, budget: Duration) -> Arc<Mutex<Scheduler>> {
    crate::init_test_scheduler();
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals
            .set_item("ts", ts_scheduler::python_module(py).unwrap())
            .unwrap();
        globals.set_item("name", name).unwrap();
        globals
            .set_item("timeout_us", budget.as_micros() as u64)
            .unwrap();
        let code = r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.P
cfg.prefix_granularity = 4
cfg.max_scheduled_tokens = 256
cfg.max_batch_size = 8
cfg.max_resident_requests = 8
cfg.num_device_pages = 64
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = False
cfg.num_host_pages = 64
cfg.host_group_packing = [8]
cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
cfg.cache_groups = [ts.CacheGroupConfig(group_id="full", block_granularity=4, total_pages=64, cache_blocks_per_lcm_block=8,
    attn_kind=ts.AttnKind.Full, transfer_policy=ts.CacheTransferPolicy.FullSuffix, shard_count=8)]
cfg.peer_config = ts.PeerConfig(name=name, incarnation=1, max_leases=8, soft_pin_us=1000000,
    hard_pin_us=1000000, lookup_timeout_us=timeout_us, min_fetch_tokens=4,
    landing_tier=ts.PeerLandingTier.Host, max_host_landing_bytes=128, host_block_bytes=[1], host_rank_count=8, host_ready_timeout_us=1000000,
    versioned_shards=True)
result = ts.Scheduler(cfg)
"#;
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Arc::new(Mutex::new(
            Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap(),
        ))
    })
}

fn layout() -> Arc<Replica> {
    layout_at(4096, false)
}

fn layout_at(base: u64, disk: bool) -> Arc<Replica> {
    let wire = serde_json::json!({
        "plan":{"prefix_granularity":4,"lcm_block_bytes":64,"num_lcm_blocks":63,
          "groups":[{"group_id":"full","cache_blocks_per_lcm_block":1,"page_count":64}],
          "planes":[{"plane_id":"kv","bytes_per_lcm_block":64,"arena_offset_bytes":0}],
          "fields":[{"group_id":"full","field_id":"kv","plane_id":"kv","shape":[4,16],"dtype":"uint8","field_offset_bytes":0,"page_stride_bytes":64}],
          "resident_block_bytes":null},
        "group_specs":[{"group_id":"full","attn_kind":"full_history","rows_per_page":4,"entry_stride_tokens":1,
            "sliding_window_tokens":null,"replayable":false,"transfer_policy":"full_suffix","shard_count":8}],
        "transfer_schema":{"fields":[]},"field_addresses":null});
    let members = (0..8)
        .map(|rank| {
            let address = base + rank as u64 * 4096;
            let geometry = RankGeometry {
                session: format!("rank-{rank}"),
                device: vec![DeviceField {
                    group_id: 0,
                    field_id: "kv".into(),
                    address,
                    page_stride: 64,
                    bytes: 64,
                }],
                host: Some(HostPool {
                    address: address + 0x100000,
                    groups: vec![HostGroup {
                        parent_bytes: 64,
                        packing: 1,
                        block_bytes: 64,
                        field_offsets: vec![("kv".into(), 0)],
                    }],
                }),
                push: disk.then(|| format!("holder:{rank}")),
            };
            Member {
                geometry,
                bounds: vec![64],
                disk_bounds: if disk { vec![64] } else { vec![] },
                regions: vec![(address, 4096), (address + 0x100000, 4096)],
            }
            .encode(rank)
        })
        .collect::<Vec<_>>();
    Arc::new(Replica::register([7; 32], wire.to_string().as_bytes(), &members, true).unwrap())
}

#[derive(Debug, Clone, Copy)]
enum Delivery {
    DuringForward,
    DelayedAgreement,
    Late,
}

fn replica_meshes() -> Vec<Mesh> {
    let sockets = (0..8)
        .map(|_| Listener::bind("127.0.0.1").unwrap())
        .collect::<Vec<_>>();
    let addresses = sockets
        .iter()
        .map(|s| format!("127.0.0.1:{}", s.port().unwrap()))
        .collect::<Vec<_>>();
    thread::scope(|scope| {
        sockets
            .into_iter()
            .enumerate()
            .map(|(rank, s)| {
                let addresses = &addresses;
                scope.spawn(move || {
                    Mesh::connect(rank, s, addresses, Duration::from_secs(5)).unwrap()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    })
}

fn exercise(delivery: Delivery, budget: Duration, start: impl FnOnce(), finish: impl FnOnce()) {
    let layout = layout();
    let listener = PeerListener::bind("127.0.0.1", 0).unwrap();

    let name = format!("127.0.0.1:{}", listener.port());
    let ch = listener.versioned_channel();
    let (tx, rx) = mpsc::channel();
    let holder = super::super::net::PeerNet::start("127.0.0.1", 0, tx).unwrap();
    let source = Generation {
        name: format!("127.0.0.1:{}", holder.port()),
        epoch: 1,
        incarnation: 1,
    };
    let caches = (0..8).map(|_| scheduler(&name, budget)).collect::<Vec<_>>();
    let origin = Instant::now();
    let _endpoint = start_endpoint(
        listener,
        Arc::new(Mutex::new(Some((
            Generation {
                name: name.clone(),
                incarnation: 1,
                epoch: 1,
            },
            layout.clone(),
        )))),
    )
    .unwrap();
    let meshes = replica_meshes();
    let mut channel = Some(ch);
    let mut controls = Vec::new();
    let mut workers = Vec::new();
    let mut queries = Vec::new();
    for (i, mesh) in meshes.into_iter().enumerate() {
        let (mut c, _) = Control::new(
            origin,
            layout.clone(),
            i,
            Generation {
                name: name.clone(),
                incarnation: 1,
                epoch: 1,
            },
            channel.take(),
            Arc::default(),
            Arc::new(NoPush),
            0,
            5_000_000,
            Duration::from_secs(1),
        );
        c.known
            .insert(source.name.clone(), (source.clone(), layout.clone()));
        let control = Arc::new(Mutex::new(c));
        workers.push(
            Progress::start(
                Some((mesh, Group::new(0, (0..8).collect(), i).unwrap())),
                control.clone(),
                caches[i].clone(),
                None,
                origin,
            )
            .unwrap(),
        );
        controls.push(control);
        let mut scheduler = caches[i].lock();
        scheduler
            .submit_requests(&[RequestSpec {
                admission_id: 0,
                request_id: "follow".into(),
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: vec![],
                peer_holder: source.name.clone(),
                tokens: (1..=133).collect(),
                max_new_tokens: 1,
                max_cached_prefix_tokens: i32::MAX,
            }])
            .unwrap();
        scheduler
            .advance(&[ts_scheduler::ForwardEvent {
                kind: ts_scheduler::ForwardEventKind::PdBootstrapped,
                request_id: "follow".into(),
                tokens: vec![],
                spec_candidate_ids: vec![],
                reserve_num_tokens: 0,
                bootstrap_token: -1,
            }])
            .unwrap();
        scheduler.next_execution_plan(true, false);
        let q = scheduler.take_peer_lookups();
        assert_eq!(q.len(), 1);
        queries.push(q);
    }
    let idle = Instant::now();
    let idle_guards = caches.iter().map(|s| s.lock()).collect::<Vec<_>>();
    let idle_us = idle.elapsed().as_micros();
    drop(idle_guards);
    let issued = Instant::now();
    for (c, q) in controls.iter().zip(queries) {
        c.lock().dispatch(vec![], q, 0);
    }
    let windows = workers
        .iter()
        .enumerate()
        .map(|(rank, w)| {
            w.open(
                1,
                super::super::CacheWait::Execute,
                if rank == 7 && matches!(delivery, Delivery::DelayedAgreement) {
                    1
                } else {
                    0
                },
            )
        })
        .collect::<Vec<_>>();
    start();
    let frames = rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let Some(Message::Lookup(k, _, _, _, prompt)) = Message::decode(&frames[1], false) else {
        panic!("expected lookup")
    };
    let pages = (0..32)
        .map(|slot| PeerPageView {
            group_id: 0,
            slot,
            tier: PeerTier::Device,
            block_id: slot + 1,
            slot_gen: 0,
        })
        .collect::<Vec<_>>();
    let reply = Message::Offered(
        k,
        Some((
            Offer {
                id: 1,
                end: 128,
                manifest: manifest(&pages),
                submit_ms: Offer::window_ms(0),
            },
            prefix(&prompt.tokens[..128]),
            pages,
        )),
    );
    if matches!(delivery, Delivery::Late) {
        thread::sleep(budget + Duration::from_millis(10));
    }
    holder.versioned(&name, &reply).unwrap();
    let sent = issued.elapsed();
    finish();
    // No foreground agreement or scheduler tick until the forward completes.
    assert!(issued.elapsed() > budget);
    // Foreground ranks reacquire their cache locks before closing the window.
    let resume = Instant::now();
    let mut schedulers = caches.iter().map(|s| s.lock()).collect::<Vec<_>>();
    let resume_us = resume.elapsed().as_micros();
    drop(windows);
    eprintln!("lock_sample case={delivery:?} idle_us={idle_us} resume_us={resume_us}");
    let reports = controls
        .iter()
        .map(|c| c.lock().report())
        .collect::<Vec<_>>();
    let now = origin.elapsed().as_micros() as i64;
    for (rank, ((c, w), s)) in controls
        .iter()
        .zip(&workers)
        .zip(&mut schedulers)
        .enumerate()
    {
        let mut round = PeerRound {
            now_us: now,
            ..Default::default()
        };
        w.drain(&mut round).unwrap();
        assert_eq!(
            round.events.len(),
            usize::from(!matches!(delivery, Delivery::DelayedAgreement)),
            "background rank {rank}, {delivery:?}"
        );
        c.lock()
            .advance(Control::unpack(&reports).unwrap(), s, None, &mut round)
            .unwrap();
        assert_eq!(round.events.len(), 1);
        let hit = !matches!(delivery, Delivery::Late);
        assert_eq!(round.events[0].num_tokens, if hit { 128 } else { 0 });
        eprintln!("case={delivery:?} rank={rank} timeout_ms={} holder_send_ms={:.2} scheduler_delivery_ms={:.2} tokens={}",budget.as_millis(), sent.as_secs_f64()*1000.0,issued.elapsed().as_secs_f64()*1000.0,round.events[0].num_tokens);
        s.advance_peer(now, &round.events).unwrap();
        let plan = s.next_execution_plan(true, false);
        assert_eq!(
            plan.peer_fetches().len(),
            usize::from(hit),
            "scheduler rank {rank}, {delivery:?}"
        );
    }
    drop(schedulers);
}
#[test]
fn eight_schedulers_keep_timely_sharded_answers_across_a_long_forward() {
    for delivery in [
        Delivery::DuringForward,
        Delivery::DelayedAgreement,
        Delivery::Late,
    ] {
        exercise(
            delivery,
            Duration::from_millis(300),
            || {},
            || thread::sleep(Duration::from_millis(400)),
        );
    }
}

#[test]
fn four_seconds_after_lookup_repin_requires_every_original_shard() {
    delayed_checkpoint_reads(|| 4_000_001);
}

fn delayed_checkpoint_reads(wait: impl Fn() -> i64) {
    use super::super::{offers::Offers, v1::Disposition, wire::Prompt};
    use ts_scheduler::{ForwardEvent, ForwardEventKind};
    let layout = layout();
    let generation = |name: &str| Generation {
        name: name.into(),
        incarnation: 1,
        epoch: 1,
    };
    let reader = generation("reader:1");
    let holder = generation("holder:1");
    let spec = |id: &str, peer: &str| RequestSpec {
        admission_id: 0,
        request_id: id.into(),
        session_id: String::new(),
        cache_group_id: String::new(),
        shared_prefix_tokens: vec![],
        peer_holder: peer.into(),
        tokens: (1..=133).collect(),
        max_new_tokens: 4,
        max_cached_prefix_tokens: i32::MAX,
    };
    let event = |kind, id: &str, tokens| ForwardEvent {
        kind,
        request_id: id.into(),
        tokens,
        spec_candidate_ids: vec![],
        reserve_num_tokens: 0,
        bootstrap_token: -1,
    };
    for evict in [None, Some(7)] {
        let caches: Vec<_> = (0..8)
            .map(|_| {
                let s = scheduler(&holder.name, Duration::from_secs(1));
                let mut c = s.lock();
                c.submit_requests(&[spec("seed", "")]).unwrap();
                c.advance(&[event(ForwardEventKind::PdBootstrapped, "seed", vec![])])
                    .unwrap();
                assert!(!c
                    .next_execution_plan(true, false)
                    .forward_batches()
                    .is_empty());
                c.advance(&[event(ForwardEventKind::ExtendResult, "seed", vec![1])])
                    .unwrap();
                c.next_execution_plan(true, false);
                c.advance(&[event(ForwardEventKind::PdSucceeded, "seed", vec![])])
                    .unwrap();
                drop(c);
                s
            })
            .collect();
        let sched = scheduler(&reader.name, Duration::from_millis(50));
        let mut sched = sched.lock();
        sched
            .submit_requests(&[spec("follow", &holder.name)])
            .unwrap();
        sched
            .advance(&[event(ForwardEventKind::PdBootstrapped, "follow", vec![])])
            .unwrap();
        sched.next_execution_plan(true, false);
        let q = sched.take_peer_lookups().pop().unwrap();
        let mut a = Attempt::new(q);
        let query = a.query(&reader, &layout, &holder, layout.clone()).unwrap();
        let Message::Lookup(ref key, ..) = query else {
            unreachable!()
        };
        let mut offers: Vec<_> = (0..8).map(|_| Offers::new(Arc::default())).collect();
        let answer = offers[0].lookup(
            key,
            &holder,
            &layout,
            false,
            &query,
            &mut caches[0].lock(),
            &NoPush,
            1,
        );
        for h in &mut offers[1..] {
            h.install(&query, &answer, 4, 8, 1);
        }
        let mut round = PeerRound {
            now_us: 2,
            ..Default::default()
        };
        a.answer(&answer, 2, &mut round);
        assert!(round.events[0].num_tokens > 0);
        sched.advance_peer(2, &round.events).unwrap();
        let now = 2 + wait();
        a.tick(100, None, None, Duration::from_secs(1), now, &mut round);
        assert!(a.finished());
        for (h, c) in offers.iter_mut().zip(&caches) {
            h.expire(now, 0, &mut c.lock(), &NoPush);
        }
        if let Some(rank) = evict {
            assert!(caches[rank].lock().clear_cache());
        }
        let f = sched
            .next_execution_plan(true, false)
            .peer_fetches()
            .pop()
            .unwrap();
        let dest = layout_at(65536, false);
        let mut readers = (0..8)
            .map(|_| Attempt::restore(&f, &reader, &(holder.clone(), layout.clone())).unwrap())
            .collect::<Vec<_>>();
        assert!(
            Attempt::restore(&f, &reader, &(generation("new-holder"), layout.clone())).is_none()
        );
        let ready = readers
            .iter_mut()
            .enumerate()
            .map(|(rank, a)| a.reserve(f.clone(), &dest, rank, now).unwrap())
            .collect::<Vec<_>>();
        let mut old_offer = None;
        for a in &mut readers {
            for (rank, v) in ready.iter().enumerate() {
                if let Some(Message::Pin(_, o)) = a.vote(rank, v, 5_000_000, now, &mut round) {
                    old_offer = Some(o);
                }
            }
        }
        let old = old_offer.unwrap();
        let (Some(Message::Expired(_, expired)), None) = offers[0].pin(
            key,
            &old,
            &mut caches[0].lock(),
            &NoPush,
            NoPush.can_serve_disk(),
            now,
        ) else {
            panic!("expected expired")
        };
        let renew = readers[0].expired(key, &expired, &dest, now).unwrap();
        for a in &mut readers[1..] {
            assert_eq!(a.expired(key, &expired, &dest, now), Some(renew.clone()));
        }
        let Message::Lookup(_, _, _, _, Prompt { max_tokens, .. }) = &renew else {
            unreachable!()
        };
        assert_eq!(*max_tokens, f.end_tokens);
        let fresh = offers[0].lookup(
            key,
            &holder,
            &layout,
            false,
            &renew,
            &mut caches[0].lock(),
            &NoPush,
            now,
        );
        for h in &mut offers[1..] {
            h.install(&renew, &fresh, 4, 8, now);
        }
        let Message::Offered(_, Some((new, _, pages))) = &fresh else {
            panic!("missing renewed offer")
        };
        assert!(new.id > old.id);
        for a in &mut readers {
            assert!(a.renewed_offer(&answer, now).is_none());
            assert_eq!(
                a.renewed_offer(&fresh, now),
                Some(Message::Pin(key.clone(), new.clone()))
            );
            a.grant(key, &old, true, now);
        }
        let mut votes = Vec::new();
        for (rank, (h, c)) in offers.iter_mut().zip(&caches).enumerate() {
            let (_, v) = h.pin(
                key,
                new,
                &mut c.lock(),
                &NoPush,
                NoPush.can_serve_disk(),
                now,
            );
            let v = v.unwrap();
            assert_eq!(v.value != 0, evict != Some(rank));
            votes.push(v);
        }
        let ok = evict.is_none();
        for (h, c) in offers.iter_mut().zip(&caches) {
            let mut grant = None;
            for (rank, v) in votes.iter().enumerate() {
                grant = h.vote(rank, v, &mut c.lock(), true, now).or(grant);
            }
            assert_eq!(grant, Some(Message::Grant(key.clone(), new.clone(), ok)));
        }
        use super::super::read::Arena;
        let arena = Arena::new(0x100000 + 131072);
        let addr = |base: u64, block: i32| {
            base + 4096 * ((block - 1) % 8) as u64 + 64 * (1 + (block - 1) / 8) as u64
        };
        for p in pages {
            arena.write(addr(4096, p.block_id), &[1 + p.slot as u8; 64]);
        }
        let pool = Reads::start(
            Arc::new(arena.clone()),
            Arc::new(NoPush),
            std::num::NonZeroUsize::MIN,
            Duration::from_secs(300),
        )
        .unwrap();
        let mut done = Vec::new();
        for a in &mut readers {
            a.grant(key, new, ok, now);
            let wait = Instant::now();
            loop {
                if let (Some(v), _) = a.tick(
                    100,
                    Some(&pool),
                    None,
                    Duration::from_secs(1),
                    now,
                    &mut round,
                ) {
                    done.push(v);
                    break;
                }
                assert!(wait.elapsed() < Duration::from_secs(2));
                thread::yield_now();
            }
        }
        let disposition = if ok {
            Disposition::Complete
        } else {
            Disposition::Abort
        };
        for a in &mut readers {
            let mut release = None;
            for (rank, v) in done.iter().enumerate() {
                release = a.vote(rank, v, 5_000_000, now + 1, &mut round).or(release);
            }
            assert_eq!(
                release,
                Some(Message::Release(key.clone(), new.id, disposition))
            );
        }
        let mut closed = Vec::new();
        for (h, c) in offers.iter_mut().zip(&caches) {
            let (_, v) = h.close(key, new.id, disposition, &NoPush, now + 1);
            closed.push(v.unwrap());
            assert_eq!(
                h.pin(
                    key,
                    &old,
                    &mut c.lock(),
                    &NoPush,
                    NoPush.can_serve_disk(),
                    now + 1
                )
                .1
                .unwrap()
                .value,
                0
            );
        }
        for (rank, (a, h)) in readers.iter_mut().zip(&mut offers).enumerate() {
            let mut ack = None;
            for (member, v) in closed.iter().enumerate() {
                ack = h
                    .vote(member, v, &mut caches[rank].lock(), true, now + 1)
                    .or(ack);
            }
            assert_eq!(caches[rank].lock().peer_stats().pinned_blocks, 0);
            let Some(Message::Ack(k, id, d, c)) = ack else {
                panic!("no closure")
            };
            let mut result = PeerRound::default();
            a.ack(&k, id, d, c, &mut result);
            if rank == 0 {
                sched.advance_peer(now + 1, &result.events).unwrap();
                assert_eq!(
                    sched.peer_stats().landed_tokens,
                    if ok {
                        (f.end_tokens - f.begin_tokens) as u64
                    } else {
                        0
                    }
                );
            }
            assert_eq!(
                result.events[0].num_tokens,
                if ok { f.end_tokens } else { 0 }
            );
        }
        eprintln!("checkpoint wait_us={} evicted_rank={evict:?} extra_tokens={} bytes_per_page=64 copied_pages={} remaining_hard_pins=0", now-2,sched.peer_stats().landed_tokens,if ok {f.destinations.len()}else{0});
        for page in &f.destinations {
            let expected = if ok { 1 + page.slot as u8 } else { 0 };
            assert_eq!(
                arena.read_bytes(addr(0x100000 + 65536, page.block_id) - 64, 64),
                vec![expected; 64]
            );
        }
    }
}

#[test]
fn a_failed_progress_mesh_reports_the_error_before_worker_exit() {
    let mut meshes = replica_meshes().into_iter();
    let leader = meshes.next().unwrap();
    let follower = meshes.next().unwrap();
    let name = "mesh-failure";
    let origin = Instant::now();
    let (control, _) = Control::new(
        origin,
        layout(),
        1,
        Generation {
            name: name.into(),
            incarnation: 1,
            epoch: 1,
        },
        None,
        Arc::default(),
        Arc::new(NoPush),
        0,
        5_000_000,
        Duration::from_secs(1),
    );
    let progress = Progress::start(
        Some((follower, Group::new(0, (0..8).collect(), 1).unwrap())),
        Arc::new(Mutex::new(control)),
        scheduler(name, Duration::from_millis(50)),
        None,
        origin,
    )
    .unwrap();
    drop(leader);
    let deadline = Instant::now() + Duration::from_secs(5);
    let next_error = || loop {
        if let Err(e) = progress.drain(&mut PeerRound::default()) {
            break e;
        }
        assert!(
            Instant::now() < deadline,
            "worker did not report the mesh disconnect"
        );
        thread::sleep(Duration::from_millis(1));
    };
    assert!(matches!(next_error(), super::super::PeerError::Mesh(_)));
    assert!(matches!(
        next_error(),
        super::super::PeerError::WorkerExited
    ));
}

#[test]
fn a_worker_forwards_attribution_even_without_scheduler_events() {
    let mut round = PeerRound {
        now_us: 1,
        ..Default::default()
    };
    assert!(!round.has_feedback());
    round.decisions.push(("follow".into(), "lookup_miss"));
    assert!(round.has_feedback());
}

fn tiered_offer(
    layout: &Arc<Replica>,
    tiers: [PeerTier; 2],
    local_tokens: i32,
) -> (Attempt, Key, Offer, Vec<PeerPageView>, Message) {
    let generation = |name: &str| Generation {
        name: name.into(),
        incarnation: 1,
        epoch: 1,
    };
    let reader = generation("reader:1234");
    let holder = generation("holder:1234");
    let mut a = Attempt::new(PeerLookupView {
        request_id: "follow".into(),
        lease: ts_scheduler::PeerLeaseView {
            reader: reader.name.clone(),
            id: 2,
        },
        holder: holder.name.clone(),
        prefix_hashes: vec![],
        tokens: vec![42; 8],
        max_tokens: 8,
        local_tokens,
        deadline_us: 50_000,
    });
    let Some(Message::Lookup(key, ..)) = a.query(&reader, layout, &holder, layout.clone()) else {
        panic!("expected lookup")
    };
    let pages = tiers
        .into_iter()
        .enumerate()
        .map(|(i, tier)| PeerPageView {
            group_id: 0,
            slot: i as i32,
            block_id: i as i32 + 1,
            tier,
            slot_gen: u64::from(tier == PeerTier::Disk),
        })
        .collect::<Vec<_>>();
    let offer = Offer {
        id: 1,
        end: 8,
        manifest: manifest(&pages),
        submit_ms: Offer::window_ms(0),
    };
    let reply = Message::Offered(
        key.clone(),
        Some((offer.clone(), prefix(&a.lookup.tokens), pages.clone())),
    );
    (a, key, offer, pages, reply)
}

#[test]
fn layout_replies_are_scoped_to_one_live_discovery_and_its_deadline() {
    let layout = layout();
    let (query, key, _, _, _) = tiered_offer(&layout, [PeerTier::Device; 2], 0);
    let mut lookup = query.lookup;
    let (mut control, _) = Control::new(
        Instant::now(),
        layout.clone(),
        0,
        key.reader.clone(),
        None,
        Arc::default(),
        Arc::new(NoPush),
        0,
        0,
        Duration::from_secs(1),
    );
    let holder = key.holder;
    let current = Generation {
        epoch: 2,
        ..holder.clone()
    };
    let reply = |id, generation| {
        Message::LayoutReply(
            id,
            generation,
            layout.semantic,
            layout.digest,
            layout.descriptor.clone(),
        )
    };
    let cache = scheduler(&key.reader.name, Duration::from_secs(1));
    let mut scheduler = cache.lock();
    let mut round = PeerRound {
        now_us: 1,
        ..Default::default()
    };
    let id = lookup.lease.id;
    let mut attempt = Attempt::new(lookup.clone());
    // A static reader may still cache a late discovery reply, as before.
    assert!(attempt.accepts_layout(&holder.name, lookup.deadline_us));
    attempt.require_retirement = true;
    control.attempts.insert(id, attempt);
    control.receive(1, reply(id - 1, holder.clone()), &mut scheduler, &mut round);
    assert!(control.known.is_empty());
    control.receive(1, reply(id, current.clone()), &mut scheduler, &mut round);
    control.receive(1, reply(id, holder.clone()), &mut scheduler, &mut round);
    assert_eq!(control.known[&holder.name].0, current);

    lookup.lease.id += 1;
    round.now_us = lookup.deadline_us;
    let expired = lookup.lease.id;
    let mut attempt = Attempt::new(lookup);
    attempt.require_retirement = true;
    control.attempts.insert(expired, attempt);
    control.receive(
        round.now_us,
        reply(expired, holder.clone()),
        &mut scheduler,
        &mut round,
    );
    assert_eq!(control.known[&holder.name].0, current);
}

#[test]
fn an_offer_must_extend_the_local_prefix() {
    let layout = layout();
    for (local_tokens, expected) in [(7, 8), (8, 0), (9, 0)] {
        let (mut attempt, _, _, _, reply) =
            tiered_offer(&layout, [PeerTier::Device, PeerTier::Host], local_tokens);
        let mut round = PeerRound::default();
        attempt.answer(&reply, 1000, &mut round);
        assert_eq!(round.events[0].num_tokens, expected);
        assert_eq!(round.events[0].checkpoint.is_empty(), expected == 0);
    }
}

#[test]
fn a_reserved_suffix_publishes_once_after_closure_or_freeze() {
    let layout = layout();
    for (local_tokens, ack) in [
        (0, Some(Closure::Closed)),
        (4, Some(Closure::Gone)),
        (4, None),
    ] {
        let (mut a, k, offer, pages, reply) =
            tiered_offer(&layout, [PeerTier::Host, PeerTier::Device], local_tokens);
        let mut round = PeerRound::default();
        a.answer(&reply, 2, &mut round);
        // Even when lookup saw no local hit, by reservation time slot zero is local.
        let vote = a
            .reserve(
                PeerFetchView {
                    request_id: a.lookup.request_id.clone(),
                    lease: a.lookup.lease.clone(),
                    holder: k.holder.name.clone(),
                    begin_tokens: 4,
                    end_tokens: 8,
                    destinations: vec![PeerPageView {
                        block_id: 1,
                        tier: PeerTier::Host,
                        ..pages[1]
                    }],
                    checkpoint: vec![],
                    tokens: vec![],
                    prefix_hashes: vec![],
                },
                &layout,
                0,
                10,
            )
            .unwrap();
        assert_eq!(vote.value, 2);
        for i in 0..8 {
            a.vote(i, &vote, 5_000_000, 20, &mut round);
        }
        a.grant(&k, &offer, true, 25);
        round.events.clear();
        let mut done = vote;
        done.stage = DONE;
        done.value = if ack.is_none() { 2 } else { 1 };
        for i in 0..8 {
            a.vote(i, &done, 5_000_000, 50, &mut round);
        }
        if let Some(closure) = ack {
            assert!(round.events.is_empty());
            a.ack(&k, offer.id, Disposition::Complete, closure, &mut round);
            a.ack(&k, offer.id, Disposition::Complete, closure, &mut round);
        }
        a.tick(100, None, None, Duration::from_secs(1), 100, &mut round);
        assert_eq!(round.events.len(), 1);
        let event = &round.events[0];
        assert_eq!(
            event.kind,
            if ack.is_some() {
                PeerEventKind::FetchDone
            } else {
                PeerEventKind::FetchFrozen
            }
        );
        assert_eq!(
            event.num_tokens,
            if ack == Some(Closure::Closed) { 8 } else { 0 }
        );
    }
}

#[test]
fn restoring_a_queued_disk_offer_requires_a_disk_capable_holder_descriptor() {
    let disk = layout_at(4096, true);
    let (mut a, k, offer, _, reply) = tiered_offer(&disk, [PeerTier::Device, PeerTier::Disk], 4);
    let mut round = PeerRound::default();
    a.answer(&reply, 1000, &mut round);
    let fetch = PeerFetchView {
        lease: a.lookup.lease.clone(),
        request_id: a.lookup.request_id.clone(),
        holder: k.holder.name.clone(),
        begin_tokens: 4,
        end_tokens: offer.end,
        tokens: a.lookup.tokens.clone(),
        destinations: vec![],
        prefix_hashes: vec![],
        checkpoint: round.events.pop().unwrap().checkpoint,
    };
    assert!(Attempt::restore(&fetch, &k.reader, &(k.holder.clone(), disk)).is_some());
    assert!(Attempt::restore(&fetch, &k.reader, &(k.holder.clone(), layout())).is_none());
}

fn scheduler_with_max_leases(
    name: &str,
    budget: Duration,
    max_leases: usize,
) -> Arc<Mutex<Scheduler>> {
    crate::init_test_scheduler();
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals
            .set_item("ts", ts_scheduler::python_module(py).unwrap())
            .unwrap();
        globals.set_item("name", name).unwrap();
        globals
            .set_item("timeout_us", budget.as_micros() as u64)
            .unwrap();
        globals.set_item("max_leases", max_leases).unwrap();
        let code = r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.P
cfg.prefix_granularity = 4
cfg.max_scheduled_tokens = 256
cfg.max_batch_size = 8
cfg.max_resident_requests = 8
cfg.num_device_pages = 64
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = False
cfg.num_host_pages = 64
cfg.host_group_packing = [8]
cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
cfg.cache_groups = [ts.CacheGroupConfig(group_id="full", block_granularity=4, total_pages=64, cache_blocks_per_lcm_block=8,
    attn_kind=ts.AttnKind.Full, transfer_policy=ts.CacheTransferPolicy.FullSuffix, shard_count=8)]
cfg.peer_config = ts.PeerConfig(name=name, incarnation=1, max_leases=max_leases, soft_pin_us=1000000,
    hard_pin_us=1000000, lookup_timeout_us=timeout_us, min_fetch_tokens=4,
    landing_tier=ts.PeerLandingTier.Host, max_host_landing_bytes=128, host_block_bytes=[1], host_rank_count=8, host_ready_timeout_us=1000000,
    versioned_shards=True)
result = ts.Scheduler(cfg)
"#;
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Arc::new(Mutex::new(
            Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap(),
        ))
    })
}

#[test]
fn offers_lookup_truncates_gated_tail_copy_page_and_pin_grants_prefix() {
    use super::super::{offers::Offers, servicer::DevicePinGate};
    use ts_scheduler::{CopyDestinationPage, ForwardEvent, ForwardEventKind};

    let layout = layout();
    let generation = |name: &str| Generation {
        name: name.into(),
        incarnation: 1,
        epoch: 1,
    };
    let reader = generation("reader:1");
    let holder = generation("holder:1");
    let event = |kind, id: &str, tokens| ForwardEvent {
        kind,
        request_id: id.into(),
        tokens,
        spec_candidate_ids: vec![],
        reserve_num_tokens: 0,
        bootstrap_token: -1,
    };
    // Seed 16 tokens (4 pages of 4 tokens) on all 8 holder schedulers.
    let caches: Vec<_> = (0..8)
        .map(|_| {
            let s = scheduler(&holder.name, Duration::from_secs(1));
            let mut c = s.lock();
            c.submit_requests(&[RequestSpec {
                admission_id: 0,
                request_id: "seed".into(),
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: vec![],
                peer_holder: String::new(),
                tokens: (1..=17).collect(),
                max_new_tokens: 1,
                max_cached_prefix_tokens: i32::MAX,
            }])
            .unwrap();
            c.advance(&[event(ForwardEventKind::PdBootstrapped, "seed", vec![])])
                .unwrap();
            assert!(!c
                .next_execution_plan(true, false)
                .forward_batches()
                .is_empty());
            c.advance(&[event(ForwardEventKind::ExtendResult, "seed", vec![1])])
                .unwrap();
            c.next_execution_plan(true, false);
            c.advance(&[event(ForwardEventKind::PdSucceeded, "seed", vec![])])
                .unwrap();
            drop(c);
            s
        })
        .collect();

    let reader_sched = scheduler(&reader.name, Duration::from_millis(50));
    let mut rs = reader_sched.lock();
    rs.submit_requests(&[RequestSpec {
        admission_id: 0,
        request_id: "follow".into(),
        session_id: String::new(),
        cache_group_id: String::new(),
        shared_prefix_tokens: vec![],
        peer_holder: holder.name.clone(),
        tokens: (1..=17).collect(),
        max_new_tokens: 1,
        max_cached_prefix_tokens: i32::MAX,
    }])
    .unwrap();
    rs.advance(&[event(ForwardEventKind::PdBootstrapped, "follow", vec![])])
        .unwrap();
    rs.next_execution_plan(true, false);
    let q = rs.take_peer_lookups().pop().unwrap();
    drop(rs);
    let mut attempt = Attempt::new(q);
    let query = attempt
        .query(&reader, &layout, &holder, layout.clone())
        .unwrap();
    let Message::Lookup(ref key, ..) = query else {
        unreachable!()
    };

    // Inspect the full 4-page answer first to read the real block IDs of page 0 and page 3.
    let mut probe_offers = Offers::new(Arc::default());
    let full_reply = probe_offers.lookup(
        key,
        &holder,
        &layout,
        false,
        &query,
        &mut caches[0].lock(),
        &NoPush,
        10,
    );
    let Message::Offered(_, Some((full_offer, _, full_pages))) = full_reply else {
        panic!("expected 4-page full offer");
    };
    assert_eq!(full_offer.end, 16);
    assert_eq!(full_pages.len(), 4);
    let page0_block = full_pages.iter().find(|p| p.slot == 0).unwrap().block_id;
    let page3_block = full_pages.iter().find(|p| p.slot == 3).unwrap().block_id;

    // (b) When page 0 is gated in `DevicePinGate`, `Offers::lookup` returns `Offered(None)`.
    let gate = Arc::new(DevicePinGate::default());
    gate.record_unconfirmed_copies(
        1,
        &[CopyDestinationPage {
            group_id: 0,
            block_id: page0_block,
        }],
    );
    let mut offers: Vec<_> = (0..8).map(|_| Offers::new(gate.clone())).collect();
    let page0_reply = offers[0].lookup(
        key,
        &holder,
        &layout,
        false,
        &query,
        &mut caches[0].lock(),
        &NoPush,
        20,
    );
    assert_eq!(page0_reply, Message::Offered(key.clone(), None));

    // (a) Confirm page 0 and gate tail page 3: `Offers::lookup` offers `[page_0..page_2]`
    // (12 tokens) and `Offers::pin` across all 8 members grants `true`!
    gate.confirm_copies_through(1);
    gate.record_unconfirmed_copies(
        2,
        &[CopyDestinationPage {
            group_id: 0,
            block_id: page3_block,
        }],
    );
    let truncated = offers[0].lookup(
        key,
        &holder,
        &layout,
        false,
        &query,
        &mut caches[0].lock(),
        &NoPush,
        30,
    );
    let Message::Offered(_, Some((offer, _, pages))) = &truncated else {
        panic!("expected truncated 3-page offer, got {truncated:?}");
    };
    assert_eq!(offer.end, 12);
    assert_eq!(pages.len(), 3);
    assert!(pages.iter().all(|p| p.slot < 3));
    for h in &mut offers[1..] {
        h.install(&query, &truncated, 4, 8, 30);
    }
    let mut votes = Vec::new();
    for (h, c) in offers.iter_mut().zip(&caches) {
        let (_, v) = h.pin(key, offer, &mut c.lock(), &NoPush, false, 40);
        let v = v.unwrap();
        assert_eq!(v.value, 1, "truncated confirmed prefix must pin cleanly");
        votes.push(v);
    }
    for (h, c) in offers.iter_mut().zip(&caches) {
        let mut grant = None;
        for (rank, v) in votes.iter().enumerate() {
            grant = h.vote(rank, v, &mut c.lock(), false, 40).or(grant);
        }
        assert_eq!(
            grant,
            Some(Message::Grant(key.clone(), offer.clone(), true))
        );
    }
}

#[test]
fn answer_lookups_local_preserves_per_key_pin_and_release_capacity_fifo_barriers() {
    use ts_scheduler::{ForwardEvent, ForwardEventKind};

    let layout = layout();
    let listener = PeerListener::bind("127.0.0.1", 0).unwrap();
    let holder_name = format!("127.0.0.1:{}", listener.port());
    let holder_gen = Generation {
        name: holder_name.clone(),
        incarnation: 1,
        epoch: 1,
    };
    let ch = listener.versioned_channel();
    let _endpoint = start_endpoint(
        listener,
        Arc::new(Mutex::new(Some((holder_gen.clone(), layout.clone())))),
    )
    .unwrap();

    let (reader_tx, reader_rx) = mpsc::channel();
    let reader_net = super::super::net::PeerNet::start("127.0.0.1", 0, reader_tx).unwrap();
    let reader_gen = Generation {
        name: format!("127.0.0.1:{}", reader_net.port()),
        incarnation: 1,
        epoch: 1,
    };

    let event = |kind, id: &str, tokens| ForwardEvent {
        kind,
        request_id: id.into(),
        tokens,
        spec_candidate_ids: vec![],
        reserve_num_tokens: 0,
        bootstrap_token: -1,
    };
    // Configure `max_leases = 1` on the holder schedulers so capacity gating is exact.
    let caches: Vec<_> = (0..8)
        .map(|_| {
            let s = scheduler_with_max_leases(&holder_name, Duration::from_secs(1), 1);
            let mut c = s.lock();
            c.submit_requests(&[RequestSpec {
                admission_id: 0,
                request_id: "seed".into(),
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: vec![],
                peer_holder: String::new(),
                tokens: (1..=17).collect(),
                max_new_tokens: 1,
                max_cached_prefix_tokens: i32::MAX,
            }])
            .unwrap();
            c.advance(&[event(ForwardEventKind::PdBootstrapped, "seed", vec![])])
                .unwrap();
            c.next_execution_plan(true, false);
            c.advance(&[event(ForwardEventKind::ExtendResult, "seed", vec![1])])
                .unwrap();
            c.next_execution_plan(true, false);
            c.advance(&[event(ForwardEventKind::PdSucceeded, "seed", vec![])])
                .unwrap();
            drop(c);
            s
        })
        .collect();

    let origin = Instant::now();
    let inbox = ch.inbox.clone();
    let mut ch_opt = Some(ch);
    let mut controls: Vec<Control> = (0..8)
        .map(|rank| {
            let (c, _) = Control::new(
                origin,
                layout.clone(),
                rank,
                holder_gen.clone(),
                ch_opt.take(),
                Arc::default(),
                Arc::new(NoPush),
                0,
                5_000_000,
                Duration::from_secs(1),
            );
            c
        })
        .collect();

    // Build two real Lookup messages `lookup_k1` and `lookup_k2` from a reader scheduler.
    let make_lookup = |lease_idx: u64, rid: &str| -> (Key, Message) {
        let rs = scheduler(&reader_gen.name, Duration::from_secs(1));
        let mut s = rs.lock();
        s.submit_requests(&[RequestSpec {
            admission_id: lease_idx,
            request_id: rid.into(),
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: vec![],
            peer_holder: holder_name.clone(),
            tokens: (1..=17).collect(),
            max_new_tokens: 1,
            max_cached_prefix_tokens: i32::MAX,
        }])
        .unwrap();
        s.advance(&[event(ForwardEventKind::PdBootstrapped, rid, vec![])])
            .unwrap();
        s.next_execution_plan(true, false);
        let mut q = s.take_peer_lookups().pop().unwrap();
        q.lease.id = lease_idx;
        let mut a = Attempt::new(q);
        let msg = a
            .query(&reader_gen, &layout, &holder_gen, layout.clone())
            .unwrap();
        let Message::Lookup(ref k, ..) = msg else {
            unreachable!()
        };
        (k.clone(), msg)
    };
    let (k0, lookup_k0) = make_lookup(10, "r0");
    let (k1, lookup_k1) = make_lookup(11, "r1");
    let (k2, lookup_k2) = make_lookup(12, "r2");

    let recv_msg = || {
        let frames = reader_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        Message::decode(&frames[1], true).unwrap()
    };

    // Issue `lookup_k1` locally on rank 0 at t = 100 to establish soft `offer_1` (`until = 2_000_100`).
    inbox.lock().push_back((Instant::now(), lookup_k1.clone()));
    assert_eq!(
        controls[0].answer_lookups_local(&mut caches[0].lock(), 100),
        1
    );
    let Message::Offered(got_k1, Some((offer_1, _, _))) = recv_msg() else {
        panic!("expected soft offer_1 for k1");
    };
    assert_eq!(got_k1, k1);

    // Part A: Queue `[Lookup(K0), Pin(K1, offer_1), Lookup(K1)]` in `inbox`.
    // Calling `answer_lookups_local` at `now = 2_500_000` (past `offer_1.until`)
    // MUST hoist `Lookup(K0)` (`returns 1`) while keeping `Lookup(K1)` behind
    // `Pin(K1, offer_1)` so `offer_1` is NOT overwritten!
    {
        let mut q_inbox = inbox.lock();
        let now_inst = Instant::now();
        q_inbox.push_back((now_inst, lookup_k0));
        q_inbox.push_back((now_inst, Message::Pin(k1.clone(), offer_1.clone())));
        q_inbox.push_back((now_inst, lookup_k1));
    }
    assert_eq!(
        controls[0].answer_lookups_local(&mut caches[0].lock(), 2_500_000),
        1
    );
    let Message::Offered(got_k0, Some(_)) = recv_msg() else {
        panic!("expected Lookup(K0) ahead of Pin(K1) to be answered locally");
    };
    assert_eq!(got_k0, k0);
    assert_eq!(inbox.lock().len(), 2);

    // Run the coordinated round at t = 500_000 (two ticks: Pin -> PINNED votes -> Grant):
    // `Pin(K1, offer_1)` runs BEFORE `Lookup(K1)` and grants `Grant(K1, offer_1, true)`!
    let step_all = |controls: &mut [Control], caches: &[Arc<Mutex<Scheduler>>], now_us: i64| {
        let raw_reports: Vec<Vec<u8>> = controls.iter_mut().map(Control::report).collect();
        for (rank, c) in controls.iter_mut().enumerate() {
            let unpacked = Control::unpack(&raw_reports).unwrap();
            let mut round = PeerRound {
                now_us,
                ..Default::default()
            };
            c.advance(unpacked, &mut caches[rank].lock(), None, &mut round)
                .unwrap();
        }
    };
    step_all(&mut controls, &caches, 500_000);
    // `Lookup(K1)` ran AFTER `Pin(K1, offer_1)` transitioned `K1` to `Preparing`,
    // so `Lookup(K1)` returned a harmless miss without disturbing `Pin(K1)`!
    assert_eq!(recv_msg(), Message::Offered(k1.clone(), None));
    step_all(&mut controls, &caches, 500_100);
    assert_eq!(
        recv_msg(),
        Message::Grant(k1.clone(), offer_1.clone(), true)
    );

    // Part B: With `K1` holding the sole active lease (`max_leases = 1`), queue
    // `[Release(K1, offer_1.id, Complete), Lookup(K2)]` in `inbox`.
    // `answer_lookups_local` MUST NOT hoist `Lookup(K2)` ahead of `Release(K1)`.
    {
        let mut q_inbox = inbox.lock();
        let now_inst = Instant::now();
        q_inbox.push_back((
            now_inst,
            Message::Release(k1.clone(), offer_1.id, Disposition::Complete),
        ));
        q_inbox.push_back((now_inst, lookup_k2.clone()));
    }
    assert_eq!(
        controls[0].answer_lookups_local(&mut caches[0].lock(), 600_000),
        0,
        "Lookup(K2) must not bypass an earlier Release(K1) in inbox"
    );
    assert_eq!(inbox.lock().len(), 2);

    // Keep only `Release(K1)` for the close+unpin round, then verify `Lookup(K2)`
    // succeeds immediately once `Release(K1)` has freed the `max_leases = 1` slot!
    let saved_lookup_k2 = inbox.lock().pop_back().unwrap().1;
    step_all(&mut controls, &caches, 600_100);
    step_all(&mut controls, &caches, 600_200);
    assert_eq!(
        recv_msg(),
        Message::Ack(
            k1.clone(),
            offer_1.id,
            Disposition::Complete,
            Closure::Closed
        )
    );
    inbox.lock().push_back((Instant::now(), saved_lookup_k2));
    assert_eq!(
        controls[0].answer_lookups_local(&mut caches[0].lock(), 600_300),
        1
    );
    let Message::Offered(got_k2, Some((offer_2, _, _))) = recv_msg() else {
        panic!("expected Lookup(K2) to hit once Release(K1) freed capacity");
    };
    assert_eq!(got_k2, k2);
    assert_eq!(offer_2.end, 16);
}
