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

async fn check_health(engine: &Engine) -> Vec<bool> {
    let request = ControlRequest::CheckHealth(ts_wire::control::CheckHealthReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    tokio::time::timeout(Duration::from_secs(5), engine.client.control(request))
        .await
        .expect("health query blocked on the control loop")
        .unwrap()
        .into_iter()
        .map(|reply| match reply {
            ControlOutput::CheckHealth(reply) => reply.success,
            reply => panic!("unexpected reply {reply:?}"),
        })
        .collect()
}

fn health_setup() -> Setup {
    Setup {
        health_timeout: Some(Duration::from_secs(2)),
        ..Setup::default()
    }
}

#[test]
fn read_ahead_stop_never_reopens_serving_on_the_owner() {
    for depth in 0..=2 {
        let health: Vec<_> = (0..2)
            .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
            .collect();
        // Fill the pipeline with distinct prompts. The first commit reads the
        // closing input while another `depth` forwards remain in flight.
        let mut script: Script = (0..=depth)
            .map(|i| vec![add(&format!("closing-{i}"), 1 + 100 * i as i32, 32, 5)])
            .collect();
        script.push(Vec::new());
        let completion = Gate::closed();
        let mut closing_epoch = None;
        let ranks = run_scripted_live(
            Layout::Tp(2),
            depth,
            Tiers::DeviceOnly,
            Setup {
                health: health.clone(),
                completion_gate: Some(completion.clone()),
                ..Setup::default()
            },
            vec![script],
            no_reaction,
            LiveRun {
                inputs: Vec::new(),
                drive: |_: &[LiveObservation], _: &AtomicBool| {
                    let _release = ReleaseStoreGate(completion.clone());
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !completion.entered.load(Ordering::Acquire) {
                        assert!(Instant::now() < deadline, "no commit at depth {depth}");
                        thread::sleep(Duration::from_millis(1));
                    }
                    let owner = health[0].snapshot();
                    assert_eq!(
                        owner.lifecycle,
                        HealthLifecycle::Maintenance,
                        "depth {depth}"
                    );
                    closing_epoch = Some(owner.epoch);
                },
            },
        );
        for (rank, member) in ranks.iter().zip(&health) {
            assert!(rank.outcome.is_ok(), "depth {depth}: {:?}", rank.outcome);
            assert!(rank.forwards > depth, "depth {depth}");
            let state = member.snapshot();
            assert_eq!(
                state.lifecycle,
                HealthLifecycle::Maintenance,
                "depth {depth}"
            );
            // Reopening and stopping again would leave the same lifecycle
            // but advance the epoch twice more.
            assert_eq!(Some(state.epoch), closing_epoch, "depth {depth}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_probes_each_role_without_pd_rooms_or_transfers() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let wire = Arc::new(Mutex::new(Wire::default()));
        let engine = start_ranks_with(
            Layout::Single,
            0,
            Tiers::DeviceOnly,
            Setup {
                pd: (role != Role::Plain).then(|| Pd {
                    role,
                    wire: wire.clone(),
                }),
                ..health_setup()
            },
        )
        .await;
        assert_eq!(check_health(&engine).await, [true], "{role:?}");
        let released = engine.released();
        if role == Role::Decode {
            assert!(released.is_empty());
            assert_eq!(engine.idle_forwards(0), 1);
            assert_eq!(
                engine.ranks[0]
                    .idle_synchronizations
                    .load(Ordering::Relaxed),
                1
            );
        } else {
            assert_eq!(released.len(), 1, "{role:?}");
            assert_eq!(released[0].1, if role == Role::Plain { 2 } else { 1 });
        }
        assert!(wire.lock().unwrap().rooms.is_empty(), "{role:?}");
        assert!(
            engine.ranks[0].landed.lock().unwrap().is_empty(),
            "{role:?}"
        );
        let admission = admission_on_every_rank(&engine).await;
        assert_eq!(
            admission[0].free_slots, admission[0].total_slots,
            "{role:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_reuses_business_commits_but_probes_do_not_renew_them() {
    let engine = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    let chunks = run(&engine.client, request("business", 300, budget(3))).await;
    assert_eq!(tokens(&chunks), [1000, 1001, 1002]);
    flush_until_idle(&engine).await;
    let plans = engine.ranks[0].plans.lock().unwrap().len();
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.ranks[0].plans.lock().unwrap().len(), plans);
    assert_eq!(engine.released(), [("business".to_owned(), 5)]);

    let idle = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    for expected in 1..=2 {
        assert_eq!(check_health(&idle).await, [true]);
        assert_eq!(idle.released().len(), expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_requires_every_tensor_and_pipeline_rank() {
    for layout in [Layout::Tp(2), Layout::Pp(2), Layout::TpDp { tp: 2, dp: 2 }] {
        let engine = start_ranks_with(layout, 2, Tiers::DeviceOnly, health_setup()).await;
        assert!(
            check_health(&engine).await.into_iter().all(|ready| ready),
            "{layout:?}"
        );
        engine.settle().await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            let released = member.released.lock().unwrap();
            assert_eq!(released.len(), 1, "{layout:?}, rank {rank}");
            if !matches!(layout, Layout::Pp(_)) || rank == 1 {
                assert_eq!(released[0].1, 4, "{layout:?}, rank {rank}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_pause_and_memory_release_invalidate_recent_business() {
    let engine = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, health_setup()).await;
    run(&engine.client, request("before-maintenance", 8, budget(2))).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(
        control(&engine, pause("wait")).await,
        [("PauseSchedulerReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(
        control(&engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released().len(), 2, "resume needs new evidence");
    assert_eq!(
        control(&engine, memory_request(true, None, None)).await,
        [("ReleaseMemoryOccupationReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(
        control(&engine, memory_request(false, None, None)).await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(
        engine.released().len(),
        3,
        "memory restoration needs new evidence"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn follower_local_stop_keeps_idle_probe_collectives_aligned() {
    let layout = Layout::Tp(2);
    let setup = health_setup();
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
        .collect();
    let (listeners, addresses) = mesh_listeners(2);
    let (ready, ready_ranks) = std::sync::mpsc::channel();
    let (reports, outcomes) = std::sync::mpsc::channel();
    let mut commands = Vec::new();
    let mut released = Vec::new();
    let mut threads = Vec::new();
    for (rank, listener) in listeners.into_iter().enumerate() {
        let device = fake_device(layout, rank, &setup);
        released.push(device.released.clone());
        let (send, receive) = std::sync::mpsc::channel();
        commands.push(send);
        let (ready, reports) = (ready.clone(), reports.clone());
        let (setup, health, addresses) = (setup.clone(), health[rank].clone(), addresses.clone());
        threads.push(thread::spawn(move || {
            let mesh = Mesh::connect(rank, listener, &addresses, Duration::from_secs(5)).unwrap();
            let replica = Group::new(1, vec![0, 1], rank).unwrap();
            let scheduler = Arc::new(parking_lot::Mutex::new(new_scheduler(
                Tiers::DeviceOnly,
                Role::Plain,
                1,
                &setup,
            )));
            let outputs = OutputProcessor::new(
                None,
                1,
                None,
                Role::Plain,
                false,
                RequestLogConfig {
                    is_reporting_rank: false,
                    include_finish_stats: false,
                },
                false,
                None,
            );
            let mut event_loop = EventLoop::new(
                scheduler,
                device,
                None::<ScriptedFrontend>,
                outputs,
                loop_config(0, false, &setup),
                Ranks {
                    mesh,
                    replica,
                    pp: None,
                    dp: None,
                    ep: None,
                },
                Subsystems::default(),
            );
            event_loop.attach_health(health.clone(), 1);
            health.mark_serving(Instant::now());
            ready.send(rank).unwrap();
            while let Ok(stop) = receive.recv() {
                let outcome = event_loop.round(stop).map_err(|error| error.to_string());
                let finished = outcome != Ok(false);
                reports.send((rank, outcome.clone())).unwrap();
                if finished {
                    return outcome.map(|_| ());
                }
            }
            Ok(())
        }));
    }
    for _ in 0..2 {
        ready_ranks.recv_timeout(Duration::from_secs(10)).unwrap();
    }
    for member in &health {
        assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Serving);
    }
    let mut check = Box::pin(health[0].check_forward());
    tokio::select! {
        biased;
        result = &mut check => panic!("idle check bypassed its probe: {result}"),
        () = std::future::ready(()) => {}
    }
    let round = |stops: [bool; 2]| {
        for (send, stop) in commands.iter().zip(stops) {
            send.send(stop).unwrap();
        }
        let mut results: Vec<_> = (0..2)
            .map(|_| {
                outcomes
                    .recv_timeout(Duration::from_secs(10))
                    .expect("replica rounds must not hang on a follower's local stop")
            })
            .collect();
        results.sort_by_key(|(rank, _)| *rank);
        results
    };
    let mut result = None;
    for _ in 0..16 {
        // The owner starts the pending probe in this exact round. A local
        // follower signal must not change only its admission or collectives.
        assert_eq!(round([false, true]), [(0, Ok(false)), (1, Ok(false))]);
        for member in &health {
            assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Serving);
        }
        tokio::select! {
            biased;
            healthy = &mut check => { result = Some(healthy); break; },
            () = std::future::ready(()) => {}
        }
    }
    assert_eq!(result, Some(true), "the probe must compute and retire");
    let owner_release = released[0].lock().unwrap().clone();
    assert_eq!(owner_release.len(), 1);
    assert_eq!(*released[1].lock().unwrap(), owner_release);
    assert_eq!(round([true, false]), [(0, Ok(true)), (1, Ok(true))]);
    for member in &health {
        assert_eq!(member.snapshot().lifecycle, HealthLifecycle::Maintenance);
    }
    for thread in threads {
        assert_eq!(thread.join().unwrap(), Ok(()));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_does_not_use_startup_requests_as_business_evidence() {
    let engine = start_ranks_with(
        Layout::Single,
        2,
        Tiers::DeviceOnly,
        Setup {
            startup: vec![startup::Phase {
                prompt_len: 32,
                batch: 1,
            }],
            ..health_setup()
        },
    )
    .await;
    let startup_released = engine.released().len();
    assert_eq!(startup_released, 1);
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released().len(), startup_released + 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_checks_preserve_overlapping_business_and_request_capacity() {
    for depth in [0, 2] {
        let engine =
            start_ranks_with(Layout::Tp(2), depth, Tiers::DeviceOnly, health_setup()).await;
        let stream = engine
            .client
            .generate(request("overlapping-business", 32, budget(30)))
            .await
            .unwrap();
        let (healthy, chunks) = tokio::join!(check_health(&engine), collect(stream));
        assert_eq!(healthy, [true]);
        assert_eq!(tokens(&chunks), (1000..1030).collect::<Vec<_>>());
        engine.settle().await;
        let admission = admission_on_every_rank(&engine).await;
        for (rank, capacity) in admission.into_iter().enumerate() {
            assert_eq!(
                capacity.free_slots, capacity.total_slots,
                "depth {depth}, rank {rank}"
            );
            assert_eq!(
                engine.released_on(rank),
                [("overlapping-business".to_owned(), 30 + depth as i32)]
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_stalled_rank_times_out_and_keeps_probe_until_retirement() {
    for layout in [Layout::Single, Layout::Tp(2), Layout::Pp(2)] {
        let stalled_rank = layout.sizes().0 - 1;
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_forward_rank: Some(stalled_rank),
                ..Setup::default()
            },
        )
        .await;
        let began = Instant::now();
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(began.elapsed() < Duration::from_secs(2), "{layout:?}");
        assert!(
            !engine.ranks[stalled_rank].plans.lock().unwrap().is_empty(),
            "{layout:?}"
        );
        assert!(engine.released_on(stalled_rank).is_empty(), "{layout:?}");
        // The existing timed-out GPU work still owns this check's slot.
        let began = Instant::now();
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(began.elapsed() < Duration::from_millis(120), "{layout:?}");
        engine.ranks[stalled_rank]
            .launch_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while engine
                .ranks
                .iter()
                .any(|rank| rank.released.lock().unwrap().is_empty())
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("late completion must still retire the old probe");
        // GetAdmission crosses a normal round after local release/fence work.
        let capacity = admission_on_every_rank(&engine).await;
        for rank in capacity {
            assert_eq!(rank.free_slots, rank.total_slots, "{layout:?}");
        }
        assert_eq!(check_health(&engine).await, [true], "{layout:?}");
        engine.settle().await;
        assert_eq!(engine.released().len(), 2, "{layout:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hundred_health_callers_share_one_synchronized_decode_idle_round() {
    for hold_until_timeout in [false, true] {
        let budget = Duration::from_secs(2);
        let engine = start_ranks_with(
            Layout::Tp(2),
            0,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(budget),
                held_forward_rank: Some(1),
                pd: Some(Pd {
                    role: Role::Decode,
                    wire: Arc::default(),
                }),
                ..Setup::default()
            },
        )
        .await;
        // Socket registration can finish before the rank enters Serving.
        // Cross one normal control round before measuring a shared probe.
        admission_on_every_rank(&engine).await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            let snapshot = member.health.as_ref().unwrap().snapshot();
            assert_eq!(
                snapshot.lifecycle,
                HealthLifecycle::Serving,
                "rank {rank} must enter Serving before the probe budget starts: {snapshot:?}"
            );
        }
        // Use the native entry each transport RPC awaits. The typed test
        // client's control() serializes operations with the same reply tag.
        let health = engine.ranks[0].health.as_ref().unwrap();
        let started = tokio::time::Instant::now();
        let mut callers = Vec::with_capacity(100);
        for index in 0..100 {
            if index == 50 && hold_until_timeout {
                tokio::time::sleep_until(started + budget / 2).await;
            }
            let mut caller = Box::pin(health.check_forward());
            // Poll each caller through registration before registering the
            // next. The blocked follower synchronization keeps all 100 checks in flight.
            tokio::select! {
                biased;
                result = &mut caller => {
                    let snapshot = health.snapshot();
                    panic!("caller {index} bypassed the held synchronization: {result}; hold_until_timeout={hold_until_timeout}; lifecycle={:?}; loop_age={:?}; snapshot={snapshot:?}",
                        snapshot.lifecycle, Instant::now().saturating_duration_since(snapshot.last_loop_progress));
                },
                () = std::future::ready(()) => {}
            }
            callers.push(caller);
        }
        // Include the creator among the callers that stop waiting.
        drop(callers.drain(..25));
        let sync = engine.ranks[1].launch_gate.as_ref().unwrap();
        tokio::time::timeout_at(started + budget, async {
            while !sync.entered.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the follower must reach the held execution stream synchronization");
        if !hold_until_timeout {
            sync.open();
        }
        // This bound falls between the original deadline and the deadline
        // a late caller would have received if joining renewed the budget.
        tokio::time::timeout_at(started + budget + budget / 4, async {
            for caller in callers {
                assert_eq!(caller.await, !hold_until_timeout);
            }
        })
        .await
        .expect("late callers or cancellation renewed the deadline");
        if hold_until_timeout {
            assert!(tokio::time::Instant::now() >= started + budget);
            assert_eq!(check_health(&engine).await, [false]);
        }
        sync.open();
        admission_on_every_rank(&engine).await;
        if hold_until_timeout {
            assert_eq!(check_health(&engine).await, [false]);
        }
        for (rank, member) in engine.ranks.iter().enumerate() {
            assert_eq!(engine.idle_forwards(rank), 1);
            assert_eq!(member.idle_synchronizations.load(Ordering::Relaxed), 1);
            assert!(engine.released_on(rank).is_empty());
            assert!(member
                .plans
                .lock()
                .unwrap()
                .iter()
                .all(|(_, rows, _)| rows.is_empty()));
        }
        for capacity in admission_on_every_rank(&engine).await {
            assert_eq!(capacity.free_slots, capacity.total_slots);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_fused_probe_ignores_stop_tokens() {
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            eos_token_ids: vec![1000],
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.released()[0].1, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_data_parallel_business_cannot_mask_a_stalled_replica() {
    let engine = start_ranks_with(
        Layout::Dp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            health_timeout: Some(Duration::from_millis(180)),
            held_forward_rank: Some(1),
            ..Setup::default()
        },
    )
    .await;
    let mut business = request("healthy-replica-business", 16, budget(2));
    business.data_parallel_rank = Some(0);
    assert_eq!(tokens(&run(&engine.client, business).await), [1000, 1001]);
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.ranks[0]
            .health
            .as_ref()
            .unwrap()
            .snapshot()
            .last_business_success
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the healthy replica must publish its own business completion");
    assert!(engine.ranks[1]
        .health
        .as_ref()
        .unwrap()
        .snapshot()
        .last_business_success
        .is_none());
    let mut ready = check_health(&engine).await;
    ready.sort_unstable();
    assert_eq!(ready, [false, true]);
    assert!(engine.released_on(1).is_empty());
    engine.ranks[1].launch_gate.as_ref().unwrap().open();
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_expired_admission_never_dispatches_the_old_probe() {
    for (layout, held_rank) in [(Layout::Single, 0), (Layout::Tp(2), 0), (Layout::Tp(2), 1)] {
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_probe_admission_rank: Some(held_rank),
                ..Setup::default()
            },
        )
        .await;
        assert_eq!(check_health(&engine).await, [false], "{layout:?}");
        assert!(
            engine.ranks[held_rank]
                .probe_admission_reached
                .load(Ordering::Acquire),
            "{layout:?}"
        );
        engine.ranks[held_rank]
            .probe_admission_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while engine.released_on(0).is_empty() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("expired preparation must retire its registered device state");
        let old_rid = engine.released_on(0)[0].0.clone();
        let capacity = admission_on_every_rank(&engine).await;
        for (rank, member) in engine.ranks.iter().enumerate() {
            assert!(
                member
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|(_, rids, _)| !rids.contains(&old_rid)),
                "{layout:?}, rank {rank}"
            );
            assert_eq!(
                capacity[rank].free_slots, capacity[rank].total_slots,
                "{layout:?}, rank {rank}"
            );
        }
        tokio::time::timeout(Duration::from_secs(3), async {
            while check_health(&engine).await != [true] {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("a new check must execute after expired preparation retired");
        engine.settle().await;
        assert_eq!(engine.released().len(), 2, "{layout:?}");
    }
}

struct FirstCheckFrontend {
    inner: ScriptedFrontend,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
}

/// Submit the native check on this exact round, without yielding the loop
/// to another thread or waiting for a timer to establish ordering.
async fn start_idle_check(health: Arc<Health>) -> impl std::future::Future<Output = bool> {
    let mut check = Box::pin(async move { health.check_forward().await });
    tokio::select! {
        biased;
        result = &mut check => panic!("idle check bypassed its probe: {result}"),
        () = std::future::ready(()) => check,
    }
}

fn first_check(
    mut first: Option<(Arc<Health>, tokio::runtime::Handle)>,
) -> Box<dyn FnMut() + Send> {
    Box::new(move || {
        if let Some((health, runtime)) = first.take() {
            // Cancel only the caller, leaving the original timer alive.
            drop(runtime.block_on(start_idle_check(health)));
        }
    })
}

impl Frontend for FirstCheckFrontend {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        if self.skip_receives > 0 {
            self.skip_receives -= 1;
            return self.inner.receive(wait);
        }
        (self.on_receive)();
        self.inner.receive(wait)
    }

    fn closed(&self) -> bool {
        self.inner.closed()
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, load: Load) {
        self.inner.send(outputs, load);
    }

    fn reply(&mut self, output: ControlOutput) {
        self.inner.reply(output);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_expired_probe_propagates_expert_recording_failure() {
    fn windowed(size: usize, rank: usize) -> EplbConfig {
        EplbConfig {
            window_size: 1,
            rebalance_num_iterations: 100,
            ..eplb_config(size, rank)
        }
    }

    let timeout = Duration::from_millis(250);
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(timeout, Instant::now())))
        .collect();
    let setup = Setup {
        health: health.clone(),
        eplb: Some(windowed),
        held_probe_admission_rank: Some(0),
        ..Setup::default()
    };
    let layout = Layout::Dp(2);
    let (listeners, addresses) = mesh_listeners(2);
    let runtime = tokio::runtime::Handle::current();
    let mut admission_gate = None;
    let mut observations = Vec::new();
    let threads: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, mesh_listener)| {
            let mut device = fake_device(layout, rank, &setup);
            // Both ranks fail at the same real recording edge. The peer exits
            // too, so the old swallowed-error path cannot hang in its next DP
            // collective and masquerade as the expected data-plane failure.
            device.fail_expert_recording = true;
            if rank == 0 {
                admission_gate = device.probe_admission_gate.clone();
            }
            observations.push((device.plans.clone(), device.idle_forwards.clone()));
            let mut script = vec![Vec::new(); 4];
            if rank == 1 {
                script[0].push(EngineRequest::Add(Box::new(request(
                    "peer-business-during-probe-cancel",
                    8,
                    budget(3),
                ))));
            }
            let frontend = FirstCheckFrontend {
                inner: ScriptedFrontend {
                    input: None,
                    script: script.into(),
                    react: no_reaction,
                    reacted: Vec::new(),
                    replies: Arc::default(),
                    finished: Arc::default(),
                    outputs: Arc::default(),
                },
                skip_receives: 0,
                on_receive: first_check((rank == 0).then(|| (health[0].clone(), runtime.clone()))),
            };
            let spec = RankSpec {
                rank,
                layout,
                tiers: Tiers::DeviceOnly,
                config: loop_config(0, false, &setup),
                setup: setup.clone(),
                mesh_listener,
                addresses: addresses.clone(),
                scheduler_observer: None,
                kv_events_progress: None,
            };
            thread::spawn(move || {
                let outcome = run_rank(spec, device, None, || frontend, &AtomicBool::new(false));
                let recording_error = matches!(
                    &outcome,
                    Err(LoopError::DataPlane(DataPlaneError(message)))
                        if message == "injected expert recording failure"
                );
                (outcome.map_err(|error| error.to_string()), recording_error)
            })
        })
        .collect();
    let admission_gate = admission_gate.unwrap();
    let reached = tokio::time::timeout(Duration::from_secs(3), async {
        while !admission_gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    if reached.is_ok() {
        tokio::time::sleep(timeout + Duration::from_millis(30)).await;
    }
    admission_gate.open();
    reached.expect("the first round must admit the probe before its deadline");
    let outcomes = tokio::time::timeout(
        Duration::from_secs(30),
        tokio::task::spawn_blocking(move || {
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        }),
    )
    .await
    .expect("both ranks must exit after the recording failure")
    .unwrap();
    assert!(
        outcomes[0].1,
        "probe cancellation lost its data-plane error: {:?}",
        outcomes[0].0
    );
    assert_eq!(health[0].snapshot().lifecycle, HealthLifecycle::Fatal);
    assert_eq!(*observations[0].1.lock().unwrap(), 1);
    assert!(observations[0]
        .0
        .lock()
        .unwrap()
        .iter()
        .all(|(_, rids, _)| rids.is_empty()));
    assert!(observations[1]
        .0
        .lock()
        .unwrap()
        .iter()
        .any(|(_, rids, _)| rids
            .iter()
            .any(|rid| rid == "peer-business-during-probe-cancel")));
}

#[tokio::test(flavor = "multi_thread")]
async fn one_scheduler_rejects_after_probe_preflight() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            small_cache_rank: Some(1),
            query_shard_size: Some(128),
            max_scheduled_tokens: Some(128),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
    for rank in &engine.ranks {
        assert!(rank.plans.lock().unwrap().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_rejects_probe_on_one_member_without_splitting_tp() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            reject_probe_rank: Some(1),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    assert!(engine.released().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_probe_recomputes_its_full_query_geometry() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            query_shard_size: Some(32),
            max_scheduled_tokens: Some(32),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    // Identical token IDs deliberately leave a reusable cached prefix after
    // the first probe; readiness must compute its own full query span again.
    for expected in 1..=2 {
        assert_eq!(check_health(&engine).await, [true]);
        assert_eq!(engine.released().len(), expected);
    }
    engine.settle().await;
    for member in &engine.ranks {
        let lengths: Vec<i32> = member
            .prefill_lengths
            .lock()
            .unwrap()
            .iter()
            .map(|(_, len)| *len)
            .collect();
        assert_eq!(lengths, [32, 32]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_probe_refuses_a_chunk_below_its_query_geometry() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        2,
        Tiers::DeviceOnly,
        Setup {
            query_shard_size: Some(32),
            max_scheduled_tokens: Some(16),
            pd: Some(Pd {
                role: Role::Prefill,
                wire: Arc::default(),
            }),
            ..health_setup()
        },
    )
    .await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.settle().await;
    let capacity = admission_on_every_rank(&engine).await;
    for (rank, member) in engine.ranks.iter().enumerate() {
        assert_eq!(capacity[rank].free_slots, capacity[rank].total_slots);
        assert!(member
            .prefill_lengths
            .lock()
            .unwrap()
            .iter()
            .all(|(_, len)| *len < 32));
        assert!(member
            .health
            .as_ref()
            .unwrap()
            .snapshot()
            .last_business_success
            .is_none());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_private_request_id_stays_reserved_until_replica_retirement() {
    for (layout, held_rank) in [(Layout::Single, 0), (Layout::Tp(2), 1)] {
        let engine = start_ranks_with(
            layout,
            2,
            Tiers::DeviceOnly,
            Setup {
                health_timeout: Some(Duration::from_millis(180)),
                held_replay_retirement_rank: Some(held_rank),
                ..Setup::default()
            },
        )
        .await;
        let pending_check = check_health(&engine);
        tokio::pin!(pending_check);
        tokio::select! {
            result = &mut pending_check => panic!("probe answered before its held retirement: {result:?}"),
            () = async {
                tokio::time::timeout(Duration::from_secs(2), async {
                    while engine.released_on(0).is_empty() {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                }).await.expect("probe must reach its device release");
            } => {}
        }
        let private_rid = engine.released_on(0)[0].0.clone();
        let collision = tokio::time::timeout(
            Duration::from_secs(2),
            run(&engine.client, request(&private_rid, 3, budget(2))),
        )
        .await
        .expect("a private ID collision must answer with a refusal");
        assert!(tokens(&collision).is_empty());
        let last = collision
            .last()
            .expect("the private ID collision must answer");
        assert_eq!(last.finish_reason.as_deref(), Some("abort"));
        let details = &last.finish_details.as_ref().unwrap().0;
        assert!(details
            .iter()
            .any(|(key, value)| key == "status_code" && value == &Value::from(409i64)));
        assert_eq!(
            engine.released().len(),
            1,
            "collision must not create a new device admission"
        );
        assert_eq!(pending_check.await, [false]);
        engine.ranks[held_rank]
            .replay_retirement_gate
            .as_ref()
            .unwrap()
            .open();
        tokio::time::timeout(Duration::from_secs(3), async {
            while check_health(&engine).await != [true] {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("old probe must retire before a new check succeeds");
        let after = run(&engine.client, request(&private_rid, 3, budget(2))).await;
        assert_eq!(tokens(&after), [1000, 1001]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_queue_drain_requires_a_new_probe_before_recovery() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::L3,
        Setup {
            health: vec![health.clone()],
            l3_held_queries: true,
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("drained-after-timeout", 65, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("business must be queued on the held storage query");
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    assert!(engine.client.abort("drained-after-timeout").await.unwrap());
    drop(business);
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.released().is_empty() || health.snapshot().no_progress_since.is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the aborted business request must actually drain without computation");
    assert_eq!(engine.released(), [("drained-after-timeout".to_owned(), 0)]);
    assert!(health.snapshot().last_business_success.is_none());
    assert!(
        !health.check(Instant::now()),
        "queue drain and a fresh heartbeat are not recovery"
    );
    let pending = check_health(&engine);
    tokio::pin!(pending);
    tokio::select! {
        result = &mut pending => panic!("queue drain bypassed the recovery probe: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("recovery must admit a real probe");
        } => {}
    }
    engine.ranks[0].storage_gate.open();
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    assert_eq!(pending.await, [true]);
    engine.settle().await;
    let released = engine.released();
    assert_eq!(released.len(), 2);
    assert!(released
        .iter()
        .any(|(rid, tokens)| rid != "drained-after-timeout" && *tokens == 2));
    assert!(
        health.snapshot().last_business_success.is_none(),
        "recovery probe is not business evidence"
    );
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_delayed_business_publication_is_not_recovery() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let release = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            release_gate: Some(release.clone()),
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("computed-before-release-stall", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !release.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("valid business commit must reach the held release");
    let completed_before_release = Instant::now();
    assert!(
        health.snapshot().last_business_success.is_none(),
        "the round has not published its commit yet"
    );
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    release.open();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the valid business commit must be recorded");
    assert!(
        published <= completed_before_release,
        "business evidence must retain commit time, not late publication time"
    );
    assert!(
        !health.check(Instant::now()),
        "a pre-fault commit cannot prove recovery when finally published"
    );

    let recovery = check_health(&engine);
    tokio::pin!(recovery);
    tokio::select! {
        result = &mut recovery => panic!("late publication bypassed the new recovery forward: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("idle recovery must reach real probe admission");
        } => {}
    }
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    assert_eq!(recovery.await, [true]);
    engine.settle().await;
    assert_eq!(health.snapshot().last_business_success, Some(published));
    let released = engine.released();
    assert_eq!(released.len(), 2);
    assert!(released
        .iter()
        .any(|(rid, count)| rid == "computed-before-release-stall" && *count == 1));
    assert!(released
        .iter()
        .any(|(rid, count)| rid != "computed-before-release-stall" && *count == 2));
    for capacity in admission_on_every_rank(&engine).await {
        assert_eq!(capacity.free_slots, capacity.total_slots);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_completed_result_delivery_delay_is_not_new_business_progress() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let delivery = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_return_gate: Some(delivery.clone()),
            held_forward_rank: Some(0),
            held_probe_admission_rank: Some(0),
            ..Default::default()
        },
    )
    .await;
    let _release_delivery = ReleaseStoreGate(delivery.clone());
    let forward = engine.ranks[0].launch_gate.as_ref().unwrap().clone();
    forward.open();
    let business = engine
        .client
        .generate(request("computed-before-result-delivery", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !delivery.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the device must complete before result delivery is held");
    let computed_before_delivery = Instant::now();
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);

    // Only the old result may advance; any new recovery computation waits.
    *forward.open.lock().unwrap() = false;
    forward.entered.store(false, Ordering::Release);
    delivery.open();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the delayed business result must retain its compute evidence");
    assert!(
        published <= computed_before_delivery,
        "result delivery must preserve the actual device completion time"
    );
    assert!(
        !health.check(Instant::now()),
        "the old computation cannot clear a fault observed during delivery"
    );
    let recovery = check_health(&engine);
    tokio::pin!(recovery);
    tokio::select! {
        result = &mut recovery => panic!("old result bypassed a new recovery probe: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !engine.ranks[0].probe_admission_reached.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("recovery must reach a new local probe admission");
        } => {}
    }
    engine.ranks[0]
        .probe_admission_gate
        .as_ref()
        .unwrap()
        .open();
    tokio::select! {
        result = &mut recovery => panic!("recovery answered before new computation: {result:?}"),
        () = async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !forward.entered.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }).await.expect("the new probe must reach ordinary local execution");
        } => {}
    }
    assert_eq!(health.snapshot().last_business_success, Some(published));
    forward.open();
    assert_eq!(recovery.await, [true]);
    admission_on_every_rank(&engine).await;
    assert_eq!(health.snapshot().last_business_success, Some(published));
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_scheduler_relock_delay_is_not_new_business_progress() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let completion = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_gate: Some(completion.clone()),
            ..Default::default()
        },
    )
    .await;
    let business = engine
        .client
        .generate(request("computed-before-scheduler-relock", 4, budget(1)))
        .await
        .unwrap();
    let entered = tokio::time::timeout(Duration::from_secs(3), async {
        while !completion.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    if entered.is_err() {
        completion.open();
    }
    entered.expect("business must enter completion with the scheduler unlocked");

    let scheduler = engine.ranks[0].scheduler.lock().unwrap().clone().unwrap();
    let (locked_tx, locked_rx) = tokio::sync::oneshot::channel();
    let (unlock_tx, unlock_rx) = std::sync::mpsc::channel::<()>();
    let holder = thread::spawn(move || {
        let _scheduler = scheduler.lock();
        let _ = locked_tx.send(());
        // A dropped sender also releases the lock if a test assertion fails.
        let _ = unlock_rx.recv();
    });
    let locked = tokio::time::timeout(Duration::from_secs(3), locked_rx).await;
    if !matches!(locked, Ok(Ok(()))) {
        completion.open();
    }
    locked
        .expect("the concurrent scheduler holder must acquire its lock")
        .expect("the concurrent scheduler holder must remain alive");
    completion.open();
    tokio::time::timeout(Duration::from_secs(3), async {
        while *engine.ranks[0].commits.lock().unwrap() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the data plane must finish while the scheduler lock remains held");
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    let fault_observed_before_relock = Instant::now();

    unlock_tx.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(tokens(&collect(business).await), [1000]);
    admission_on_every_rank(&engine).await;
    let published = health
        .snapshot()
        .last_business_success
        .expect("the valid business commit must be recorded");
    assert!(
        published <= fault_observed_before_relock,
        "scheduler lock reacquisition must preserve the earlier completion time"
    );
    assert!(
        !health.check(Instant::now()),
        "a pre-fault completion cannot recover health after scheduler lock delay"
    );
    assert_eq!(
        engine.released(),
        [("computed-before-scheduler-relock".to_owned(), 1)]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_health_on_each_role_executes_a_local_forward() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let health = Arc::new(Health::new(Duration::from_secs(5), Instant::now()));
        let setup = Setup {
            health: vec![health.clone()],
            pd: (role != Role::Plain).then(|| Pd {
                role,
                wire: Default::default(),
            }),
            ..Default::default()
        };
        let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
        admission_on_every_rank(&engine).await;
        assert_eq!(check_health(&engine).await, [true]);
        assert!(health.snapshot().last_business_success.is_none());
        assert!(
            !engine.ranks[0].plans.lock().unwrap().is_empty(),
            "idle health must prove local {role:?} computation"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_frontend_wakes_before_a_short_health_deadline() {
    let health = Arc::new(Health::new(Duration::from_millis(4), Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health],
            ..Default::default()
        },
    )
    .await;
    admission_on_every_rank(&engine).await;
    let waits = engine.ranks[0].frontend_waits.lock().unwrap();
    assert!(waits
        .iter()
        .flatten()
        .any(|wait| *wait == Duration::from_millis(2)));
    assert!(waits
        .iter()
        .flatten()
        .all(|wait| *wait <= Duration::from_millis(2)));
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_transfer_waits_do_not_require_a_local_business_commit() {
    check_remote_waits(Layout::Single).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_transfer_waits_use_owner_load_and_follower_local_counts() {
    check_remote_waits(Layout::Tp(2)).await;
}

async fn check_remote_waits(layout: Layout) {
    for role in [Role::Prefill, Role::Decode] {
        let timeout = Duration::from_millis(100);
        let (mut setup, wire) = remote_wait_setup(role, timeout);
        wire.lock().unwrap().prefill_ranks = layout.sizes().1;
        setup.health = (0..layout.sizes().0)
            .map(|_| Arc::new(Health::new(timeout, Instant::now())))
            .collect();
        let members = setup.health.clone();
        let health = &members[0];
        let engine = start_ranks_with(layout, 1, Tiers::DeviceOnly, setup).await;
        let stream = engine
            .client
            .generate(disaggregated("waiting-for-peer", 1, 6, 4))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let waiting = match role {
                    Role::Prefill => health.snapshot().last_business_success.is_some(),
                    Role::Decode => wire
                        .lock()
                        .unwrap()
                        .rooms
                        .get(&1)
                        .is_some_and(|room| room.preallocated.is_some()),
                    Role::Plain => unreachable!(),
                };
                if waiting {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        tokio::time::sleep(timeout).await;
        admission_on_every_rank(&engine).await;
        for member in &members {
            assert!(member.snapshot().no_progress_since.is_none());
        }
        let before = health.snapshot().last_business_success;
        let plans = engine.ranks[0].plans.lock().unwrap().len();
        assert_eq!(check_health(&engine).await, [true]);
        assert!(
            engine.ranks[0].plans.lock().unwrap().len() > plans,
            "remote-only wait must still permit a local probe"
        );
        assert_eq!(health.snapshot().last_business_success, before);
        assert_eq!(
            wire.lock().unwrap().rooms.len(),
            1,
            "local health must not create another PD room"
        );
        drop(stream);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn grammar_compilation_wait_permits_real_health_probes_in_each_role() {
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let timeout = Duration::from_millis(300);
        let health = Arc::new(Health::new(timeout, Instant::now()));
        let compiling = Gate::closed();
        let wire = Arc::new(Mutex::new(Wire {
            prefill_ranks: 1,
            ..Default::default()
        }));
        let engine = start_ranks_with(
            Layout::Single,
            1,
            Tiers::DeviceOnly,
            Setup {
                grammar: true,
                compile_gate: Some(compiling.clone()),
                health: vec![health.clone()],
                pd: (role != Role::Plain).then(|| Pd {
                    role,
                    wire: wire.clone(),
                }),
                deferred_allocation: role == Role::Prefill,
                ..Default::default()
            },
        )
        .await;
        let _release_compiler = ReleaseStoreGate(compiling.clone());
        let mut constrained = if role == Role::Plain {
            request("still-compiling", 4, budget(6))
        } else {
            disaggregated("still-compiling", 1, 4, 6)
        };
        constrained.sampling_params.regex = Some("a(b|x)".to_owned());
        let stream = engine.client.generate(constrained).await.unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !compiling.entered.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the business request must reach asynchronous compilation");
        tokio::time::sleep(timeout + Duration::from_millis(20)).await;
        admission_on_every_rank(&engine).await;
        for _ in 0..2 {
            let plans = engine.ranks[0].plans.lock().unwrap().len();
            assert_eq!(check_health(&engine).await, [true], "{role:?}");
            assert!(
                engine.ranks[0].plans.lock().unwrap().len() > plans,
                "{role:?}: compilation must permit a real local GPU probe"
            );
            assert!(!*compiling.open.lock().unwrap());
            let snapshot = health.snapshot();
            assert!(snapshot.no_progress_since.is_none(), "{role:?}");
            assert!(snapshot.last_business_success.is_none(), "{role:?}");
        }
        assert!(engine
            .released()
            .iter()
            .all(|(rid, _)| rid != "still-compiling"));
        drop(stream);
        compiling.open();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_ready_grammar_starts_a_new_local_business_budget() {
    let timeout = Duration::from_millis(300);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let compiling = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            grammar: true,
            compile_gate: Some(compiling.clone()),
            health: vec![health.clone()],
            l3_held_queries: true,
            ..Default::default()
        },
    )
    .await;
    let _release_compiler = ReleaseStoreGate(compiling.clone());
    let mut constrained = request("ready-after-compilation", 65, budget(6));
    constrained.sampling_params.regex = Some("a(b|x)".to_owned());
    let stream = engine.client.generate(constrained).await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !compiling.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the business request must reach asynchronous compilation");
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    admission_on_every_rank(&engine).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert!(health.snapshot().last_business_success.is_none());
    let ready_at = Instant::now();
    compiling.open();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the compiled request must reach ordinary local cache admission");
    admission_on_every_rank(&engine).await;
    let since = health.snapshot().no_progress_since.unwrap();
    assert!(
        since >= ready_at,
        "compilation wait must not consume the local budget"
    );
    assert!(health.snapshot().last_business_success.is_none());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    engine.ranks[0].storage_gate.open();
    assert_eq!(tokens(&collect(stream).await), [0, 1, 8]);
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn health_queries_finish_while_a_popped_forward_is_blocked() {
    let timeout = Duration::from_millis(100);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let gate = Gate::closed();
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            health: vec![health.clone()],
            completion_gate: Some(gate.clone()),
            ..Default::default()
        },
    )
    .await;
    let _release_on_panic = ReleaseStoreGate(gate.clone());
    let stream = engine
        .client
        .generate(request("blocked", 4, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    assert!(health.snapshot().no_progress_since.is_some());
    tokio::time::sleep(timeout).await;
    assert_eq!(check_health(&engine).await, [false]);
    // A result tagged before this lifecycle transition cannot renew
    // the new generation, even though the same request still exists.
    health.begin_maintenance();
    health.mark_serving(Instant::now());
    gate.open();
    assert_eq!(tokens(&collect(stream).await), [1000]);
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_none());
    assert_eq!(
        tokens(&run(&engine.client, request("recovered", 3, budget(1))).await),
        [1000]
    );
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn queued_health_expires_despite_new_arrivals_and_live_rounds() {
    let timeout = Duration::from_millis(100);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            health: vec![health.clone()],
            l3_held_queries: true,
            ..Default::default()
        },
    )
    .await;
    let first = engine
        .client
        .generate(request("waiting", 65, budget(1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    let since = health.snapshot().no_progress_since.unwrap();
    let second = engine
        .client
        .generate(request("also-waiting", 65, budget(1)))
        .await
        .unwrap();
    admission_on_every_rank(&engine).await;
    tokio::time::sleep(timeout).await;
    admission_on_every_rank(&engine).await;
    let snapshot = health.snapshot();
    assert_eq!(snapshot.no_progress_since, Some(since));
    assert!(snapshot.last_loop_progress >= since + timeout);
    assert!(snapshot.last_business_success.is_none());
    assert_eq!(check_health(&engine).await, [false]);
    engine.ranks[0].storage_gate.open();
    assert_eq!(tokens(&collect(first).await), [1000]);
    assert_eq!(tokens(&collect(second).await), [1000]);
}

#[tokio::test(flavor = "multi_thread")]
async fn health_management_noops_preserve_the_original_busy_deadline() {
    let timeout = Duration::from_secs(1);
    for layout in [Layout::Single, Layout::Tp(2)] {
        for coordinated in [false, true] {
            let engine = start_ranks_with(
                layout,
                1,
                Tiers::L3,
                Setup {
                    health_timeout: Some(timeout),
                    l3_held_queries: true,
                    replica_memory_transitions: coordinated,
                    discard_memory_rank: Some(layout.sizes().0 - 1),
                    weight_load_refused: Some(|_| true),
                    ..Default::default()
                },
            )
            .await;
            let business = engine
                .client
                .generate(request("held-during-management", 65, budget(1)))
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(3), async {
                while engine.storage_queries() == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("business must wait on the held storage query");
            admission_on_every_rank(&engine).await;
            let before: Vec<_> = engine
                .ranks
                .iter()
                .map(|rank| rank.health.as_ref().unwrap().snapshot())
                .collect();
            let deadline = before
                .iter()
                .map(|snapshot| snapshot.no_progress_since.unwrap() + timeout)
                .max()
                .unwrap();
            let mut cases = vec![
                (
                    "already resumed",
                    resume(),
                    ("ResumeSchedulerReqOutput", true),
                ),
                (
                    "invalid pause",
                    pause("invalid"),
                    ("PauseSchedulerReqOutput", false),
                ),
                (
                    "reload without an id",
                    ControlRequest::ReloadForward(ReloadForwardReqInput {
                        rid: None,
                        http_worker_ipc: None,
                        mode: "wait".to_owned(),
                        modules: None,
                        id: None,
                        timeout_s: None,
                    }),
                    ("ReloadForwardReqOutput", false),
                ),
                (
                    "empty release",
                    memory_request(true, Some(&[]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ),
                (
                    "empty resume",
                    memory_request(false, None, None),
                    ("ResumeMemoryOccupationReqOutput", true),
                ),
                (
                    "resume unreleased weights",
                    memory_request(false, Some(&["weights"]), None),
                    ("ResumeMemoryOccupationReqOutput", false),
                ),
                (
                    "unknown memory region",
                    memory_request(true, Some(&["invalid"]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ),
                (
                    "refused weight preflight",
                    disk_load(),
                    ("UpdateWeightFromDiskReqOutput", false),
                ),
            ];
            if coordinated {
                cases.push((
                    "refused memory preflight",
                    memory_request(true, Some(&["weights"]), None),
                    ("ReleaseMemoryOccupationReqOutput", false),
                ));
            }
            for expired in [false, true] {
                if expired {
                    tokio::time::sleep_until((deadline + Duration::from_millis(20)).into()).await;
                    assert_eq!(check_health(&engine).await, [false]);
                }
                for (case, request, expected) in &cases {
                    assert_eq!(
                        control(&engine, request.clone()).await,
                        [*expected],
                        "{layout:?}, coordinated={coordinated}, {case}, expired={expired}"
                    );
                    admission_on_every_rank(&engine).await;
                    for (rank, (member, original)) in engine.ranks.iter().zip(&before).enumerate() {
                        let current = member.health.as_ref().unwrap().snapshot();
                        assert_eq!(
                            current.epoch, original.epoch,
                            "{layout:?}, coordinated={coordinated}, {case}, expired={expired}, rank={rank}: no transition occurred"
                        );
                        assert_eq!(
                            current.no_progress_since, original.no_progress_since,
                            "{layout:?}, coordinated={coordinated}, {case}, expired={expired}, rank={rank}: management cannot renew busy work"
                        );
                        assert!(current.last_business_success.is_none());
                        assert!(member.device_ops.lock().unwrap().is_empty());
                    }
                    if expired {
                        assert_eq!(check_health(&engine).await, [false]);
                    }
                }
            }
            for rank in &engine.ranks {
                rank.storage_gate.open();
            }
            assert_eq!(tokens(&collect(business).await), [1000]);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn health_progress_belongs_to_the_dp_rank_that_served_the_request() {
    let health: Vec<_> = (0..2)
        .map(|_| Arc::new(Health::new(Duration::from_secs(5), Instant::now())))
        .collect();
    let engine = start_ranks_with(
        Layout::Dp(2),
        1,
        Tiers::DeviceOnly,
        Setup {
            health: health.clone(),
            ..Default::default()
        },
    )
    .await;
    let chunks = run(&engine.client, routed_prompt("local", &[3, 4], Some(0))).await;
    assert!(!tokens(&chunks).is_empty());
    admission_on_every_rank(&engine).await;
    assert!(health[0].snapshot().last_business_success.is_some());
    assert!(health[1].snapshot().last_business_success.is_none());
    assert!(engine.idle_forwards(1) > 0);
    control(&engine, pause("keep")).await;
    assert_eq!(check_health(&engine).await, [false; 2]);
    control(&engine, resume()).await;
    admission_on_every_rank(&engine).await;
    for h in &health {
        let state = h.snapshot();
        assert_eq!(state.lifecycle, HealthLifecycle::Serving);
        assert!(state.last_business_success.is_none());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_stream_sync_error_marks_the_replica_fatal() {
    let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    let health = Arc::new(Health::new(Duration::from_secs(3), Instant::now()));
    setup.health = vec![health.clone()];
    let (mut listeners, addresses) = mesh_listeners(1);
    let mut device = fake_device(Layout::Single, 0, &setup);
    device.fail_idle_sync = true;
    let runtime = tokio::runtime::Handle::current();
    let on_receive = first_check(Some((health.clone(), runtime)));
    let result = tokio::task::spawn_blocking(move || {
        let spec = RankSpec {
            rank: 0,
            layout: Layout::Single,
            tiers: Tiers::DeviceOnly,
            config: loop_config(0, false, &setup),
            setup,
            mesh_listener: listeners.pop().unwrap(),
            addresses,
            scheduler_observer: None,
            kv_events_progress: None,
        };
        run_rank(
            spec,
            device,
            None,
            || FirstCheckFrontend {
                inner: ScriptedFrontend {
                    input: None,
                    script: vec![Vec::new(); 2].into(),
                    react: no_reaction,
                    reacted: Vec::new(),
                    replies: Arc::default(),
                    finished: Arc::default(),
                    outputs: Arc::default(),
                },
                skip_receives: 0,
                on_receive,
            },
            &AtomicBool::new(false),
        )
    })
    .await
    .unwrap();
    assert!(
        matches!(result, Err(LoopError::DataPlane(DataPlaneError(message)))
        if message == "injected idle stream error")
    );
    assert_eq!(health.snapshot().lifecycle, HealthLifecycle::Fatal);
    assert!(!health.check_forward().await);
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_without_dp_rounds_preserves_world_metadata_width() {
    for layout in [
        Layout::Tp(2),
        Layout::Pp(2),
        Layout::Dp(2),
        Layout::TpDp { tp: 2, dp: 2 },
    ] {
        let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        setup.independent_dp = true;
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        let (world, members, replicas) = layout.sizes();
        for replica in 0..replicas {
            let first = replica * members;
            assert!(
                engine.ranks[first]
                    .health
                    .as_ref()
                    .unwrap()
                    .check_forward()
                    .await
            );
            for (rank, member) in engine.ranks.iter().enumerate().skip(first).take(members) {
                assert_eq!(
                    *member.idle_metadata_widths.lock().unwrap(),
                    Some([world; 3]),
                    "{layout:?}, global rank {rank}"
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_on_peer_never_launches_idle_work_on_fatal_rank() {
    let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_millis(500));
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    engine.ranks[1].health.as_ref().unwrap().mark_fatal();
    assert!(
        !engine.ranks[0]
            .health
            .as_ref()
            .unwrap()
            .check_forward()
            .await
    );
    admission_on_every_rank(&engine).await;
    for rank in 0..2 {
        assert_eq!(engine.idle_forwards(rank), 0, "rank {rank}");
        assert_eq!(
            engine.ranks[rank]
                .idle_synchronizations
                .load(Ordering::Relaxed),
            0
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_includes_all_dp_tensor_and_pipeline_members() {
    for layout in [
        Layout::Single,
        Layout::Dp(2),
        Layout::TpDp { tp: 2, dp: 2 },
        Layout::Pp(2),
    ] {
        let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        let (_, members, replicas) = layout.sizes();
        for replica in 0..replicas {
            let owner = replica * members;
            assert!(
                engine.ranks[owner]
                    .health
                    .as_ref()
                    .unwrap()
                    .check_forward()
                    .await
            );
            admission_on_every_rank(&engine).await;
            for (rank, member) in engine.ranks.iter().enumerate() {
                assert_eq!(
                    engine.idle_forwards(rank),
                    replica + 1,
                    "{layout:?}, rank {rank}"
                );
                assert_eq!(
                    member.idle_liveness_graphs.load(Ordering::Relaxed),
                    replica + 1
                );
                assert_eq!(
                    member.idle_synchronizations.load(Ordering::Relaxed),
                    usize::from(rank / members <= replica),
                    "{layout:?}, rank {rank}"
                );
                assert!(engine.released_on(rank).is_empty());
                assert!(member
                    .plans
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|(_, rows, _)| rows.is_empty()));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_syncs_ordinary_padding_when_a_dp_peer_has_real_tokens() {
    let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    setup.held_forward_rank = Some(1);
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    {
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.entry(10).or_default();
        room.sent = Some(1000);
        room.sent_by.push(0);
    }
    let mut request = disaggregated("real-decode", 10, 6, 32);
    request.data_parallel_rank = Some(1);
    let stream = engine.client.generate(request).await.unwrap();
    let gate = engine.ranks[1].launch_gate.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("DP 1 must start its real decode");
    let mut check = Box::pin(engine.ranks[0].health.as_ref().unwrap().check_forward());
    tokio::select! {
        biased;
        result = &mut check => panic!("idle rank answered before synchronization: {result}"),
        () = std::future::ready(()) => {}
    }
    gate.open();
    assert!(check.await);
    assert_eq!(tokens(&collect(stream).await).len(), 32);
    assert_eq!(
        engine.ranks[0]
            .idle_synchronizations
            .load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        engine.ranks[1]
            .idle_synchronizations
            .load(Ordering::Relaxed),
        0
    );
    assert_eq!(
        engine.ranks[0].idle_liveness_graphs.load(Ordering::Relaxed),
        0
    );
    assert!(engine.released_on(0).is_empty());
}

/// Route a real decode to one DP, with its bootstrap token ready on the wire.
fn ready_dp_decode(
    wire: &Mutex<Wire>,
    rid: &str,
    room_id: u64,
    dp_rank: i64,
    max_new_tokens: i64,
) -> TokenizedGenerateReqInput {
    let mut wire = wire.lock().unwrap();
    let room = wire.rooms.entry(room_id).or_default();
    room.sent = Some(1000);
    room.sent_by.push(0);
    let mut request = disaggregated(rid, room_id, 6, max_new_tokens);
    request.data_parallel_rank = Some(dp_rank);
    request
}

#[tokio::test(flavor = "multi_thread")]
async fn stale_idle_decode_syncs_padding_during_sustained_dp_peer_business() {
    let timeout = Duration::from_millis(750);
    let (setup, wire) = remote_wait_setup(Role::Decode, timeout);
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    let busy = &engine.ranks[0];
    let idle = &engine.ranks[1];
    let busy_health = busy.health.as_ref().unwrap();
    let idle_health = idle.health.as_ref().unwrap();

    let seed = ready_dp_decode(&wire, "seed-idle-rank", 21, 1, 3);
    assert_eq!(tokens(&run(&engine.client, seed).await).len(), 3);
    admission_on_every_rank(&engine).await;
    let seed_commit = idle_health.snapshot().last_business_success.unwrap();

    let request = ready_dp_decode(&wire, "sustained-decode", 22, 0, 3072);
    let _stream = engine.client.generate(request).await.unwrap();
    // Observe actual commits spanning two health windows. Elapsed wall time
    // alone would also pass if the busy rank had stalled.
    let before_probe = tokio::time::timeout(Duration::from_secs(10), async {
        let mut first_commit = None;
        loop {
            if let Some(commit) = busy_health.snapshot().last_business_success {
                let first = *first_commit.get_or_insert(commit);
                if commit.duration_since(first) >= timeout * 2 {
                    break commit;
                }
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("DP 0 must keep committing real decode tokens");
    assert!(before_probe.duration_since(seed_commit) >= timeout * 2);
    assert!(busy_health.snapshot().no_progress_since.is_some());
    assert!(idle_health.snapshot().no_progress_since.is_none());
    assert!(!idle_health.check(Instant::now()));
    assert!(engine.idle_forwards(1) > 1);
    let padding_before = engine.idle_forwards(1);

    assert_eq!(check_health(&engine).await, [true, true]);
    admission_on_every_rank(&engine).await;
    assert!(busy_health.snapshot().last_business_success.unwrap() > before_probe);
    assert_eq!(
        idle_health.snapshot().last_business_success,
        Some(seed_commit)
    );
    assert!(engine.idle_forwards(1) > padding_before);
    assert_eq!(idle.idle_synchronizations.load(Ordering::Relaxed), 1);
    assert_eq!(busy.idle_synchronizations.load(Ordering::Relaxed), 0);
    for member in &engine.ranks {
        assert_eq!(member.idle_liveness_graphs.load(Ordering::Relaxed), 0);
    }
    assert!(engine.client.abort("sustained-decode").await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn fresh_idle_decode_peer_joins_all_idle_liveness_without_syncing() {
    let (setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(5));
    let engine = start_ranks_with(Layout::Dp(2), 0, Tiers::DeviceOnly, setup).await;
    let seed = ready_dp_decode(&wire, "recent-business", 23, 0, 3);
    assert_eq!(tokens(&run(&engine.client, seed).await).len(), 3);
    admission_on_every_rank(&engine).await;

    let fresh = &engine.ranks[0];
    let checking = &engine.ranks[1];
    let fresh_health = fresh.health.as_ref().unwrap();
    let checking_health = checking.health.as_ref().unwrap();
    let evidence = fresh_health.snapshot();
    assert!(evidence.last_business_success.is_some());
    assert!(evidence.no_progress_since.is_none());
    assert!(fresh_health.check(Instant::now()));
    assert!(checking_health.snapshot().last_business_success.is_none());
    let idle_before = [engine.idle_forwards(0), engine.idle_forwards(1)];

    // Both transports receive the check. DP 0 can answer from its real
    // commit. DP 1 alone owns the synchronized probe in the shared round.
    assert_eq!(check_health(&engine).await, [true, true]);
    admission_on_every_rank(&engine).await;
    for (rank, rounds) in idle_before.into_iter().enumerate() {
        assert_eq!(engine.idle_forwards(rank), rounds + 1);
        assert_eq!(
            engine.ranks[rank]
                .idle_liveness_graphs
                .load(Ordering::Relaxed),
            1
        );
    }
    assert_eq!(fresh.idle_synchronizations.load(Ordering::Relaxed), 0);
    assert_eq!(checking.idle_synchronizations.load(Ordering::Relaxed), 1);
    let after = fresh_health.snapshot();
    assert_eq!(after.last_business_success, evidence.last_business_success);
    assert_eq!(after.no_progress_since, evidence.no_progress_since);
    assert_eq!(after.epoch, evidence.epoch);
    assert_eq!(after.lifecycle, evidence.lifecycle);
    assert!(checking_health.snapshot().last_business_success.is_none());
}

/// Keep every physical request row in a remote-only PD wait.
async fn fill_remote_wait_rows(engine: &Engine, role: Role) -> Vec<RequestStream> {
    let capacity = admission_on_every_rank(engine).await[0].total_slots;
    let mut streams = Vec::new();
    for room in 0..capacity {
        streams.push(
            engine
                .client
                .generate(disaggregated(&format!("waiting-{room}"), room as u64, 6, 4))
                .await
                .unwrap(),
        );
    }
    let scheduler = engine.ranks[0].scheduler.lock().unwrap().clone().unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            admission_on_every_rank(engine).await;
            if let Some(scheduler) = scheduler.try_lock_for(Duration::from_millis(100)) {
                let sizes = scheduler.sizes();
                let waiting = match role {
                    Role::Decode => sizes.remote_prefilling,
                    Role::Prefill => sizes.running,
                    Role::Plain => unreachable!(),
                };
                if waiting == capacity as usize
                    && sizes.allocated_request_slots == waiting
                    && engine.ranks[0]
                        .health
                        .as_ref()
                        .unwrap()
                        .snapshot()
                        .no_progress_since
                        .is_none()
                {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("all request rows must be waiting on the other PD role");
    streams
}

fn remote_wait_setup(role: Role, timeout: Duration) -> (Setup, Arc<Mutex<Wire>>) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Default::default()
    }));
    (
        Setup {
            health_timeout: Some(timeout),
            pd: Some(Pd {
                role,
                wire: wire.clone(),
            }),
            deferred_allocation: role == Role::Prefill,
            ..Default::default()
        },
        wire,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_prefill_and_duplicate_arrivals_cannot_bypass_or_starve_a_probe() {
    let timeout = Duration::from_secs(3);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.deferred_allocation = false;
    let health = Arc::new(Health::new(timeout, Instant::now()));
    setup.health = vec![health.clone()];
    // Polling occurs after admission and before the round's idle observation.
    // The request cannot run locally until its peer grants the destination.
    let runtime = tokio::runtime::Handle::current();
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    wire.lock().unwrap().rooms.entry(1).or_default().on_poll = Some(Box::new(move || {
        let _ = tx.send(runtime.block_on(start_idle_check(health)));
    }));
    // Keep both duplicate and new remote-only requests arriving.
    let script = (0..12)
        .map(|i| vec![remote_request(1), remote_request(i + 2)])
        .collect();
    let ranks = run_scripted(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        setup,
        vec![script],
        no_reaction,
    );
    assert_eq!(ranks[0].outcome, Ok(()));
    assert!(rx.try_recv().unwrap().await);
    assert_eq!(ranks[0].forwards, 1, "only the local probe can run");
    assert_eq!(ranks[0].released.len(), 1);
    assert_ne!(ranks[0].released[0].0, "remote-1");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_of_compiling_requests_cannot_starve_a_compute_probe() {
    for role in [Role::Plain, Role::Prefill] {
        let timeout = Duration::from_secs(3);
        let health = Arc::new(Health::new(timeout, Instant::now()));
        let compiling = Gate::closed();
        let _release = ReleaseStoreGate(compiling.clone());
        let mut setup = if role == Role::Prefill {
            remote_wait_setup(role, timeout).0
        } else {
            Setup::default()
        };
        setup.health = vec![health.clone()];
        setup.grammar = true;
        setup.compile_gate = Some(compiling.clone());
        let device = fake_device(Layout::Single, 0, &setup);
        let plans = device.plans.clone();
        let script = (0..12)
            .map(|i| {
                let rid = format!("compiling-{i}");
                let mut input = if role == Role::Plain {
                    request(&rid, 4, budget(6))
                } else {
                    disaggregated(&rid, i, 4, 6)
                };
                input.sampling_params.regex = Some("a(b|x)".to_owned());
                vec![EngineRequest::Add(Box::new(input))]
            })
            .collect();
        let mut check = first_check(Some((health.clone(), tokio::runtime::Handle::current())));
        let mut round = 0;
        let on_receive = Box::new(move || {
            check();
            round += 1;
            if round == 10 {
                assert!(health.snapshot().no_progress_since.is_none());
                assert!(health.snapshot().last_business_success.is_none());
                let rows = plans
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(_, rids, _)| rids.len())
                    .sum::<usize>();
                assert_eq!(rows, if role == Role::Plain { 2 } else { 1 }, "{role:?}");
                compiling.open();
            }
        });
        run_check_script(setup, device, script, 0, on_receive);
    }
}

// Submit the check in the same round as the first input. Count tokens at
// release so reusing a live data-plane key cannot look like two clean releases.
async fn checked_releases(role: Role, script: Script) -> Vec<(String, i32)> {
    let timeout = Duration::from_secs(3);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let mut setup = if role == Role::Prefill {
        remote_wait_setup(role, timeout).0
    } else {
        Setup::default()
    };
    setup.health = vec![health.clone()];
    let device = fake_device(Layout::Single, 0, &setup);
    let released = device.released.clone();
    let runtime = tokio::runtime::Handle::current();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut first = Some((tx, health));
    let on_receive = Box::new(move || {
        if let Some((tx, health)) = first.take() {
            let _ = tx.send(runtime.block_on(start_idle_check(health)));
        }
    });
    run_check_script(setup, device, script, 0, on_receive);
    assert!(rx.await.unwrap().await, "{role:?} probe failed");
    let rows = released.lock().unwrap().clone();
    rows
}

// Observe a fresh engine's first key instead of treating a prefix as private.
async fn first_probe_release(role: Role) -> (String, i32) {
    let mut rows = checked_releases(role, (0..12).map(|_| Vec::new()).collect()).await;
    assert_eq!(rows.len(), 1);
    rows.pop().unwrap()
}

async fn check_rejected_rid(role: Role) {
    let (rid, tokens) = first_probe_release(role).await;
    let mut invalid = if role == Role::Plain {
        request(&rid, 1, budget(1))
    } else {
        disaggregated(&rid, 1, 1, 1)
    };
    // Empty IDs reach the scheduler after device admission. Output state is
    // already gone when the probe starts, but the device releases at the tail.
    invalid.input_ids = Some(Vec::new());
    let mut script: Script = (0..12).map(|_| Vec::new()).collect();
    script[0].push(EngineRequest::Add(Box::new(invalid)));
    let rows = checked_releases(role, script).await;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], (rid.clone(), 0));
    assert_ne!(rows[1].0, rid);
    assert_eq!(rows[1].1, tokens);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_avoids_rid_pending_release() {
    check_rejected_rid(Role::Prefill).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_plain_avoids_rid_pending_release() {
    check_rejected_rid(Role::Plain).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_of_remote_waiter_across_tp() {
    let (rid, _) = first_probe_release(Role::Prefill).await;
    let timeout = Duration::from_secs(3);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.deferred_allocation = false;
    setup.health = (0..2)
        .map(|_| Arc::new(Health::new(timeout, Instant::now())))
        .collect();
    let health = setup.health[0].clone();
    let runtime = tokio::runtime::Handle::current();
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    wire.lock().unwrap().prefill_ranks = 2;
    wire.lock().unwrap().rooms.entry(1).or_default().on_poll = Some(Box::new(move || {
        let _ = tx.send(runtime.block_on(start_idle_check(health)));
    }));
    let mut script: Script = (0..12).map(|_| Vec::new()).collect();
    script[0].push(EngineRequest::Add(Box::new(disaggregated(&rid, 1, 6, 4))));
    let ranks = run_scripted(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        setup,
        vec![script],
        no_reaction,
    );
    for rank in &ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.forwards, 1);
        assert_eq!(rank.released.len(), 1);
        assert_ne!(rank.released[0].0, rid);
    }
    assert_eq!(ranks[0].released, ranks[1].released);
    assert!(rx.try_recv().unwrap().await);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_reserved_on_just_one_tp_rank() {
    let (rid, _) = first_probe_release(Role::Plain).await;
    // A pending abort may have expired on one member before the other.
    for depth in 0..=2 {
        for rank in 0..2 {
            let engine = start_ranks_with(
                Layout::Tp(2),
                depth,
                Tiers::DeviceOnly,
                Setup {
                    pending_abort: Some((rank, rid.clone())),
                    ..health_setup()
                },
            )
            .await;
            assert_eq!(check_health(&engine).await, [true]);
            let released = engine.released();
            assert_eq!(released.len(), 1);
            assert_ne!(released[0].0, rid);
            assert_eq!(released, engine.released_on(1));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_avoids_rid_with_pending_client_abort() {
    let (rid, tokens) = first_probe_release(Role::Plain).await;
    let mut reserved = vec![rid.clone()];
    // Repeat with both the original and first fallback keys occupied.
    for _ in 0..2 {
        let mut script: Script = (0..24).map(|_| Vec::new()).collect();
        script[0].push(EngineRequest::Abort(reserved.clone()));
        // The matching business request arrives after the probe has retired.
        script[12].push(EngineRequest::Add(Box::new(request(&rid, 1, budget(7)))));
        let rows = checked_releases(Role::Plain, script).await;
        assert_eq!(rows.len(), 2);
        assert!(!reserved.contains(&rows[0].0));
        assert_eq!(rows[0].1, tokens);
        assert_eq!(
            rows[1],
            (rid.clone(), 1),
            "abort must apply on the first commit"
        );
        reserved.push(rows[0].0.clone());
    }
}

// A client Abort can overtake Add while a private probe owns the same key.
// Plain is still decoding on the next poll. Both roles also reserve the key
// after output release until the replica confirms retirement.
async fn check_abort_during_probe(role: Role, abort_round: usize) {
    let (rid, tokens) = first_probe_release(role).await;
    let timeout = Duration::from_secs(3);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let mut setup = if role == Role::Prefill {
        let (setup, wire) = remote_wait_setup(role, timeout);
        wire.lock()
            .unwrap()
            .rooms
            .entry(12)
            .or_default()
            .preallocated = Some(1);
        setup
    } else {
        Setup::default()
    };
    setup.health = vec![health.clone()];
    let device = fake_device(Layout::Single, 0, &setup);
    let released = device.released.clone();
    let mut script: Script = (0..36).map(|_| Vec::new()).collect();
    script[abort_round].push(EngineRequest::Abort(vec![rid.clone()]));
    let business = if role == Role::Plain {
        request(&rid, 1, budget(7))
    } else {
        disaggregated(&rid, 12, 6, 7)
    };
    script[12].push(EngineRequest::Add(Box::new(business)));
    let runtime = tokio::runtime::Handle::current();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut round = 0;
    let on_receive = Box::new(move || {
        if round == 24 {
            let snapshot = health.snapshot();
            assert!(snapshot.no_progress_since.is_none());
            assert!(
                snapshot.last_business_success.is_none(),
                "{role:?}, abort round {abort_round}"
            );
        }
        if round == 0 || round == 24 {
            // A cancelled business request must not bypass the second probe.
            tx.send(runtime.block_on(start_idle_check(health.clone())))
                .unwrap();
        }
        round += 1;
    });
    run_check_script(setup, device, script, 0, on_receive);
    for _ in 0..2 {
        assert!(rx.try_recv().unwrap().await);
    }
    let rows = released.lock().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], (rid.clone(), tokens));
    assert_eq!(rows[1], (rid, 1), "abort must apply on the first commit");
    assert_eq!(rows[2].1, tokens);
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_plain_preserves_client_abort_during_probe() {
    for round in [1, 2] {
        check_abort_during_probe(Role::Plain, round).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_prefill_preserves_client_abort_during_probe() {
    check_abort_during_probe(Role::Prefill, 1).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn forward_health_refused_add_consumes_client_abort_during_probe() {
    let (rid, tokens) = first_probe_release(Role::Plain).await;
    // The Add is refused while the key is reserved. Cancellations on
    // either side of that refusal must not leak to a later submission.
    for (abort_round, abort_first) in [(1, true), (1, false), (2, false)] {
        let mut script: Script = (0..24).map(|_| Vec::new()).collect();
        let abort = EngineRequest::Abort(vec![rid.clone(), rid.clone()]);
        let add = EngineRequest::Add(Box::new(request(&rid, 1, budget(3))));
        script[1].push(add);
        if abort_first {
            script[1].insert(0, abort);
        } else {
            script[abort_round].push(abort);
        }
        script[12].push(EngineRequest::Add(Box::new(request(&rid, 1, budget(5)))));
        let rows = checked_releases(Role::Plain, script).await;
        assert_eq!(
            rows,
            [(rid.clone(), tokens), (rid.clone(), 5)],
            "abort round {abort_round}, abort first {abort_first}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn compute_probe_yields_to_admitted_work_but_not_rejected_arrivals() {
    for role in [Role::Plain, Role::Prefill] {
        for valid in [false, true] {
            let timeout = Duration::from_secs(3);
            let health = Arc::new(Health::new(timeout, Instant::now()));
            let mut setup = if role == Role::Prefill {
                remote_wait_setup(role, timeout).0
            } else {
                Setup::default()
            };
            setup.health = vec![health.clone()];
            let device = fake_device(Layout::Single, 0, &setup);
            let plans = device.plans.clone();
            // An invalid Add arrives on every poll. Only the valid variant
            // also submits runnable work in the round that gets the check.
            let mut script: Script = (0..12)
                .map(|i| {
                    let rid = format!("invalid-{i}");
                    // Missing IDs fail ingress. An empty list reaches the
                    // scheduler and rejects the whole submission, so exercise
                    // that path separately from the valid business batch.
                    let mut invalid = if role == Role::Plain {
                        request(&rid, 1, budget(1))
                    } else {
                        disaggregated(&rid, 100 + i, 1, 1)
                    };
                    invalid.input_ids = (!valid && i % 2 == 0).then(Vec::new);
                    vec![EngineRequest::Add(Box::new(invalid))]
                })
                .collect();
            if valid {
                script[0].push(if role == Role::Plain {
                    add("business", 1, 8, 3)
                } else {
                    remote_request(1)
                });
            }
            let runtime = tokio::runtime::Handle::current();
            let (tx, rx) = tokio::sync::oneshot::channel();
            let mut first = Some((tx, health));
            let on_receive = Box::new(move || {
                if let Some((tx, health)) = first.take() {
                    let _ = tx.send(runtime.block_on(start_idle_check(health)));
                }
            });
            run_check_script(setup, device, script, 0, on_receive);
            assert!(rx.await.unwrap().await, "{role:?}, valid={valid}");
            let plans = plans.lock().unwrap();
            let rows: Vec<_> = plans.iter().flat_map(|(_, rids, _)| rids).collect();
            assert!(!rows.is_empty(), "no forward for {role:?}, valid={valid}");
            if valid {
                assert!(
                    rows.iter()
                        .all(|rid| matches!(rid.as_str(), "business" | "remote-1")),
                    "{role:?}: {rows:?}"
                );
            } else {
                assert_eq!(rows.len(), if role == Role::Plain { 2 } else { 1 });
                assert!(rows.iter().all(|rid| !rid.starts_with("invalid-")));
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_remote_arrivals_cannot_starve_an_idle_probe() {
    // Query both at the first arrival and mid-stream, after preceding
    // bootstrap events have had a chance to affect the business clock.
    for skip_receives in [0, 3] {
        check_during_remote_arrivals(skip_receives);
    }
}

fn check_during_remote_arrivals(skip_receives: usize) {
    let timeout = Duration::from_secs(2);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let script = (0..8).map(|room| vec![remote_request(room)]).collect();
    let on_receive = first_check(Some((health.clone(), tokio::runtime::Handle::current())));
    run_decode_check(health, timeout, script, skip_receives, on_receive);
}

fn remote_request(room: u64) -> EngineRequest {
    EngineRequest::Add(Box::new(disaggregated(
        &format!("remote-{room}"),
        room,
        6,
        4,
    )))
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_retry_cannot_recover_while_waiting_for_a_row() {
    let timeout = Duration::from_secs(1);
    let health = Arc::new(Health::new(timeout, Instant::now()));
    let runtime = tokio::runtime::Handle::current();
    // Eight rows stay in remote prefill. Bootstrap one more request after
    // all eight have landed, then claim a retry before its first local plan.
    let mut script: Script = (0..16).map(|_| Vec::new()).collect();
    script[0] = (0..8).map(remote_request).collect();
    script[10] = vec![remote_request(8)];
    let owner = health.clone();
    let mut retry = Box::pin(async move { owner.check_forward().await });
    let mut round = 0;
    let checked = Arc::new(AtomicBool::new(false));
    let observed = checked.clone();
    let local = health.clone();
    let on_receive = Box::new(move || {
        runtime.block_on(async {
            match round {
                0 => {
                    assert!(local.snapshot().no_progress_since.is_none());
                    // Hold the loop at the claim boundary. Only the idle
                    // probe expires, never the control heartbeat.
                    let first = local.check_forward();
                    tokio::pin!(first);
                    loop {
                        tokio::select! {
                            result = &mut first => { assert!(!result); break; }
                            () = tokio::time::sleep(timeout / 4) => local.heartbeat(Instant::now()),
                        }
                    }
                    tokio::select! {
                        biased;
                        result = &mut retry => panic!("retry bypassed scheduling: {result}"),
                        () = std::future::ready(()) => {}
                    }
                }
                2 => {
                    assert!(local.snapshot().no_progress_since.is_some());
                    assert!(local.snapshot().last_business_success.is_none());
                    tokio::select! {
                        biased;
                        result = &mut retry => assert!(!result, "idle retry hid a blocked row"),
                        () = std::future::ready(()) => panic!("retry did not retire"),
                    }
                    assert!(!local.check_forward().await);
                    observed.store(true, Ordering::Relaxed);
                }
                _ => {}
            }
        });
        round += 1;
    });
    run_decode_check(health, timeout, script, 11, on_receive);
    assert!(checked.load(Ordering::Relaxed));
}

fn run_decode_check(
    health: Arc<Health>,
    timeout: Duration,
    script: Script,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
) {
    let (mut setup, _) = remote_wait_setup(Role::Decode, timeout);
    setup.health = vec![health];
    let device = fake_device(Layout::Single, 0, &setup);
    let idle = device.idle_forwards.clone();
    run_check_script(setup, device, script, skip_receives, on_receive);
    assert_eq!(*idle.lock().unwrap(), 1);
}

fn run_check_script(
    setup: Setup,
    device: FakeDevice,
    script: Script,
    skip_receives: usize,
    on_receive: Box<dyn FnMut() + Send>,
) {
    let (mut listeners, addresses) = mesh_listeners(1);
    let frontend = FirstCheckFrontend {
        inner: ScriptedFrontend {
            input: None,
            script: script.into(),
            react: no_reaction,
            reacted: Vec::new(),
            replies: Arc::default(),
            finished: Arc::default(),
            outputs: Arc::default(),
        },
        skip_receives,
        on_receive,
    };
    let spec = RankSpec {
        rank: 0,
        layout: Layout::Single,
        tiers: Tiers::DeviceOnly,
        config: loop_config(0, false, &setup),
        setup,
        mesh_listener: listeners.pop().unwrap(),
        addresses,
        scheduler_observer: None,
        kv_events_progress: None,
    };
    thread::spawn(move || {
        run_rank(spec, device, None, || frontend, &AtomicBool::new(false)).unwrap()
    })
    .join()
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_with_all_rows_remote_prefilling() {
    let (setup, _) = remote_wait_setup(Role::Decode, Duration::from_secs(1));
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Decode).await;
    assert_eq!(check_health(&engine).await, [true]);
    assert_eq!(engine.idle_forwards(0), 1);
    assert!(engine.released().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_cannot_recover_a_drained_business_stall() {
    let timeout = Duration::from_millis(400);
    let (setup, wire) = remote_wait_setup(Role::Decode, timeout);
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Decode).await;
    let _blocked = engine
        .client
        .generate(disaggregated("waiting-for-row", 99, 6, 4))
        .await
        .unwrap();
    let health = engine.ranks[0].health.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while health.snapshot().no_progress_since.is_none() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    assert!(engine.client.abort("waiting-for-row").await.unwrap());
    assert!(engine.client.abort("waiting-1").await.unwrap());
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.released().len() < 2 || health.snapshot().no_progress_since.is_some() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(check_health(&engine).await, [false]);
    assert_eq!(engine.idle_forwards(0), 0);
    {
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.get_mut(&0).unwrap();
        room.sent = Some(1000);
        room.sent_by.push(0);
    }
    tokio::time::timeout(Duration::from_secs(3), async {
        while health.snapshot().last_business_success.is_none() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("the real D row must commit");
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn queued_prefill_probe_leaves_remote_wait_business_budget_idle() {
    let timeout = Duration::from_secs(1);
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, timeout);
    setup.held_probe_admission_rank = Some(0);
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Prefill).await;
    let health = engine.ranks[0].health.as_ref().unwrap();
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    let check = tokio::spawn({
        let health = health.clone();
        async move { health.check_forward().await }
    });
    let gate = engine.ranks[0].probe_admission_gate.as_ref().unwrap();
    tokio::time::timeout(timeout, async {
        while !gate.entered.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("P must admit a real compute probe");
    gate.open();
    admission_on_every_rank(&engine).await;
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().no_progress_since.is_none());
    assert!(!check.is_finished());
    wire.lock().unwrap().rooms.get_mut(&0).unwrap().preallocated = Some(1);
    assert!(check.await.unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_liveness_after_slow_owner_handshake() {
    // Delay just one owner past the mesh operation timeout. Both its TP
    // follower and the other DP owner must wait for registration.
    for layout in [Layout::Tp(2), Layout::TpDp { tp: 2, dp: 2 }] {
        let (mut setup, _) = remote_wait_setup(Role::Decode, Duration::from_millis(500));
        setup.owner_handshake_delay = Duration::from_millis(1100);
        let engine = start_ranks_with(layout, 0, Tiers::DeviceOnly, setup).await;
        assert_eq!(check_health(&engine).await, vec![true; layout.sizes().2]);
        for rank in &engine.ranks {
            assert_eq!(rank.idle_synchronizations.load(Ordering::Relaxed), 1);
        }
    }
}

#[test]
fn decode_liveness_after_peer_pause() {
    let timeout = Duration::from_millis(500);
    let (mut setup, _) = remote_wait_setup(Role::Decode, timeout);
    let local = Arc::new(Health::new(timeout, Instant::now()));
    let peer = Arc::new(Health::new(timeout, Instant::now()));
    setup.health = vec![local.clone(), peer.clone()];
    let (_keep_open, input) = std::sync::mpsc::channel();
    let (tx, peer_input) = std::sync::mpsc::channel();
    let rt = tokio::runtime::Runtime::new().unwrap();
    run_scripted_live(
        Layout::Dp(2),
        0,
        Tiers::DeviceOnly,
        setup,
        vec![vec![], vec![]],
        no_reaction,
        LiveRun {
            inputs: vec![input, peer_input],
            drive: |_: &[LiveObservation], stop: &AtomicBool| {
                let transition = |request, expected| {
                    let (ack, received) = std::sync::mpsc::channel();
                    tx.send((vec![EngineRequest::Control(Box::new(request))], ack))
                        .unwrap();
                    received.recv_timeout(Duration::from_secs(5)).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while peer.snapshot().lifecycle != expected {
                        assert!(Instant::now() < deadline);
                        thread::sleep(Duration::from_millis(1));
                    }
                };
                transition(pause("keep"), HealthLifecycle::Maintenance);
                assert!(!rt.block_on(peer.check_forward()));
                let during = rt.block_on(local.check_forward());
                thread::sleep(timeout + Duration::from_millis(50));
                transition(resume(), HealthLifecycle::Serving);
                assert!(
                    rt.block_on(local.check_forward()),
                    "healthy peer stayed faulted"
                );
                assert!(rt.block_on(peer.check_forward()));
                assert!(during);
                stop.store(true, Ordering::Relaxed);
            },
        },
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn draft_health_padding_neither_trips_nor_clears_decode_faults() {
    for depth in 0..=2 {
        let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        setup.row_flags = Some(|rid, _| match rid {
            "invalid" | "invalid-again" | "invalid-between" => 2,
            "padding-nan" | "padding-after-fault" => 3,
            "recovered" => 0,
            _ => 1,
        });
        let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
        for (room, rid, healthy) in [
            (1, "invalid", true),
            (2, "padding-nan", true),
            (3, "invalid-again", true),
            (4, "nan-1", true),
            (5, "nan-2", true),
            (6, "invalid-between", true),
            (7, "nan-3", false),
            (8, "padding-after-fault", false),
            (9, "recovered", true),
        ] {
            let chunks = run(&engine.client, ready_dp_decode(&wire, rid, room, 0, 3)).await;
            let reason = if rid == "recovered" {
                "length"
            } else {
                "abort"
            };
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some(reason)
            );
            assert_eq!(
                check_health(&engine).await,
                [healthy],
                "depth {depth}, {rid}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reliability_decode_repeated_nan_batches_need_real_recovery() {
    for depth in 0..=2 {
        let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
        setup.row_flags = Some(|rid, _| i32::from(rid.starts_with("nan-")));
        let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
        for room in 1..=3 {
            let rid = format!("nan-{room}");
            let chunks = run(&engine.client, ready_dp_decode(&wire, &rid, room, 0, 3)).await;
            assert_eq!(
                chunks.last().unwrap().finish_reason.as_deref(),
                Some("abort")
            );
            assert_eq!(
                check_health(&engine).await,
                [room < 3],
                "depth {depth}, failure {room}"
            );
        }
        assert_eq!(check_health(&engine).await, [false]);
        control(&engine, pause("wait")).await;
        control(&engine, resume()).await;
        assert_eq!(check_health(&engine).await, [false]);
        let ok = run(&engine.client, ready_dp_decode(&wire, "recovered", 4, 0, 3)).await;
        assert_eq!(ok.last().unwrap().finish_reason.as_deref(), Some("length"));
        assert_eq!(check_health(&engine).await, [true]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reliability_private_probes_do_not_report_business_load() {
    for role in [Role::Plain, Role::Prefill] {
        let loads = Arc::new(Mutex::new(Vec::<Load>::new()));
        let mut setup = health_setup();
        setup.observed_loads = Some(loads.clone());
        if role == Role::Prefill {
            setup.pd = remote_wait_setup(role, Duration::from_secs(2)).0.pd;
        }
        let engine = start_ranks_with(Layout::Single, 2, Tiers::DeviceOnly, setup).await;
        assert_eq!(check_health(&engine).await, [true]);
        admission_on_every_rank(&engine).await;
        let seen = loads.lock().unwrap().clone();
        assert!(!seen.is_empty());
        for load in seen {
            assert_eq!(
                (
                    load.num_running,
                    load.num_waiting,
                    load.num_resident_tokens,
                    load.num_waiting_uncached_tokens
                ),
                (0, 0, 0, 0),
                "{role:?} {load:?}"
            );
        }
        if role == Role::Plain {
            run(&engine.client, request("real", 8, budget(5))).await;
            assert!(loads
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.num_running == 1 && l.num_resident_tokens >= 8));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reliability_idle_checks_do_not_consume_eplb_windows() {
    fn short(size: usize, rank: usize) -> EplbConfig {
        EplbConfig {
            window_size: 2,
            rebalance_num_iterations: 100,
            ..eplb_config(size, rank)
        }
    }
    for role in [Role::Plain, Role::Prefill, Role::Decode] {
        let mut setup = health_setup();
        if role != Role::Plain {
            setup.pd = remote_wait_setup(role, Duration::from_secs(2)).0.pd;
        }
        setup.eplb = Some(short);
        let engine = start_ranks_with(Layout::Dp(2), 1, Tiers::DeviceOnly, setup).await;
        for _ in 0..6 {
            assert_eq!(check_health(&engine).await, [true, true], "{role:?}");
        }
        let applied = || {
            engine
                .ranks
                .iter()
                .filter(|r| {
                    r.device_ops
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|op| op == "apply expert chunk")
                })
                .count()
        };
        assert_eq!(
            applied(),
            0,
            "probe-only traffic triggered placement changes on {role:?}"
        );
        if role != Role::Plain {
            continue;
        }
        run(
            &engine.client,
            TokenizedGenerateReqInput {
                data_parallel_rank: Some(0),
                ..request("business-ep", 8, budget(9))
            },
        )
        .await;
        tokio::time::timeout(Duration::from_secs(5), wait_until(|| applied() == 2))
            .await
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reliability_decode_success_resets_the_numerical_streak_per_dp() {
    let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    setup.row_flags = Some(|rid, _| i32::from(rid.starts_with("nan-")));
    let engine = start_ranks_with(Layout::Dp(2), 1, Tiers::DeviceOnly, setup).await;
    for (room, rid, dp) in [
        (1, "nan-1", 0),
        (2, "nan-2", 0),
        (3, "ok", 0),
        (4, "nan-4", 0),
        (5, "nan-5", 0),
        (6, "peer", 1),
        (7, "nan-7", 0),
        (8, "peer-again", 1),
        (9, "restored", 0),
    ] {
        let chunks = run(&engine.client, ready_dp_decode(&wire, rid, room, dp, 3)).await;
        let reason = if rid.starts_with("nan-") {
            "abort"
        } else {
            "length"
        };
        assert_eq!(
            chunks.last().unwrap().finish_reason.as_deref(),
            Some(reason)
        );
        let health = check_health(&engine).await;
        assert_eq!(
            health.iter().filter(|&&ok| !ok).count(),
            usize::from(matches!(room, 7 | 8)),
            "{rid}: {health:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn external_encoder_wait_keeps_plain_idle_until_embeddings_land() {
    let timeout = Duration::from_millis(300);
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            health_timeout: Some(timeout),
            epd_receive_enabled: true,
            l3_held_queries: true,
            epd_hold_until_staged: Some(2),
            ..Setup::default()
        },
    )
    .await;
    let rank = &engine.ranks[0];
    let health = rank.health.as_ref().unwrap();
    let first = engine.client.generate(epd_request("img-0")).await.unwrap();
    admission_on_every_rank(&engine).await;
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    for _ in 0..2 {
        let plans = rank.plans.lock().unwrap().len();
        assert_eq!(check_health(&engine).await, [true]);
        assert!(rank.plans.lock().unwrap().len() > plans);
        assert!(health.snapshot().no_progress_since.is_none());
        assert!(health.snapshot().last_business_success.is_none());
        assert!(rank.epd_admitted.lock().unwrap().is_empty());
    }
    // A local text request waiting for capacity must still time out even
    // while another request waits solely for the encoder.
    let text = engine
        .client
        .generate(request("text", 65, budget(3)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while engine.storage_queries() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("text must reach local admission");
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().no_progress_since.is_some());
    tokio::time::sleep(timeout + Duration::from_millis(20)).await;
    assert_eq!(check_health(&engine).await, [false]);
    rank.storage_gate.open();
    assert_eq!(tokens(&collect(text).await), [1000, 1001, 1002]);
    let second = engine.client.generate(epd_request("img-1")).await.unwrap();
    for stream in [first, second] {
        assert_eq!(tokens(&collect(stream).await), [1000, 1001, 1002]);
    }
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    assert_eq!(check_health(&engine).await, [true]);
}

#[tokio::test(flavor = "multi_thread")]
async fn failed_probe_retirement_preserves_later_business_recovery() {
    for role in [Role::Plain, Role::Prefill] {
        for depth in 0..=2 {
            let (mut setup, wire) = remote_wait_setup(role, Duration::from_secs(3));
            let business = if role == Role::Prefill {
                wire.lock()
                    .unwrap()
                    .rooms
                    .entry(1)
                    .or_default()
                    .preallocated = Some(1);
                disaggregated("business", 1, 6, 4)
            } else {
                setup.pd = None;
                request("business", 6, budget(4))
            };
            setup.row_flags = Some(|rid, _| i32::from(rid != "business"));
            setup.held_replay_retirement_rank = Some(0);
            let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
            let rank = &engine.ranks[0];
            let health = rank.health.as_ref().unwrap();
            let check = start_idle_check(health.clone()).await;
            tokio::time::timeout(Duration::from_secs(2), async {
                while engine.released_on(0).is_empty() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("the failed probe must reach release");
            assert!(!tokens(&run(&engine.client, business).await).is_empty());
            admission_on_every_rank(&engine).await;
            assert!(health.snapshot().last_business_success.is_some());
            let joined = start_idle_check(health.clone()).await;
            rank.replay_retirement_gate.as_ref().unwrap().open();
            assert!(!check.await);
            assert!(!joined.await);
            let plans = rank.plans.lock().unwrap().len();
            assert_eq!(
                check_health(&engine).await,
                [true],
                "{role:?} depth {depth}"
            );
            assert_eq!(rank.plans.lock().unwrap().len(), plans);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_numerical_streak_survives_pause_without_valid_business() {
    let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(2));
    setup.row_flags = Some(|rid, _| i32::from(rid.starts_with("nan-")));
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    for room in 1..=3 {
        let rid = format!("nan-{room}");
        let chunks = run(&engine.client, ready_dp_decode(&wire, &rid, room, 0, 3)).await;
        assert_eq!(
            chunks.last().unwrap().finish_reason.as_deref(),
            Some("abort")
        );
        if room == 2 {
            control(&engine, pause("wait")).await;
            control(&engine, resume()).await;
        }
        assert_eq!(check_health(&engine).await, [room < 3], "failure {room}");
    }
    for _ in 0..2 {
        control(&engine, pause("wait")).await;
        control(&engine, resume()).await;
        assert_eq!(check_health(&engine).await, [false]);
    }
    let ok = run(&engine.client, ready_dp_decode(&wire, "recovered", 4, 0, 3)).await;
    assert_eq!(ok.last().unwrap().finish_reason.as_deref(), Some("length"));
    control(&engine, pause("wait")).await;
    control(&engine, resume()).await;
    assert_eq!(check_health(&engine).await, [true]);
}

/// Admit a D request before the pause, then deliver its KV only once draining.
async fn decode_during_wait_pause(engine: &Engine, wire: &Arc<Mutex<Wire>>, rid: &str) {
    let stream = engine
        .client
        .generate(disaggregated(rid, 3, 6, 3))
        .await
        .unwrap();
    wait_for_room(wire, 3, |room| room.preallocated.is_some()).await;
    let health = engine.ranks[0].health.as_ref().unwrap();
    let release = async {
        wait_until(|| health.snapshot().lifecycle == HealthLifecycle::Maintenance).await;
        assert_eq!(check_health(engine).await, [false]);
        let mut wire = wire.lock().unwrap();
        let room = wire.rooms.get_mut(&3).unwrap();
        room.sent = Some(1000);
        room.sent_by.push(0);
    };
    let (paused, (), chunks) =
        tokio::join!(control(engine, pause("wait")), release, collect(stream));
    assert_eq!(paused, [("PauseSchedulerReqOutput", true)]);
    let reason = if rid.starts_with("nan-") {
        "abort"
    } else {
        "length"
    };
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some(reason)
    );
    assert_eq!(
        control(engine, resume()).await,
        [("ResumeSchedulerReqOutput", true)]
    );
    assert!(health.snapshot().last_business_success.is_none());
}

async fn decode_after_two_nans(depth: usize) -> (Engine, Arc<Mutex<Wire>>) {
    let (mut setup, wire) = remote_wait_setup(Role::Decode, Duration::from_secs(3));
    setup.row_flags = Some(|rid, _| i32::from(rid.starts_with("nan-")));
    let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
    for room in 1..=2 {
        let rid = format!("nan-{room}");
        let chunks = run(&engine.client, ready_dp_decode(&wire, &rid, room, 0, 3)).await;
        assert_eq!(
            chunks.last().unwrap().finish_reason.as_deref(),
            Some("abort")
        );
    }
    assert_eq!(check_health(&engine).await, [true]);
    (engine, wire)
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_drain_success_breaks_partial_nan_streak() {
    for depth in 0..=2 {
        let (engine, wire) = decode_after_two_nans(depth).await;
        decode_during_wait_pause(&engine, &wire, "valid").await;
        for room in 4..=6 {
            let rid = format!("nan-{room}");
            run(&engine.client, ready_dp_decode(&wire, &rid, room, 0, 3)).await;
            assert_eq!(
                check_health(&engine).await,
                [room < 6],
                "depth {depth}, {rid}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_drain_nan_latches_until_serving_success() {
    for depth in 0..=2 {
        let (engine, wire) = decode_after_two_nans(depth).await;
        decode_during_wait_pause(&engine, &wire, "nan-3").await;
        for _ in 0..2 {
            assert_eq!(check_health(&engine).await, [false], "depth {depth}");
            control(&engine, pause("wait")).await;
            control(&engine, resume()).await;
        }
        assert_eq!(check_health(&engine).await, [false]);
        run(&engine.client, ready_dp_decode(&wire, "recovered", 4, 0, 3)).await;
        assert_eq!(check_health(&engine).await, [true]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn follower_rejection_preserves_business_before_retirement() {
    check_prefill_recovery(true).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn short_probe_chunks_preserve_business_before_retirement() {
    check_prefill_recovery(false).await;
}

async fn check_prefill_recovery(reject_on_follower: bool) {
    let (mut setup, wire) = remote_wait_setup(Role::Prefill, Duration::from_secs(3));
    if reject_on_follower {
        setup.small_cache_rank = Some(1);
        setup.query_shard_size = Some(128);
        setup.max_scheduled_tokens = Some(128);
    } else {
        setup.query_shard_size = Some(32);
        setup.max_scheduled_tokens = Some(16);
    }
    setup.held_replay_retirement_rank = Some(1);
    wire.lock()
        .unwrap()
        .rooms
        .entry(1)
        .or_default()
        .preallocated = Some(1);
    let engine = start_ranks_with(Layout::Tp(2), 1, Tiers::DeviceOnly, setup).await;
    let health = engine.ranks[0].health.as_ref().unwrap();
    let original = start_idle_check(health.clone()).await;
    tokio::time::timeout(
        Duration::from_secs(2),
        wait_until(|| !engine.released_on(0).is_empty()),
    )
    .await
    .unwrap();
    let lengths = engine.ranks[0].prefill_lengths.lock().unwrap().clone();
    if reject_on_follower {
        assert!(lengths.is_empty());
    } else {
        assert_eq!(lengths.iter().map(|row| row.1).sum::<i32>(), 32);
        assert!(lengths.iter().all(|row| row.1 < 32));
    }
    let chunks = run(&engine.client, disaggregated("business", 1, 6, 4)).await;
    assert!(!tokens(&chunks).is_empty());
    admission_on_every_rank(&engine).await;
    assert!(health.snapshot().last_business_success.is_some());
    let joined = start_idle_check(health.clone()).await;
    engine.ranks[1]
        .replay_retirement_gate
        .as_ref()
        .unwrap()
        .open();
    assert!(!original.await);
    assert!(!joined.await);
    for _ in 0..3 {
        assert_eq!(check_health(&engine).await, [true]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn plain_probe_ignores_only_already_finished_rows() {
    for depth in 1..=2 {
        // The fake device generates 1000 and 1001 for the two required steps.
        let setup = Setup {
            row_flags: Some(|_, token| i32::from(token >= 1002)),
            ..health_setup()
        };
        let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
        let result = check_health(&engine).await;
        assert!(engine.released()[0].1 > 2);
        assert_eq!(result, [true], "depth {depth}");
        let setup = Setup {
            row_flags: Some(|_, token| i32::from(token == 1001)),
            ..health_setup()
        };
        let engine = start_ranks_with(Layout::Single, depth, Tiers::DeviceOnly, setup).await;
        assert_eq!(check_health(&engine).await, [false]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_wait_keeps_the_original_busy_deadline() {
    let timeout = Duration::from_secs(1);
    let (setup, _) = remote_wait_setup(Role::Decode, timeout);
    let engine = start_ranks_with(Layout::Single, 1, Tiers::DeviceOnly, setup).await;
    let _streams = fill_remote_wait_rows(&engine, Role::Decode).await;
    let _blocked = engine
        .client
        .generate(disaggregated("blocked", 99, 6, 4))
        .await
        .unwrap();
    let health = engine.ranks[0].health.as_ref().unwrap();
    tokio::time::timeout(
        timeout,
        wait_until(|| health.snapshot().no_progress_since.is_some()),
    )
    .await
    .unwrap();
    let start = health.snapshot().no_progress_since.unwrap();
    for _ in 0..2 {
        let (paused, resumed) = tokio::join!(control(&engine, pause("wait")), async {
            tokio::time::timeout(
                timeout,
                wait_until(|| health.snapshot().lifecycle == HealthLifecycle::Maintenance),
            )
            .await
            .unwrap();
            control(&engine, resume()).await
        });
        assert_eq!(paused, [("PauseSchedulerReqOutput", false)]);
        assert_eq!(resumed, [("ResumeSchedulerReqOutput", true)]);
        assert_eq!(health.snapshot().no_progress_since, Some(start));
    }
    tokio::time::sleep_until((start + timeout).into()).await;
    assert_eq!(check_health(&engine).await, [false]);
}

#[test]
fn cancelled_wait_counts_inflight_decode_without_granting_recovery() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for depth in 1..=2 {
        for (prior, late) in [(2, "nan-late"), (2, "valid"), (3, "valid")] {
            let timeout = Duration::from_secs(5);
            let (mut setup, wire) = remote_wait_setup(Role::Decode, timeout);
            let health = Arc::new(Health::new(timeout, Instant::now()));
            setup.health = vec![health.clone()];
            setup.row_flags = Some(|rid, _| i32::from(rid.starts_with("nan-")));
            setup.held_forward_rank = Some(0);
            let (tx, input) = std::sync::mpsc::channel();
            let ranks = run_scripted_live(
                Layout::Single,
                depth,
                Tiers::DeviceOnly,
                setup,
                vec![vec![]],
                no_reaction,
                LiveRun {
                    inputs: vec![input],
                    drive: |ranks: &[LiveObservation], stop: &AtomicBool| {
                        let rank = &ranks[0];
                        let gate = rank.launch_gate.as_ref().unwrap();
                        let _release = ReleaseStoreGate(gate.clone());
                        gate.open();
                        let enqueue = |request| {
                            let (ack, delivered) = std::sync::mpsc::channel();
                            tx.send((vec![request], ack)).unwrap();
                            delivered
                        };
                        let wait = |ready: &dyn Fn() -> bool| {
                            let deadline = Instant::now() + timeout;
                            while !ready() {
                                assert!(Instant::now() < deadline);
                                thread::sleep(Duration::from_millis(1));
                            }
                        };
                        let issue = |id: u64, rid: &str| {
                            let request = ready_dp_decode(&wire, rid, id, 0, 2);
                            enqueue(EngineRequest::Add(Box::new(request)))
                                .recv_timeout(timeout)
                                .unwrap();
                            wait(&|| {
                                rank.released
                                    .lock()
                                    .unwrap()
                                    .iter()
                                    .any(|(row, _)| row == rid)
                            });
                        };
                        for i in 1..=prior {
                            issue(i, &format!("nan-{i}"));
                        }
                        *gate.open.lock().unwrap() = false;
                        gate.entered.store(false, Ordering::Release);
                        enqueue(EngineRequest::Add(Box::new(disaggregated(late, 10, 6, 2))))
                            .recv_timeout(timeout)
                            .unwrap();
                        wait(&|| {
                            wire.lock()
                                .unwrap()
                                .rooms
                                .get(&10)
                                .is_some_and(|r| r.preallocated.is_some())
                        });
                        enqueue(EngineRequest::Control(Box::new(pause("wait"))))
                            .recv_timeout(timeout)
                            .unwrap();
                        wait(&|| health.snapshot().lifecycle == HealthLifecycle::Maintenance);
                        {
                            let mut wire = wire.lock().unwrap();
                            let room = wire.rooms.get_mut(&10).unwrap();
                            room.sent = Some(1000);
                            room.sent_by.push(0);
                        }
                        // Resume after dispatch and before the first commit.
                        wait(&|| gate.entered.load(Ordering::Acquire));
                        let delivered = enqueue(EngineRequest::Control(Box::new(resume())));
                        gate.open();
                        delivered.recv_timeout(timeout).unwrap();
                        wait(&|| {
                            rank.released
                                .lock()
                                .unwrap()
                                .iter()
                                .any(|(row, _)| row == late)
                                && health.snapshot().no_progress_since.is_none()
                        });
                        assert!(health.snapshot().last_business_success.is_none());
                        if prior == 2 && late == "valid" {
                            issue(11, "nan-after");
                        }
                        for _ in 0..3 {
                            assert_eq!(
                                runtime.block_on(health.check_forward()),
                                prior == 2 && late == "valid",
                                "depth {depth}, prior {prior}, late {late}"
                            );
                        }
                        issue(12, "new-valid");
                        wait(&|| health.snapshot().last_business_success.is_some());
                        assert!(runtime.block_on(health.check_forward()));
                        stop.store(true, Ordering::Relaxed);
                    },
                },
            );
            assert!(ranks[0].outcome.is_ok());
            assert_eq!(
                outcome(ranks.into_iter().next().unwrap().replies),
                [
                    ("PauseSchedulerReqOutput", false),
                    ("ResumeSchedulerReqOutput", true)
                ]
            );
        }
    }
}
