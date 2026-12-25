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

#[tokio::test(flavor = "multi_thread")]
async fn host_prefixes_survive_kv_pause_but_not_opted_in_weight_sleep() {
    for (enabled, snapshot) in [(false, false), (true, false), (false, true), (true, true)] {
        let engine = start_ranks_with(
            Layout::Tp(2),
            1,
            Tiers::HostL2,
            Setup {
                replica_memory_transitions: true,
                release_host_cache_on_sleep: enabled,
                release_snapshot_on_sleep: snapshot,
                cache_ack_polls: Some(|rank| 3 * rank),
                ..Setup::default()
            },
        )
        .await;
        let warm = run(&engine.client, request("warm", 65, budget(2))).await;
        assert_eq!(warm.last().unwrap().cached_tokens, 0);
        for (rid, full_sleep) in [("pause", false), ("sleep", true)] {
            let mut tags = vec!["kv_cache"];
            if full_sleep {
                tags.push("weights");
            }
            for &tag in &tags {
                let replies = control(&engine, memory_request(true, Some(&[tag]), None)).await;
                assert_eq!(replies, [("ReleaseMemoryOccupationReqOutput", true)]);
            }
            for &tag in tags.iter().rev() {
                let replies = control(&engine, memory_request(false, Some(&[tag]), None)).await;
                assert_eq!(replies, [("ResumeMemoryOccupationReqOutput", true)]);
            }
            let next = run(&engine.client, request(rid, 65, budget(2))).await;
            let expected = if enabled && full_sleep { 0 } else { 64 };
            assert_eq!(
                next.last().unwrap().cached_tokens,
                expected,
                "{rid} l2={enabled} snapshot={snapshot}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn host_sleep_times_out_a_stalled_write_back_and_can_retry() {
    for (l2, snapshot) in [(true, false), (false, true), (true, true)] {
        let engine = start_ranks_with(
            Layout::Tp(2),
            1,
            Tiers::HostL2,
            Setup {
                replica_memory_transitions: true,
                release_host_cache_on_sleep: l2,
                release_snapshot_on_sleep: snapshot,
                held_cache_acks: true,
                local_clear_drain_timeout: Some(Duration::from_millis(100)),
                ..Setup::default()
            },
        )
        .await;
        run(&engine.client, request("warm", 65, budget(2))).await;
        // The request has retired. Only the second rank's Host store is held.
        engine.ranks[0].ack_gate.open();
        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.cache_ops(CacheOpKind::WriteBack) == 0
                || engine.ranks[0].acknowledged.lock().unwrap().is_empty()
                || engine.released_on(1).is_empty()
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the Host store did not start");
        let replies = tokio::time::timeout(
            Duration::from_secs(3),
            engine
                .client
                .control(memory_request(true, None, Some("stalled"))),
        )
        .await
        .expect("missing Host acknowledgment blocked release")
        .unwrap();
        assert!(
            matches!(&replies[..], [ControlOutput::ReleaseMemoryOccupation(reply)]
            if !reply.success && reply.message.contains("Host cache did not drain"))
        );
        assert!(engine.ranks[1].acknowledged.lock().unwrap().is_empty());
        for rank in &engine.ranks {
            assert!(rank.device_ops.lock().unwrap().is_empty());
        }
        engine.ranks[1].ack_gate.open();
        let probe = run(&engine.client, request("probe", 65, budget(2))).await;
        assert_eq!(probe.last().unwrap().cached_tokens, 64);
        assert_eq!(
            control(&engine, memory_request(true, None, Some("retry"))).await,
            [("ReleaseMemoryOccupationReqOutput", true)]
        );
        assert_eq!(
            control(&engine, memory_request(false, None, Some("wake"))).await,
            [("ResumeMemoryOccupationReqOutput", true)]
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_backed_up_arena_keeps_its_prefix_after_independent_kv_wake() {
    for backup_device_kv in [false, true] {
        let engine = start_ranks_with(
            Layout::Tp(2),
            1,
            Tiers::DeviceOnly,
            Setup {
                replica_memory_transitions: true,
                ascend_graph: true,
                backup_device_kv,
                ..Setup::default()
            },
        )
        .await;
        let warm = run(&engine.client, request("warm", 65, budget(2))).await;
        assert_eq!(warm.last().unwrap().cached_tokens, 0);
        for (release, tag) in [
            (true, "acl_graph"),
            (false, "kv_cache"),
            (false, "acl_graph"),
        ] {
            let result = control(&engine, memory_request(release, Some(&[tag]), None)).await;
            assert!(result.iter().all(|(_, ok)| *ok), "{result:?}");
        }
        let next = run(&engine.client, request("reuse", 65, budget(2))).await;
        assert_eq!(
            next.last().unwrap().cached_tokens,
            if backup_device_kv { 64 } else { 0 }
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_load_preserves_l3_publication_until_the_same_version_retry() {
    async fn publication(engine: &Engine, wait: bool) -> GetSharedPrefixPublicationReqOutput {
        let request =
            ControlRequest::GetSharedPrefixPublication(GetSharedPrefixPublicationReqInput {
                rid: None,
                http_worker_ipc: None,
                query_id: "publication".to_owned(),
                input_ids: (1..=65).collect(),
                max_prefix_tokens: 64,
            });
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let replies = engine.client.control(request.clone()).await.unwrap();
                let [ControlOutput::GetSharedPrefixPublication(reply)] = replies.as_slice() else {
                    panic!("one publication reply");
                };
                assert!(reply.success, "{}", reply.message);
                if !wait || reply.status == "published" {
                    return reply.clone();
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the publication reply did not arrive")
    }
    let snapshot = |reply: &GetSharedPrefixPublicationReqOutput| {
        (
            reply.status.clone(),
            reply.confirmed_prefix_tokens,
            reply.cache_epoch,
            reply.storage_namespace.clone(),
        )
    };

    let store = Arc::new(StorageProbe::default());
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            weight_load_refused: Some(|rank| rank == 1),
            ..Setup::default()
        },
    )
    .await;
    assert_eq!(
        tokens(&run(&engine.client, request("warm", 65, budget(2))).await),
        [1000, 1001]
    );
    let before = publication(&engine, true).await;
    let old_namespace = ts_l3::keys::key_prefix("serving", "v1", "");
    assert_eq!(before.storage_namespace, old_namespace);
    assert!(before.cache_epoch > 0);
    assert_eq!(before.confirmed_prefix_tokens, 64);
    let old_keys = store.memory.keys();
    assert!(!old_keys.is_empty());
    assert!(old_keys.iter().all(|key| key.starts_with(&old_namespace)));

    let ControlRequest::UpdateWeightFromDisk(mut update) = disk_load() else {
        unreachable!();
    };
    update.weight_version = Some("v2".to_owned());
    let update = ControlRequest::UpdateWeightFromDisk(update);
    assert_eq!(
        control(&engine, update.clone()).await,
        [("UpdateWeightFromDiskReqOutput", false)]
    );
    let refused = publication(&engine, false).await;
    assert_eq!(snapshot(&refused), snapshot(&before));
    let refused_keys = store.memory.keys();
    assert!(old_keys.iter().all(|key| refused_keys.contains(key)));
    for rank in &engine.ranks {
        assert!(rank.device_ops.lock().unwrap().is_empty());
        assert!(rank.weight_commits.lock().unwrap().is_empty());
    }
    let chunks = run(&engine.client, request("after-refusal", 65, budget(2))).await;
    assert_eq!(tokens(&chunks), [1000, 1001]);
    assert!(chunks.last().unwrap().cached_tokens > 0);

    for rank in &engine.ranks {
        rank.weight_load_refused.store(false, Ordering::SeqCst);
    }
    // A just-finished request can still refuse the flush. Retry the same
    // checkpoint version; refused admission must not reserve that version.
    tokio::time::timeout(Duration::from_secs(10), async {
        while control(&engine, update.clone())
            .await
            .iter()
            .any(|(_, success)| !success)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the same-version retry never succeeded");
    assert_weight_commits(&engine, &[true]).await;
    for rank in &engine.ranks {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            ["UpdateWeightFromDiskReqInput"]
        );
    }
    assert!(
        store.memory.keys().is_empty(),
        "the old L3 namespace survived the flush"
    );
    let flushed = publication(&engine, false).await;
    assert_eq!(flushed.status, "pending");
    assert_eq!(flushed.confirmed_prefix_tokens, 0);
    assert!(flushed.cache_epoch > before.cache_epoch);
    let new_namespace = ts_l3::keys::key_prefix("serving", "v2", "");
    assert_eq!(flushed.storage_namespace, new_namespace);

    let chunks = run(&engine.client, request("after-retry", 65, budget(2))).await;
    assert_eq!(tokens(&chunks), [1000, 1001]);
    assert_eq!(chunks.last().unwrap().cached_tokens, 0);
    let after = publication(&engine, true).await;
    assert_eq!(after.status, "published");
    assert_eq!(after.confirmed_prefix_tokens, 64);
    assert_eq!(after.cache_epoch, flushed.cache_epoch);
    assert_eq!(after.storage_namespace, new_namespace);
    assert!(!store.memory.keys().is_empty());
    assert!(store
        .memory
        .keys()
        .iter()
        .all(|key| key.starts_with(&new_namespace)));
}

// Keep the protocol explicit while using the same real scripted scheduler/mesh.
fn run_memory_scripted(
    layout: Layout,
    replica_memory_transitions: bool,
    setup: Setup,
    scripts: Vec<Script>,
) -> Vec<ScriptedRank> {
    run_scripted(
        layout,
        0,
        Tiers::DeviceOnly,
        Setup {
            replica_memory_transitions,
            ..setup
        },
        scripts,
        no_reaction,
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn the_client_releases_and_resumes_all_memory_sharing_replicas() {
    let engine = start_ranks_with(
        Layout::TpDp { tp: 2, dp: 2 },
        0,
        Tiers::DeviceOnly,
        Setup {
            replica_memory_transitions: true,
            ..Setup::default()
        },
    )
    .await;
    // Each ingress may assign its own request ID. Only the transition ID is shared.
    let release = ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
        rid: Some(StrOrList::Many(vec!["local-request".to_owned()])),
        http_worker_ipc: None,
        tags: None,
        transition_id: Some("park".to_owned()),
    });
    assert_eq!(
        control(&engine, release).await,
        [("ReleaseMemoryOccupationReqOutput", true); 2]
    );
    assert_eq!(
        control(&engine, memory_request(false, None, Some("wake"))).await,
        [("ResumeMemoryOccupationReqOutput", true); 2]
    );
    for rank in &engine.ranks {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            ["release kv_cache,weights", "resume weights,kv_cache"]
        );
    }
    for rid in ["first-replica", "second-replica"] {
        let chunks = run(&engine.client, request(rid, 4, budget(2))).await;
        assert_eq!(tokens(&chunks), [1000, 1001]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_only_sleep_cannot_unmap_a_live_retraction_image() {
    let engine = start_ranks_with(
        Layout::Tp(2),
        1,
        Tiers::HostL2WriteBackForcedRetraction,
        Setup {
            replica_memory_transitions: true,
            release_snapshot_on_sleep: true,
            held_cache_acks: true,
            debug_force_retraction_interval: Some(5),
            ..Setup::default()
        },
    )
    .await;
    let stream = engine
        .client
        .generate(request("victim", 20, budget(40)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        while engine.cache_ops(CacheOpKind::SnapshotStore) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the scheduler did not retract the request");

    // A live image keeps the request drain open. Cancel the observed drain
    // instead of waiting for a cache-clear timeout that cannot start yet.
    let (release, ()) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(biased;
            control(&engine, memory_request(true, None, Some("held"))),
            async {
                let paused = ControlRequest::IsSchedulerPaused(IsSchedulerPausedReqInput {
                    rid: None,
                    http_worker_ipc: None,
                });
                while control(&engine, paused.clone()).await == [("IsSchedulerPausedReqOutput", false)] {
                    tokio::task::yield_now().await;
                }
                assert_eq!(control(&engine, resume()).await, [("ResumeSchedulerReqOutput", true)]);
            }
        )
    }).await.expect("the held release did not cancel");
    assert_eq!(release, [("ReleaseMemoryOccupationReqOutput", false)]);
    assert_eq!(engine.cache_ops(CacheOpKind::SnapshotRestore), 0);
    for rank in &engine.ranks {
        assert!(rank.device_ops.lock().unwrap().is_empty());
        rank.ack_gate.open();
    }
    assert_eq!(
        tokens(&collect(stream).await),
        (1000..1040).collect::<Vec<_>>()
    );
    assert!(engine.cache_ops(CacheOpKind::SnapshotRestore) > 0);
    assert_eq!(
        control(&engine, memory_request(true, None, Some("retry"))).await,
        [("ReleaseMemoryOccupationReqOutput", true)]
    );
    assert_eq!(
        control(&engine, memory_request(false, None, Some("wake"))).await,
        [("ResumeMemoryOccupationReqOutput", true)]
    );
    for rank in &engine.ranks {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            ["release kv_cache,weights", "resume weights,kv_cache"]
        );
    }
}

#[test]
fn cancelling_memory_release_preserves_prefixes_when_one_rank_cannot_clear_l1() {
    for l2 in [false, true] {
        for snapshot in [false, true] {
            check_cancelled_release(l2, snapshot);
        }
    }
}

fn check_cancelled_release(l2: bool, snapshot: bool) {
    let tags = if l2 || snapshot {
        None
    } else {
        Some(&["kv_cache"][..])
    };
    let ranks = run_memory_scripted(
        Layout::Tp(2),
        true,
        Setup {
            host_l2_rank: Some(1),
            release_host_cache_on_sleep: l2,
            release_snapshot_on_sleep: snapshot,
            ..Setup::default()
        },
        vec![vec![
            vec![
                EngineRequest::Add(Box::new(request("seed", 33, budget(1)))),
                memory_transition(true, tags),
            ],
            vec![
                EngineRequest::Control(Box::new(resume())),
                EngineRequest::Add(Box::new(request("probe", 33, budget(1)))),
            ],
        ]],
    );
    // The warmup forward commits during the release drain. Rank 1 starts
    // a write-through finish store which pins its pages before the next
    // plan dispatches the copy. The script stops at the probe's dispatch
    // so the deliberately rank-local store never enters TP acknowledgment.
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [
            ("ReleaseMemoryOccupationReqOutput", false),
            ("ResumeSchedulerReqOutput", true),
        ]
    );
    assert!(ranks[0].cache_ops.is_empty());
    assert_eq!(ranks[1].cache_ops, [CacheOpKind::WriteBack]);
    let probe_prefixes: Vec<_> = ranks
        .iter()
        .map(|rank| {
            rank.prefill_prefixes
                .iter()
                .find_map(|(rid, prefix)| (rid == "probe").then_some(*prefix))
        })
        .collect();
    assert_eq!(
        probe_prefixes,
        [Some(32); 2],
        "the cached prefix on each rank after cancellation"
    );
    for (rank, observed) in ranks.iter().enumerate() {
        assert_eq!(observed.outcome, Ok(()), "rank {rank}");
        assert!(observed.device_ops.is_empty(), "rank {rank}");
    }
}

#[test]
fn an_empty_release_keeps_generation_available() {
    for coordinated in [false, true] {
        let mut script = vec![Vec::new(); 12];
        script[0].push(memory_transition(true, Some(&[])));
        script[2].push(EngineRequest::Add(Box::new(request("awake", 4, budget(2)))));
        let ranks = run_memory_scripted(Layout::Tp(2), coordinated, Setup::default(), vec![script]);
        assert_eq!(
            outcome(ranks[0].replies.clone()),
            [("ReleaseMemoryOccupationReqOutput", false)]
        );
        assert_scripted_tokens(&ranks[0], "awake", 2);
        assert!(ranks.iter().all(|rank| rank.device_ops.is_empty()));
    }
}

#[test]
fn a_rank_refusing_memory_preflight_leaves_the_replica_usable() {
    for (layout, failed_rank) in [(Layout::Tp(2), 1), (Layout::TpDp { tp: 2, dp: 2 }, 3)] {
        let mut script = vec![Vec::new(); 24];
        script[0].push(memory_transition(true, Some(&["weights"])));
        script[1].push(EngineRequest::Add(Box::new(request(
            "after-refusal",
            4,
            budget(2),
        ))));
        script[6].push(memory_transition(true, None));
        script[8].push(memory_transition(false, None));
        script[10].push(memory_transition(false, Some(&["weights"])));
        script[12].push(memory_transition(false, Some(&["kv_cache"])));
        script[14].push(EngineRequest::Control(Box::new(disk_load())));
        script[16].push(memory_transition(false, Some(&["kv_cache"])));
        script[17].push(EngineRequest::Add(Box::new(request(
            "after-wake",
            4,
            budget(2),
        ))));
        let ranks = run_memory_scripted(
            layout,
            true,
            Setup {
                discard_memory_rank: Some(failed_rank),
                ..Setup::default()
            },
            vec![script; layout.sizes().2],
        );
        for leader in ranks.iter().step_by(layout.sizes().1) {
            assert_eq!(
                outcome(leader.replies.clone()),
                [
                    ("ReleaseMemoryOccupationReqOutput", false),
                    ("ReleaseMemoryOccupationReqOutput", true),
                    ("ResumeMemoryOccupationReqOutput", false),
                    ("ResumeMemoryOccupationReqOutput", true),
                    ("ResumeMemoryOccupationReqOutput", false),
                    ("UpdateWeightFromDiskReqOutput", true),
                    ("ResumeMemoryOccupationReqOutput", true),
                ]
            );
            assert_scripted_tokens(leader, "after-refusal", 2);
            assert_scripted_tokens(leader, "after-wake", 2);
        }
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(
                rank.device_ops,
                [
                    "release kv_cache,weights",
                    "resume weights",
                    disk_load().tag(),
                    "resume kv_cache",
                ]
            );
        }
    }
}
#[test]
fn peer_device_failure_preserves_v2_replies_and_prevents_v3_domain_success() {
    for (layout, coordinated, failed_rank, nccl_suspendable) in [
        (Layout::Tp(2), false, 1, false),
        (Layout::Tp(2), true, 1, false),
        (Layout::TpDp { tp: 2, dp: 2 }, true, 3, false),
        (Layout::Tp(2), true, 1, true),
        (Layout::TpDp { tp: 2, dp: 2 }, true, 3, true),
    ] {
        for failed_release in [false, true] {
            let (_, tp, engines) = layout.sizes();
            // Legacy TP ends with the operation, before a later round can
            // observe the failing peer's disconnect instead of its reply.
            let rounds = if engines == 1 {
                if failed_release {
                    1
                } else {
                    2
                }
            } else {
                20
            };
            let mut scripts = vec![vec![Vec::new(); rounds]; engines];
            for (ingress, script) in scripts.iter_mut().enumerate() {
                script[ingress * 2].push(memory_transition(true, None));
                if !failed_release {
                    let wake = if engines == 1 { 1 } else { 5 + ingress * 2 };
                    script[wake].push(memory_transition(false, None));
                }
            }
            let ranks = run_memory_scripted(
                layout,
                coordinated,
                Setup {
                    nccl_suspendable,
                    memory_release_failure_rank: failed_release.then_some(failed_rank),
                    memory_resume_failure_rank: (!failed_release).then_some(failed_rank),
                    ..Setup::default()
                },
                scripts,
            );
            let operation = if failed_release { "release" } else { "resume" };
            assert!(ranks[failed_rank]
                .outcome
                .as_ref()
                .unwrap_err()
                .contains(&format!("injected memory {operation} failure")));
            let mut expected = Vec::new();
            if !failed_release || !coordinated {
                expected.push(("ReleaseMemoryOccupationReqOutput", true));
            }
            if !failed_release && !coordinated {
                expected.push(("ResumeMemoryOccupationReqOutput", true));
            }
            for (rank, observed) in ranks.into_iter().enumerate() {
                if rank % tp == 0 {
                    assert_eq!(outcome(observed.replies), expected);
                }
                assert_eq!(
                    observed.outcome.is_err(),
                    coordinated || rank == failed_rank
                );
            }
        }
    }
}

#[test]
fn coordinated_nccl_memory_cycles_support_split_and_full_wake() {
    for layout in [Layout::Tp(2), Layout::TpDp { tp: 2, dp: 2 }] {
        let (_, tp, engines) = layout.sizes();
        let mut scripts = vec![vec![Vec::new(); 50]; engines];
        for (ingress, script) in scripts.iter_mut().enumerate() {
            // Stagger each ingress, including the final region of a split wake.
            // The earlier ingress must wait for its memory-sharing peer.
            let delay = ingress * 2;
            script[delay].push(memory_transition(true, None));
            script[6 + delay].push(memory_transition(false, Some(&["nccl", "weights"])));
            script[12 + delay].push(memory_transition(false, Some(&["kv_cache"])));
            script[20 + delay].push(memory_transition(true, None));
            script[26 + delay].push(memory_transition(false, None));
        }
        // Submitted before KV wake, so this also exercises the forward hold.
        scripts[0][9].push(EngineRequest::Add(Box::new(request(
            "split-wake",
            4,
            budget(2),
        ))));
        scripts[0][32].push(EngineRequest::Add(Box::new(request(
            "full-wake",
            4,
            budget(2),
        ))));
        let (tx, watches) = std::sync::mpsc::channel();
        let ranks = run_memory_scripted(
            layout,
            true,
            Setup {
                nccl_suspendable: true,
                resume_observations: Some(tx),
                ..Setup::default()
            },
            scripts,
        );
        let mut phases = vec![vec![]; ranks.len()];
        for (rank, rx) in watches.try_iter() {
            phases[rank].push(rx.try_iter().collect::<Vec<_>>());
        }
        for observed in phases {
            let timed = vec![Some("all_rank_gate"), Some("finish_memory_resume")];
            assert_eq!(observed, [vec![], timed.clone(), timed]);
        }
        assert_scripted_tokens(&ranks[0], "split-wake", 2);
        assert_scripted_tokens(&ranks[0], "full-wake", 2);
        for (rank, observed) in ranks.into_iter().enumerate() {
            assert_eq!(observed.outcome, Ok(()));
            assert_eq!(
                observed.device_ops,
                [
                    "release kv_cache,weights,nccl",
                    "resume nccl,weights",
                    "resume kv_cache",
                    "finish memory resume",
                    "release kv_cache,weights,nccl",
                    "resume nccl,weights,kv_cache",
                    "finish memory resume",
                ]
            );
            if rank % tp == 0 {
                assert_eq!(
                    outcome(observed.replies),
                    [
                        ("ReleaseMemoryOccupationReqOutput", true),
                        ("ResumeMemoryOccupationReqOutput", true),
                        ("ResumeMemoryOccupationReqOutput", true),
                        ("ReleaseMemoryOccupationReqOutput", true),
                        ("ResumeMemoryOccupationReqOutput", true),
                    ]
                );
            }
        }
    }
}

#[test]
fn dp_memory_release_and_resume_wait_for_delayed_replicas() {
    for (l2, snapshot) in [(false, false), (true, false), (false, true), (true, true)] {
        check_release_while_peer_decodes(l2, snapshot);
    }
}

fn check_release_while_peer_decodes(l2: bool, snapshot: bool) {
    let mut scripts = vec![vec![Vec::new(); 65]; 2];
    let release = |rid: &str, tags| {
        EngineRequest::Control(Box::new(ControlRequest::ReleaseMemoryOccupation(
            ReleaseMemoryOccupationReqInput {
                rid: Some(StrOrList::One(rid.to_owned())),
                http_worker_ipc: None,
                tags,
                transition_id: Some("training-step".to_owned()),
            },
        )))
    };
    scripts[0][2].push(release("ingress-a", None));
    scripts[1][6].push(EngineRequest::Add(Box::new(request(
        "drain",
        4,
        budget(24),
    ))));
    scripts[1][12].push(release(
        "ingress-b",
        Some(vec!["weights".into(), "kv_cache".into()]),
    ));
    scripts[0][42].push(memory_transition(false, None));
    scripts[1][50].push(memory_transition(false, Some(&["kv_cache", "weights"])));
    scripts[0][56].push(EngineRequest::Add(Box::new(request("awake", 4, budget(2)))));
    let ranks = run_memory_scripted(
        Layout::TpDp { tp: 2, dp: 2 },
        true,
        Setup {
            release_host_cache_on_sleep: l2,
            release_snapshot_on_sleep: snapshot,
            ..Setup::default()
        },
        scripts,
    );
    assert_scripted_tokens(&ranks[0], "awake", 2);
    assert_scripted_tokens(&ranks[2], "drain", 24);
    for leader in [&ranks[0], &ranks[2]] {
        assert_eq!(
            outcome(leader.replies.clone()),
            [
                ("ReleaseMemoryOccupationReqOutput", true),
                ("ResumeMemoryOccupationReqOutput", true),
            ]
        );
    }
    assert_eq!(ranks[0].idle_forwards, ranks[2].forwards);
    assert_eq!(ranks[2].idle_forwards, ranks[0].forwards);
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(
            rank.device_ops,
            ["release kv_cache,weights", "resume weights,kv_cache"]
        );
    }
}

#[test]
fn dp_memory_replies_follow_the_arrival_order_of_same_kind_requests() {
    let mut scripts = vec![vec![Vec::new(); 20]; 2];
    for (rank, script) in scripts.iter_mut().enumerate() {
        script[rank * 3].extend([
            memory_transition(true, Some(&["weights"])),
            memory_transition(true, None),
        ]);
    }
    let ranks = run_memory_scripted(
        Layout::Dp(2),
        true,
        Setup {
            discard_memory_rank: Some(1),
            ..Setup::default()
        },
        scripts,
    );
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(
            outcome(rank.replies),
            [
                ("ReleaseMemoryOccupationReqOutput", false),
                ("ReleaseMemoryOccupationReqOutput", true),
            ]
        );
        assert_eq!(rank.device_ops, ["release kv_cache,weights"]);
    }
}

#[test]
fn coordinated_memory_release_keeps_communication_resident() {
    let mut script = vec![Vec::new(); 12];
    script[0].push(memory_transition(true, Some(&["kv_cache", "nccl"])));
    script[2].push(EngineRequest::Add(Box::new(request(
        "still-awake",
        4,
        budget(2),
    ))));
    script[6].push(memory_transition(true, None));
    script[9].push(memory_transition(false, None));
    let ranks = run_memory_scripted(Layout::Tp(2), true, Setup::default(), vec![script]);
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [
            ("ReleaseMemoryOccupationReqOutput", false),
            ("ReleaseMemoryOccupationReqOutput", true),
            ("ResumeMemoryOccupationReqOutput", true),
        ]
    );
    assert_scripted_tokens(&ranks[0], "still-awake", 2);
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(
            rank.device_ops,
            ["release kv_cache,weights", "resume weights,kv_cache"]
        );
    }
}

#[test]
fn dp_ascend_graph_release_matches_effective_tags_and_waits_for_kv_wake() {
    for wake_kv in [false, true] {
        let mut scripts = vec![vec![Vec::new(); 30]; 2];
        scripts[0][0].push(memory_transition(true, Some(&["acl_graph"])));
        scripts[1][2].push(memory_transition(true, Some(&["kv_cache", "acl_graph"])));
        for script in &mut scripts {
            script[6].push(memory_transition(false, Some(&["acl_graph"])));
            if wake_kv {
                script[18].push(memory_transition(false, Some(&["kv_cache"])));
            }
        }
        scripts[0][10].push(EngineRequest::Add(Box::new(request("awake", 4, budget(2)))));
        let ranks = run_scripted(
            Layout::TpDp { tp: 2, dp: 2 },
            0,
            Tiers::DeviceOnly,
            Setup {
                replica_memory_transitions: true,
                ascend_graph: true,
                ..Setup::default()
            },
            scripts,
            no_reaction,
        );
        let mut expected_ops = vec!["release kv_cache,acl_graph", "resume acl_graph"];
        let mut expected_replies = vec![
            ("ReleaseMemoryOccupationReqOutput", true),
            ("ResumeMemoryOccupationReqOutput", true),
        ];
        if wake_kv {
            expected_ops.push("resume kv_cache");
            expected_replies.push(("ResumeMemoryOccupationReqOutput", true));
            assert_scripted_tokens(&ranks[0], "awake", 2);
        } else {
            assert!(ranks[0].finished.is_empty());
            assert_eq!(ranks[0].forwards, 0);
        }
        for leader in [&ranks[0], &ranks[2]] {
            assert_eq!(outcome(leader.replies.clone()), expected_replies);
        }
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(rank.device_ops, expected_ops);
        }
    }
}

#[test]
fn dp_memory_release_rejects_mismatched_tags_or_ids_and_can_retry() {
    for (peer_tags, peer_id) in [
        (Some(&["weights"][..]), "release-attempt"),
        (Some(&["kv_cache"][..]), "different-attempt"),
    ] {
        let mut scripts = vec![vec![Vec::new(); 20]; 2];
        scripts[0][0].push(EngineRequest::Control(Box::new(memory_request(
            true,
            Some(&["kv_cache"]),
            Some("release-attempt"),
        ))));
        scripts[1][2].push(EngineRequest::Control(Box::new(memory_request(
            true,
            peer_tags,
            Some(peer_id),
        ))));
        for script in &mut scripts {
            script[6].push(memory_transition(true, None));
            script[9].push(memory_transition(false, None));
        }
        let ranks = run_memory_scripted(Layout::Dp(2), true, Setup::default(), scripts);
        for rank in ranks {
            assert_eq!(rank.outcome, Ok(()));
            assert_eq!(
                outcome(rank.replies),
                [
                    ("ReleaseMemoryOccupationReqOutput", false),
                    ("ReleaseMemoryOccupationReqOutput", true),
                    ("ResumeMemoryOccupationReqOutput", true),
                ]
            );
            assert_eq!(
                rank.device_ops,
                ["release kv_cache,weights", "resume weights,kv_cache"]
            );
        }
    }
}

#[test]
fn dp_memory_release_and_resume_cannot_match_one_another() {
    let mut scripts = vec![vec![Vec::new(); 20]; 2];
    for script in &mut scripts {
        script[0].push(memory_transition(true, Some(&["kv_cache"])));
        script[10].push(memory_transition(false, Some(&["kv_cache"])));
    }
    scripts[0][4].push(memory_transition(true, Some(&["weights"])));
    scripts[1][6].push(memory_transition(false, Some(&["kv_cache"])));
    let ranks = run_memory_scripted(Layout::Dp(2), true, Setup::default(), scripts);
    for (rank, observed) in ranks.into_iter().enumerate() {
        assert_eq!(observed.outcome, Ok(()));
        assert_eq!(
            outcome(observed.replies),
            [
                ("ReleaseMemoryOccupationReqOutput", true),
                (
                    if rank == 0 {
                        "ReleaseMemoryOccupationReqOutput"
                    } else {
                        "ResumeMemoryOccupationReqOutput"
                    },
                    false,
                ),
                ("ResumeMemoryOccupationReqOutput", true),
            ]
        );
        assert_eq!(observed.device_ops, ["release kv_cache", "resume kv_cache"]);
    }
}

#[test]
fn dp_memory_missing_release_participant_can_cancel_without_sleeping() {
    let mut scripts = vec![vec![Vec::new(); 30]; 2];
    scripts[0][0].push(memory_transition(true, None));
    scripts[1][3].push(EngineRequest::Add(Box::new(request("peer", 4, budget(3)))));
    scripts[1][10].push(EngineRequest::Control(Box::new(resume())));
    scripts[0][13].push(EngineRequest::Add(Box::new(request(
        "after-cancel",
        4,
        budget(2),
    ))));
    let ranks = run_memory_scripted(Layout::Dp(2), true, Setup::default(), scripts);
    assert_scripted_tokens(&ranks[0], "after-cancel", 2);
    assert_scripted_tokens(&ranks[1], "peer", 3);
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [("ReleaseMemoryOccupationReqOutput", false)]
    );
    assert_eq!(
        outcome(ranks[1].replies.clone()),
        [("ResumeSchedulerReqOutput", true)]
    );
    assert!(ranks.iter().all(|rank| rank.device_ops.is_empty()));
}

#[test]
fn dp_memory_timeout_refuses_the_observed_batch_and_a_late_peer_can_retry() {
    use std::sync::mpsc;

    fn wait_for(deadline: Instant, mut ready: impl FnMut() -> bool) {
        while !ready() {
            assert!(
                Instant::now() < deadline,
                "memory timeout test did not finish"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }
    let (inputs, receivers): (Vec<_>, Vec<_>) = (0..2).map(|_| mpsc::channel()).unzip();
    let deadline = Instant::now() + Duration::from_secs(120);
    let send = |ingress: usize, messages| {
        let (delivered, delivery) = mpsc::channel();
        inputs[ingress].send((messages, delivered)).unwrap();
        delivery
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
    };
    let calls = |ids: &[&str]| {
        ids.iter()
            .map(|id| EngineRequest::Control(Box::new(memory_request(true, None, Some(id)))))
            .collect()
    };
    let ranks = run_scripted_live(
        Layout::TpDp { tp: 2, dp: 2 },
        0,
        Tiers::DeviceOnly,
        Setup {
            replica_memory_transitions: true,
            ..Setup::default()
        },
        vec![Vec::new(); 2],
        no_reaction,
        LiveRun {
            inputs: receivers,
            drive: |observed: &[LiveObservation], stop: &AtomicBool| {
                let leaders = [&observed[0], &observed[2]];
                send(0, calls(&["old-head"]));
                // A genuinely younger follower must be refused with the expired
                // head, rather than wait for its own production 30-second deadline.
                thread::sleep(Duration::from_secs(15));
                send(0, calls(&["young"]));
                wait_for(Instant::now() + Duration::from_secs(25), || {
                    leaders[0].replies.lock().unwrap().len() == 2
                });
                assert_eq!(
                    outcome(leaders[0].replies.lock().unwrap().clone()),
                    [("ReleaseMemoryOccupationReqOutput", false); 2]
                );
                assert!(leaders[1].replies.lock().unwrap().is_empty());

                // The late delivery belongs to the original fanout. Its own real
                // expiry must drain both old replies before a fresh ID can retry.
                send(1, calls(&["old-head", "young"]));
                wait_for(deadline, || leaders[1].replies.lock().unwrap().len() == 2);
                assert_eq!(
                    outcome(leaders[1].replies.lock().unwrap().clone()),
                    [("ReleaseMemoryOccupationReqOutput", false); 2]
                );
                assert!(observed
                    .iter()
                    .all(|rank| rank.device_ops.lock().unwrap().is_empty()));
                for (release, id, count) in [(true, "fresh-release", 3), (false, "fresh-resume", 4)]
                {
                    for ingress in 0..2 {
                        send(
                            ingress,
                            vec![EngineRequest::Control(Box::new(memory_request(
                                release,
                                None,
                                Some(id),
                            )))],
                        );
                    }
                    wait_for(deadline, || {
                        leaders
                            .iter()
                            .all(|rank| rank.replies.lock().unwrap().len() == count)
                    });
                }
                for leader in &leaders {
                    assert_eq!(
                        outcome(leader.replies.lock().unwrap().clone()),
                        [
                            ("ReleaseMemoryOccupationReqOutput", false),
                            ("ReleaseMemoryOccupationReqOutput", false),
                            ("ReleaseMemoryOccupationReqOutput", true),
                            ("ResumeMemoryOccupationReqOutput", true),
                        ]
                    );
                }
                for ingress in 0..2 {
                    send(
                        ingress,
                        vec![EngineRequest::Add(Box::new(request("awake", 4, budget(2))))],
                    );
                }
                wait_for(deadline, || {
                    leaders.iter().all(|rank| {
                        rank.outputs
                            .lock()
                            .unwrap()
                            .iter()
                            .any(|row| row.finish_reason.is_some())
                    })
                });
                stop.store(true, Ordering::Relaxed);
            },
        },
    );
    for leader in [&ranks[0], &ranks[2]] {
        assert_scripted_tokens(leader, "awake", 2);
    }
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(
            rank.device_ops,
            ["release kv_cache,weights", "resume weights,kv_cache"]
        );
    }
}

#[test]
fn dp_memory_continue_cancels_same_batch_and_asymmetric_calls_then_accepts_retry() {
    for asymmetric in [false, true] {
        let mut scripts = vec![vec![Vec::new(); 20]; 2];
        for (ingress, script) in scripts.iter_mut().enumerate() {
            if !asymmetric || ingress == 0 {
                script[0].push(EngineRequest::Control(Box::new(resume())));
            }
            script[0].push(memory_transition(true, None));
            script[6].push(memory_transition(true, None));
            script[10].push(memory_transition(false, None));
        }
        scripts[0][13].push(EngineRequest::Add(Box::new(request("awake", 4, budget(2)))));
        let ranks = run_memory_scripted(
            Layout::TpDp { tp: 2, dp: 2 },
            true,
            Setup::default(),
            scripts,
        );
        assert_scripted_tokens(&ranks[0], "awake", 2);
        for (rank, observed) in ranks.into_iter().enumerate() {
            assert_eq!(observed.outcome, Ok(()));
            let mut expected = Vec::new();
            if rank % 2 == 0 {
                if !asymmetric || rank == 0 {
                    expected.push(("ResumeSchedulerReqOutput", true));
                }
                expected.extend([
                    ("ReleaseMemoryOccupationReqOutput", false),
                    ("ReleaseMemoryOccupationReqOutput", true),
                    ("ResumeMemoryOccupationReqOutput", true),
                ]);
            }
            assert_eq!(outcome(observed.replies), expected);
            assert_eq!(
                observed.device_ops,
                ["release kv_cache,weights", "resume weights,kv_cache"]
            );
        }
    }
}

#[test]
fn dp_memory_cancels_an_active_drain_without_clearing_peer_prefixes() {
    let mut scripts = vec![vec![Vec::new(); 45]; 2];
    scripts[0][0].push(EngineRequest::Add(Box::new(request("seed", 33, budget(1)))));
    scripts[1][3].push(EngineRequest::Add(Box::new(request(
        "drain",
        4,
        budget(28),
    ))));
    scripts[0][6].push(memory_transition(true, None));
    scripts[1][7].push(memory_transition(true, None));
    scripts[1][11].push(EngineRequest::Control(Box::new(resume())));
    scripts[0][13].push(EngineRequest::Add(Box::new(request(
        "probe",
        33,
        budget(1),
    ))));
    let ranks = run_memory_scripted(Layout::Dp(2), true, Setup::default(), scripts);
    assert_scripted_tokens(&ranks[0], "probe", 1);
    assert_scripted_tokens(&ranks[1], "drain", 28);
    assert!(ranks[0]
        .prefill_prefixes
        .contains(&("probe".to_owned(), 32)));
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [("ReleaseMemoryOccupationReqOutput", false)]
    );
    let peer_replies = outcome(ranks[1].replies.clone());
    assert_eq!(peer_replies.len(), 2);
    assert!(peer_replies.contains(&("ReleaseMemoryOccupationReqOutput", false)));
    assert!(peer_replies.contains(&("ResumeSchedulerReqOutput", true)));
    assert!(ranks.iter().all(|rank| rank.device_ops.is_empty()));
}

#[tokio::test(flavor = "multi_thread")]
async fn continue_cancels_a_queued_release_while_flush_waits_for_storage() {
    let gate = Gate::closed();
    let store = Arc::new(StorageProbe {
        put_gate: Some(gate.clone()),
        ..StorageProbe::default()
    });
    let engine = start_ranks_with(
        Layout::Single,
        1,
        Tiers::L3,
        Setup {
            l3_store: Some(store.clone()),
            l3_clear_cache_drain_timeout: Some(Duration::from_secs(30)),
            replica_memory_transitions: true,
            ..Setup::default()
        },
    )
    .await;
    let _release_store = ReleaseStoreGate(gate.clone());
    run(&engine.client, request("warm", 65, budget(4))).await;
    wait_for_store_put(&store).await;
    wait_for_storage_only_clear(&engine).await;

    let flush = control(
        &engine,
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        }),
    );
    tokio::pin!(flush);
    // The next control reply fences ingress while the flush waits for the native PUT.
    tokio::select! {
        biased;
        reply = &mut flush => panic!("flush finished with PUT held: {reply:?}"),
        _ = admission_on_every_rank(&engine) => {}
    }
    let (release, ()) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(biased;
            control(&engine, memory_request(true, Some(&["kv_cache"]), Some("park"))),
            async {
                assert_eq!(control(&engine, resume()).await, [("ResumeSchedulerReqOutput", true)]);
                assert!(store.put_results.lock().unwrap().is_empty());
                gate.open();
            }
        )
    })
    .await
    .expect("release and continue did not finish");
    assert_eq!(flush.await, [("FlushCacheReqOutput", true)]);
    assert_eq!(release, [("ReleaseMemoryOccupationReqOutput", false)]);
    assert!(engine.ranks[0].device_ops.lock().unwrap().is_empty());
}

#[test]
fn dp_memory_cancelled_resume_leaves_every_replica_asleep() {
    let mut scripts = vec![vec![Vec::new(); 25]; 2];
    for script in &mut scripts {
        script[0].push(memory_transition(true, None));
    }
    scripts[0][4].push(memory_transition(false, None));
    scripts[1][10].push(EngineRequest::Control(Box::new(resume())));
    scripts[1][13].push(EngineRequest::Add(Box::new(request(
        "still-asleep",
        4,
        budget(2),
    ))));
    let ranks = run_memory_scripted(Layout::Dp(2), true, Setup::default(), scripts);
    assert_eq!(
        outcome(ranks[0].replies.clone()),
        [
            ("ReleaseMemoryOccupationReqOutput", true),
            ("ResumeMemoryOccupationReqOutput", false),
        ]
    );
    assert_eq!(
        outcome(ranks[1].replies.clone()),
        [
            ("ReleaseMemoryOccupationReqOutput", true),
            ("ResumeSchedulerReqOutput", false),
        ]
    );
    for rank in ranks {
        assert_eq!(rank.outcome, Ok(()));
        assert_eq!(rank.device_ops, ["release kv_cache,weights"]);
        assert_eq!(rank.forwards, 0);
    }
}
