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

//! The Rust metrics against the Python engine's (`tests/fixtures/`): the
//! same scenario's multiprocess files read back as the same exposition, and
//! the relay's message format.
//!
//! Reading the files back needs a Python with `prometheus_client`: the one
//! `TS_TEST_PYTHON` or `PYO3_PYTHON` names, else `python3`. Without it the
//! exposition test reports a skip.

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::Duration,
};

use ts_metrics::{
    DiskExecutorStats, DiskMetrics, DiskSchedulerStats, EngineLabels, EngineMetrics, Exporter,
    KvTransferMetrics, L3ExecutorSnapshot, L3Labels, L3Metrics, L3OperationSnapshot,
    L3SchedulerStats, Metric, MetricEvent, MetricsConfig, PdPhase,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn python() -> String {
    std::env::var("TS_TEST_PYTHON")
        .or_else(|_| std::env::var("PYO3_PYTHON"))
        .unwrap_or_else(|_| "python3".to_owned())
}

fn scratch_dir(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("ts-metrics-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// `generate.py`'s `_run_scenario`, through the Rust metrics.
fn run_scenario(directory: &Path) -> Arc<Exporter> {
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.to_owned()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    engine.record_scheduler_iteration(3, 5, 2, 10, 40, 17);
    engine.record_scheduler_iteration(1, 4, 0, 4, 40, 0);
    engine.record_spec_decode_step(4, 5, 3);
    engine.observe_request_spec_decode_accept_length(2.0);
    engine.observe_request_spec_decode_accept_length(3.0);
    engine.record_jit_compiles(2, 0.5);
    engine.record_nan_abort();
    engine.record_capacity_abort();
    engine.record_preemptions(2);
    engine.observe_request_queue_time(0.4);
    engine.observe_request_queue_time(9000.0);
    engine.record_cache_occupancy(12, 8, 40, 647);
    engine.record_prefill_queues(1, 2, 0);
    engine.record_decode_queues(3, 2, 4, 1);
    engine.record_generation_tokens(25);
    engine.record_request_tokens(100, 40);
    engine.observe_time_to_first_token(0.25);
    engine.observe_request_time(1.5);
    engine.observe_decode_time(1.2);
    engine.observe_time_per_output_token(0.02);
    engine.observe_e2e_time_per_output_token(0.03);
    engine.record_completion_tokens(5);
    engine.observe_request_completion_tokens(0);
    engine.observe_request_completion_tokens(5);
    engine.record_decode_prefix_hits(100, 20);
    engine.record_grammar_queue(2);
    engine.record_prefix_hits_with_peer(100, 40, 30, 10, 12);

    let transfer = KvTransferMetrics::new(&exporter, "m", "");
    transfer.observe_latency(0.003);
    transfer.record_timeout("bootstrapping");
    transfer.record_timeout("waiting_for_input");
    transfer.record_failure();
    transfer.record_size(4096);
    exporter
}

#[test]
fn the_multiprocess_files_read_back_as_the_python_exposition() {
    let directory = scratch_dir("exposition");
    let _producer = run_scenario(&directory);
    let rendered = Command::new(python())
        .arg(fixtures().join("generate.py"))
        .arg("--render")
        .arg(&directory)
        .output()
        .expect("running Python");
    if !rendered.status.success() {
        let stderr = String::from_utf8_lossy(&rendered.stderr);
        if stderr.contains("No module named 'prometheus_client'") {
            eprintln!("skipped: {} has no prometheus_client", python());
            return;
        }
        panic!("rendering failed:\n{stderr}");
    }
    let expected = std::fs::read_to_string(fixtures().join("exposition.txt")).unwrap();
    let rendered = String::from_utf8(rendered.stdout).unwrap();
    let missing: Vec<&str> = expected
        .lines()
        .filter(|line| !rendered.contains(line))
        .collect();
    let extra: Vec<&str> = rendered
        .lines()
        .filter(|line| !expected.contains(line))
        .collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "missing: {missing:#?}\nextra: {extra:#?}"
    );
    assert_eq!(rendered, expected);
    std::fs::remove_dir_all(&directory).unwrap();
}

/// The sorted exposition of the multiprocess files in `directory`, or None
/// without `prometheus_client`.
fn render(directory: &Path) -> Option<String> {
    let rendered = Command::new(python())
        .arg(fixtures().join("generate.py"))
        .arg("--render")
        .arg(directory)
        .output()
        .expect("running Python");
    if !rendered.status.success() {
        let stderr = String::from_utf8_lossy(&rendered.stderr);
        if stderr.contains("No module named 'prometheus_client'") {
            eprintln!("skipped: {} has no prometheus_client", python());
            return None;
        }
        panic!("rendering failed:\n{stderr}");
    }
    Some(String::from_utf8(rendered.stdout).unwrap())
}

#[test]
fn serving_publishes_live_snapshots_and_drains_concurrent_updates_on_retirement() {
    let directory = scratch_dir("serving-snapshots");
    let exporter = Exporter::for_serving(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let counter = Metric::counter(&exporter, "ts_requests", "Requests", &[]);
    let gauge = Metric::gauge(&exporter, "ts_live", "Live", &[]);
    let histogram = Metric::histogram(&exporter, "ts_elapsed", "Elapsed", &[], &[1.0, 3.0]);
    gauge.set(&[], 12.0);
    gauge.set(&[], 3.0);
    histogram.observe_batched(&[], 2.0, 4);
    counter.inc(&[], 3.0);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let Some(text) = render(&directory) else {
            return;
        };
        if text.contains("ts_live 3.0\n")
            && text.contains("ts_requests_total 3.0\n")
            && text.contains("ts_elapsed_count 4.0\n")
            && text.contains("ts_elapsed_sum 2.0\n")
        {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "last scrape: {text}");
        std::thread::sleep(Duration::from_millis(10));
    }

    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..100 {
                    counter.inc(&[], 1.0);
                    histogram.observe(&[], 2.0);
                }
            });
        }
    });
    drop((exporter, counter, histogram, gauge));
    let text = render(&directory).unwrap();
    assert!(!text.contains("ts_live"));
    assert!(text.contains("ts_requests_total 403.0\n"));
    assert!(text.contains("ts_elapsed_bucket{le=\"1.0\"} 4.0\n"));
    assert!(text.contains("ts_elapsed_bucket{le=\"3.0\"} 404.0\n"));
    assert!(text.contains("ts_elapsed_count 404.0\n"));
    assert!(text.contains("ts_elapsed_sum 802.0\n"));
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn independent_exporters_aggregate_and_retire_without_losing_history() {
    let directory = scratch_dir("independent-exporters");
    let config = MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    };
    let first = Exporter::new(&config).unwrap();
    let second = Exporter::new(&config).unwrap();
    let first_counter = Metric::counter(&first, "tokenspeed:test_count", "Count", &[]);
    let second_counter = Metric::counter(&second, "tokenspeed:test_count", "Count", &[]);
    let first_gauge = Metric::gauge(&first, "tokenspeed:test_live", "Live", &[]);
    let second_gauge = Metric::gauge(&second, "tokenspeed:test_live", "Live", &[]);
    let first_histogram = Metric::histogram(&first, "tokenspeed:test_time", "Time", &[], &[1.0]);
    let second_histogram = Metric::histogram(&second, "tokenspeed:test_time", "Time", &[], &[1.0]);
    first_counter.inc(&[], 2.0);
    second_counter.inc(&[], 7.0);
    first_counter.inc(&[], 3.0);
    second_counter.inc(&[], 11.0);
    first_gauge.set(&[], 17.0);
    second_gauge.set(&[], 3.0);
    first_histogram.observe(&[], 0.2);
    second_histogram.observe(&[], 0.3);
    first_histogram.observe(&[], 0.4);
    let Some(text) = render(&directory) else {
        return;
    };
    let sample = |text: &str, name: &str| -> Option<f64> {
        text.lines().find_map(|line| {
            let (key, value) = line.split_once(' ')?;
            (key == name).then(|| value.parse().unwrap())
        })
    };
    assert_eq!(sample(&text, "tokenspeed:test_count_total"), Some(23.0));
    assert_eq!(sample(&text, "tokenspeed:test_live"), Some(17.0));
    assert_eq!(sample(&text, "tokenspeed:test_time_count"), Some(3.0));
    assert!((sample(&text, "tokenspeed:test_time_sum").unwrap() - 0.9).abs() < 1e-12);
    drop((first_counter, first_gauge, first_histogram, first));
    let text = render(&directory).unwrap();
    assert_eq!(sample(&text, "tokenspeed:test_live"), Some(3.0));
    assert_eq!(sample(&text, "tokenspeed:test_count_total"), Some(23.0));
    assert_eq!(sample(&text, "tokenspeed:test_time_count"), Some(3.0));
    drop((second_counter, second_gauge, second_histogram, second));
    let text = render(&directory).unwrap();
    assert_eq!(sample(&text, "tokenspeed:test_live"), None);
    assert_eq!(sample(&text, "tokenspeed:test_count_total"), Some(23.0));
    assert_eq!(sample(&text, "tokenspeed:test_time_count"), Some(3.0));
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn decode_kv_timeout_releases_count_rooms_by_protocol() {
    let directory = scratch_dir("decode-kv-timeout-releases");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let transfer = KvTransferMetrics::new(&exporter, "m", "app");
    transfer.record_timeout("waiting_for_input");
    transfer.record_retirement_error("rdma", "pd_receive", 0);
    transfer.record_decode_kv_timeout_release("rdma");
    transfer.record_decode_kv_timeout_release("ascend_direct");
    transfer.record_decode_kv_timeout_release("rdma");

    let Some(text) = render(&directory) else {
        return;
    };
    assert!(text.contains("# TYPE tokenspeed:decode_kv_timeout_releases_total counter"));
    let samples: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with("tokenspeed:decode_kv_timeout_releases_total{"))
        .collect();
    assert_eq!(
        samples,
        [
            r#"tokenspeed:decode_kv_timeout_releases_total{app_key="app",model_name="m",protocol="ascend_direct"} 1.0"#,
            r#"tokenspeed:decode_kv_timeout_releases_total{app_key="app",model_name="m",protocol="rdma"} 2.0"#,
        ]
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn decode_ready_wait_exports_duration_and_the_100ms_bucket() {
    let directory = scratch_dir("decode-ready-wait");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    for seconds in [0.04, 0.1, 0.3] {
        engine.observe_decode_ready_wait(seconds);
    }
    let Some(text) = render(&directory) else {
        return;
    };
    let value = |name: &str, label: Option<&str>| -> f64 {
        text.lines()
            .find(|line| {
                line.starts_with(&format!("{name}{{"))
                    && label.is_none_or(|label| line.contains(label))
            })
            .unwrap_or_else(|| panic!("missing {name} in {text}"))
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };
    assert_eq!(
        value("tokenspeed:decode_ready_wait_seconds_count", None),
        3.0
    );
    assert!((value("tokenspeed:decode_ready_wait_seconds_sum", None) - 0.44).abs() < 1e-9);
    assert_eq!(
        value(
            "tokenspeed:decode_ready_wait_seconds_bucket",
            Some("le=\"0.1\"")
        ),
        2.0
    );
}

#[test]
fn pd_phases_export_individual_counts_seconds_and_zero_buckets() {
    let directory = scratch_dir("pd-phases");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".into(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    let phases = [
        (
            PdPhase::BootstrapWait,
            "tokenspeed:pd_bootstrap_wait_seconds",
            0.2,
        ),
        (
            PdPhase::PrefillScheduleWait,
            "tokenspeed:pd_prefill_schedule_wait_seconds",
            0.4,
        ),
        (
            PdPhase::PrefillDispatchWait,
            "tokenspeed:pd_prefill_dispatch_wait_seconds",
            0.6,
        ),
        (PdPhase::Prefill, "tokenspeed:pd_prefill_time_seconds", 0.8),
        (
            PdPhase::PrefillKvTransferTail,
            "tokenspeed:pd_prefill_kv_transfer_tail_seconds",
            1.0,
        ),
        (
            PdPhase::DecodeKvReserveWait,
            "tokenspeed:pd_decode_kv_reserve_wait_seconds",
            1.2,
        ),
        (
            PdPhase::DecodeKvArrivalWait,
            "tokenspeed:pd_decode_kv_arrival_wait_seconds",
            1.4,
        ),
    ];
    // Distinct phase totals expose any permutation of the metric collectors.
    for (phase, _, duration) in phases {
        for seconds in [0.0, 0.025, duration] {
            engine.observe_pd_phase(phase, seconds);
        }
    }
    let text = render(&directory).expect("PD metrics tests require prometheus_client");
    for (_, name, duration) in phases {
        let value = |suffix: &str, label: Option<&str>| -> f64 {
            text.lines()
                .find(|line| {
                    line.starts_with(&format!("{name}{suffix}{{"))
                        && label.is_none_or(|label| line.contains(label))
                })
                .unwrap_or_else(|| panic!("missing {name}{suffix} in {text}"))
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap()
        };
        assert_eq!(value("_count", None), 3.0);
        assert!((value("_sum", None) - (0.025 + duration)).abs() < 1e-12);
        assert_eq!(value("_bucket", Some("le=\"0.0\"")), 1.0);
        assert_eq!(value("_bucket", Some("le=\"0.025\"")), 2.0);
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn decode_slot_gauges_report_occupancy_and_release_without_changing_load() {
    let directory = scratch_dir("decode-slots");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 3,
        },
    );
    engine.record_scheduler_iteration(2, 5, 1, 4, 40, 0);
    engine.record_decode_slot_usage(4, 2, 2);
    let Some(first) = render(&directory) else {
        return;
    };
    let value = |text: &str, name: &str| -> Option<f64> {
        text.lines()
            .find(|line| line.starts_with(&format!("{name}{{")) && line.contains("dp_rank=\"3\""))
            .and_then(|line| line.split_whitespace().nth(1))
            .map(|number| number.parse().unwrap())
    };
    assert_eq!(value(&first, "tokenspeed:num_requests_resident"), Some(4.0));
    assert_eq!(
        value(&first, "tokenspeed:num_active_decode_slots"),
        Some(2.0)
    );
    assert_eq!(
        value(&first, "tokenspeed:num_decode_ready_waiting_reqs"),
        Some(2.0)
    );

    engine.record_decode_slot_usage(3, 1, 0);
    let released = render(&directory).expect("the same Python can render the second snapshot");
    assert_eq!(
        value(&released, "tokenspeed:num_requests_resident"),
        Some(3.0)
    );
    assert_eq!(
        value(&released, "tokenspeed:num_active_decode_slots"),
        Some(1.0)
    );
    assert_eq!(
        value(&released, "tokenspeed:num_decode_ready_waiting_reqs"),
        Some(0.0)
    );
    assert_eq!(
        value(&released, "tokenspeed:num_requests_running"),
        Some(2.0)
    );
    assert_eq!(
        value(&released, "tokenspeed:num_requests_inflight"),
        Some(5.0)
    );
    assert_eq!(
        value(&released, "tokenspeed:num_requests_waiting"),
        Some(1.0)
    );
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn l3_snapshots_export_their_growth_once_and_keep_quarantine_visible() {
    let directory = scratch_dir("l3");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut metrics = L3Metrics::new(
        &exporter,
        &L3Labels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
            tp_rank: 1,
            engine_role: "null".to_owned(),
        },
    );
    let counts = |pairs: &[(&str, f64)]| -> Vec<(String, f64)> {
        pairs.iter().map(|&(k, v)| (k.to_owned(), v)).collect()
    };
    let io = L3ExecutorSnapshot {
        operations: vec![L3OperationSnapshot {
            kind: "get".to_owned(),
            events: counts(&[
                ("accepted", 2.0),
                ("backend_calls", 1.0),
                ("completed", 2.0),
                ("cancelled_queued", 1.0),
                ("unretired", 1.0),
            ]),
            failed_keys: 2.0,
            operations: counts(&[("queued", 0.0), ("running", 1.0)]),
            bytes: counts(&[("queued", 0.0), ("running", 4096.0)]),
            ..L3OperationSnapshot::default()
        }],
        health_state: "open".to_owned(),
        health_epoch: 3.0,
        unsafe_io: true,
        io_blocked: true,
    };
    let scheduler = L3SchedulerStats {
        operations: 1.0,
        held_blocks: 2.0,
        retained_operations: 1.0,
        retained_host_blocks: 2.0,
        retained_capacity_exhausted: true,
        retained_capacity_warnings: 2.0,
        quarantined: 1.0,
        negative_keys: 1.0,
        wait_timeouts: 1.0,
        pressure_gate_closed: true,
        pressure_bypasses: 3.0,
        pressure_dropped_backup_keys: 7.0,
        overflow_dropped_backup_keys: 2.0,
        unavailable_dropped_backup_keys: 3.0,
        disabled_dropped_backup_keys: 4.0,
        cleanup_dropped_backup_keys: 5.0,
        ..L3SchedulerStats::default()
    };
    // Snapshots are cumulative: exporting one twice adds nothing.
    metrics.record(&io, &scheduler);
    metrics.record(&io, &scheduler);
    drop(metrics);
    let Some(rendered) = render(&directory) else {
        return;
    };
    let rank = [
        ("app_key", ""),
        ("dp_rank", "0"),
        ("engine_role", "null"),
        ("model_name", "m"),
        ("tp_rank", "1"),
    ];
    for (metric, extra, value) in [
        (
            "tokenspeed:l3_io_events_total",
            &[("kind", "get"), ("event", "completed")][..],
            2.0,
        ),
        (
            "tokenspeed:l3_io_events_total",
            &[("kind", "get"), ("event", "unretired")],
            1.0,
        ),
        (
            "tokenspeed:l3_io_keys_total",
            &[("kind", "get"), ("result", "failure")],
            2.0,
        ),
        (
            "tokenspeed:l3_io_buffer_bytes",
            &[("kind", "get"), ("state", "running")],
            4096.0,
        ),
        ("tokenspeed:l3_backend_state", &[], 1.0),
        ("tokenspeed:l3_backend_epoch", &[], 3.0),
        ("tokenspeed:l3_io_quarantined", &[], 1.0),
        ("tokenspeed:l3_io_blocked", &[], 1.0),
        ("tokenspeed:l3_retained_capacity_warnings_total", &[], 2.0),
        ("tokenspeed:l3_pressure_bypasses_total", &[], 3.0),
        ("tokenspeed:l3_pressure_dropped_backup_keys_total", &[], 7.0),
        (
            "tokenspeed:l3_preparation_expirations_total",
            &[("phase", "waiting")],
            1.0,
        ),
        (
            "tokenspeed:l3_dropped_backup_keys_total",
            &[("reason", "pressure")],
            7.0,
        ),
        (
            "tokenspeed:l3_dropped_backup_keys_total",
            &[("reason", "overflow")],
            2.0,
        ),
        (
            "tokenspeed:l3_dropped_backup_keys_total",
            &[("reason", "host_unavailable")],
            3.0,
        ),
        (
            "tokenspeed:l3_dropped_backup_keys_total",
            &[("reason", "write_disabled")],
            4.0,
        ),
        (
            "tokenspeed:l3_dropped_backup_keys_total",
            &[("reason", "cleanup")],
            5.0,
        ),
        (
            "tokenspeed:l3_scheduler_resources",
            &[("resource", "held_blocks")],
            2.0,
        ),
        (
            "tokenspeed:l3_scheduler_resources",
            &[("resource", "retained_operations")],
            1.0,
        ),
        (
            "tokenspeed:l3_scheduler_resources",
            &[("resource", "retained_host_blocks")],
            2.0,
        ),
        (
            "tokenspeed:l3_scheduler_resources",
            &[("resource", "retained_capacity_exhausted")],
            1.0,
        ),
        (
            "tokenspeed:l3_scheduler_resources",
            &[("resource", "pressure_gate_closed")],
            1.0,
        ),
    ] {
        let mut labels: Vec<(&str, &str)> = rank.iter().chain(extra).copied().collect();
        labels.sort_unstable();
        let rendered_labels: Vec<String> = labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        let line = format!("{metric}{{{}}} {value:?}", rendered_labels.join(","));
        assert!(rendered.contains(&line), "no {line} in:\n{rendered}");
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

fn pairs(entries: &[(&str, f64)]) -> Vec<(String, f64)> {
    entries
        .iter()
        .map(|&(name, value)| (name.to_owned(), value))
        .collect()
}

fn l3_metrics(directory: &Path) -> L3Metrics {
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.to_owned()),
        relay_endpoint: None,
    })
    .unwrap();
    L3Metrics::new(
        &exporter,
        &L3Labels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
            tp_rank: 1,
            engine_role: "null".to_owned(),
        },
    )
}

/// An executor snapshot of three kinds, each with one rejected job, where
/// the oldest ages for `get` are `get_ages` (queued, running, completed) and the
/// other kinds hold no job.
fn io_snapshot(get_ages: [f64; 3]) -> L3ExecutorSnapshot {
    let states = ["queued", "running", "completed"];
    let row = |kind: &str, ages: [f64; 3]| L3OperationSnapshot {
        kind: kind.to_owned(),
        events: pairs(&[("accepted", 4.0), ("rejected", 1.0)]),
        operations: pairs(&states.map(|state| (state, 0.0))),
        oldest_age_seconds: pairs(&[
            (states[0], ages[0]),
            (states[1], ages[1]),
            (states[2], ages[2]),
        ]),
        ..L3OperationSnapshot::default()
    };
    L3ExecutorSnapshot {
        operations: vec![
            row("query", [0.0; 3]),
            row("get", get_ages),
            row("put", [0.0; 3]),
        ],
        health_state: "open".to_owned(),
        health_epoch: 1.0,
        unsafe_io: false,
        io_blocked: false,
    }
}

/// The rendered samples for `metric`: their sorted labels and value.
fn samples(rendered: &str, metric: &str) -> Vec<(Vec<(String, String)>, f64)> {
    rendered
        .lines()
        .filter_map(|line| {
            let (labels, value) = line
                .strip_prefix(metric)?
                .strip_prefix('{')?
                .split_once("} ")?;
            let labels = labels
                .split(',')
                .map(|pair| {
                    let (name, value) = pair.split_once('=').unwrap();
                    (name.to_owned(), value.trim_matches('"').to_owned())
                })
                .collect();
            Some((labels, value.parse().unwrap()))
        })
        .collect()
}

fn label<'a>(labels: &'a [(String, String)], name: &str) -> &'a str {
    &labels.iter().find(|(key, _)| key == name).unwrap().1
}

#[test]
fn l3_operation_ages_export_per_kind_and_state_and_reset_once_drained() {
    let directory = scratch_dir("l3-ages");
    let mut metrics = l3_metrics(&directory);
    let scheduler = L3SchedulerStats::default();
    metrics.record(&io_snapshot([1.5, 3.0, 2.5]), &scheduler);
    metrics.record(&io_snapshot([1.5, 3.0, 2.5]), &scheduler);
    let Some(aged) = render(&directory) else {
        return;
    };
    let age = "tokenspeed:l3_io_oldest_operation_age_seconds";
    let series = samples(&aged, age);
    assert_eq!(series.len(), 9, "{aged}");
    for (labels, value) in &series {
        let names: Vec<&str> = labels.iter().map(|(name, _)| name.as_str()).collect();
        // Fixed, low-cardinality labels only.
        assert_eq!(
            names,
            [
                "app_key",
                "dp_rank",
                "engine_role",
                "kind",
                "model_name",
                "state",
                "tp_rank"
            ]
        );
        let expected = match (label(labels, "kind"), label(labels, "state")) {
            ("get", "queued") => 1.5,
            ("get", "running") => 3.0,
            ("get", "completed") => 2.5,
            ("query" | "put", "queued" | "running" | "completed") => 0.0,
            other => panic!("unexpected series {other:?}"),
        };
        assert_eq!(*value, expected, "{labels:?}");
    }
    let accepted = |rendered: &str| -> Vec<f64> {
        samples(rendered, "tokenspeed:l3_io_events_total")
            .into_iter()
            .filter(|(labels, _)| label(labels, "event") == "accepted")
            .map(|(_, value)| value)
            .collect()
    };
    // The same cumulative snapshot, recorded twice, counts once.
    assert_eq!(accepted(&aged), [4.0; 3]);

    metrics.record(&io_snapshot([0.0; 3]), &scheduler);
    let drained = render(&directory).unwrap();
    let series = samples(&drained, age);
    assert_eq!(series.len(), 9);
    assert!(series.iter().all(|(_, value)| *value == 0.0), "{drained}");
    assert_eq!(accepted(&drained), [4.0; 3]);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn disk_samples_export_counter_growth_once_and_current_gauges() {
    let directory = scratch_dir("disk");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut metrics = DiskMetrics::new(
        &exporter,
        &L3Labels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
            tp_rank: 1,
            engine_role: "null".to_owned(),
        },
    );
    let mut scheduler = DiskSchedulerStats {
        operations: 2.0,
        queued_cleanings: 5.0,
        disk_blocks: 40.0,
        written_blocks: 40.0,
        read_blocks: 12.0,
        failed_reads: 1.0,
        dropped_cleanings: 3.0,
        wait_timeouts: 1.0,
        ..DiskSchedulerStats::default()
    };
    let io = DiskExecutorStats {
        queued_write_bytes: 8192.0,
        read_bytes: 49152.0,
        write_bytes: 163840.0,
        ..DiskExecutorStats::default()
    };
    // Totals are cumulative: a repeated sample adds nothing, a grown one
    // adds its growth.
    metrics.record(&scheduler, &io);
    metrics.record(&scheduler, &io);
    scheduler.written_blocks = 44.0;
    scheduler.operations = 0.0;
    metrics.record(&scheduler, &io);
    // Executor threads observe jobs as they report: a read that queued
    // 2 ms of its 30 ms, and a write cancelled before it was issued.
    let jobs = metrics.jobs();
    std::thread::spawn(move || {
        jobs.observe(
            "read",
            true,
            Some(Duration::from_millis(2)),
            Duration::from_millis(30),
        );
        jobs.observe("write", false, None, Duration::from_millis(1));
    })
    .join()
    .unwrap();
    drop(metrics);
    let Some(rendered) = render(&directory) else {
        return;
    };
    let rank = [
        ("app_key", ""),
        ("dp_rank", "0"),
        ("engine_role", "null"),
        ("model_name", "m"),
        ("tp_rank", "1"),
    ];
    for (metric, extra, value) in [
        (
            "tokenspeed:disk_blocks_total",
            &[("direction", "write"), ("result", "success")][..],
            44.0,
        ),
        (
            "tokenspeed:disk_blocks_total",
            &[("direction", "write"), ("result", "skipped")],
            3.0,
        ),
        (
            "tokenspeed:disk_blocks_total",
            &[("direction", "read"), ("result", "success")],
            12.0,
        ),
        (
            "tokenspeed:disk_blocks_total",
            &[("direction", "read"), ("result", "failure")],
            1.0,
        ),
        (
            "tokenspeed:disk_read_expirations_total",
            &[("phase", "waiting")],
            1.0,
        ),
        (
            "tokenspeed:disk_scheduler_resources",
            &[("resource", "operations")],
            0.0,
        ),
        (
            "tokenspeed:disk_scheduler_resources",
            &[("resource", "disk_blocks")],
            40.0,
        ),
        (
            "tokenspeed:disk_io_bytes_total",
            &[("direction", "write")],
            163840.0,
        ),
        ("tokenspeed:disk_actual_bounce_io_bytes_total", &[][..], 0.0),
        (
            "tokenspeed:disk_io_queued_bytes",
            &[("state", "queued_write")],
            8192.0,
        ),
    ] {
        let mut labels: Vec<(&str, &str)> = rank.iter().chain(extra).copied().collect();
        labels.sort_unstable();
        let rendered_labels: Vec<String> = labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        let line = format!("{metric}{{{}}} {value:?}", rendered_labels.join(","));
        assert!(rendered.contains(&line), "no {line} in:\n{rendered}");
    }
    let job_sample = |name: &str, labels: &[&str]| -> Option<f64> {
        rendered
            .lines()
            .find(|line| {
                line.starts_with(&format!("tokenspeed:disk_job_seconds_{name}{{"))
                    && labels.iter().all(|label| line.contains(label))
            })
            .map(|line| line.split_whitespace().nth(1).unwrap().parse().unwrap())
    };
    let (read, write) = ("direction=\"read\"", "direction=\"write\"");
    let (queued, total) = ("stage=\"queued\"", "stage=\"total\"");
    assert_eq!(
        job_sample("bucket", &[read, queued, "le=\"0.0025\""]),
        Some(1.0)
    );
    assert_eq!(
        job_sample("bucket", &[read, total, "le=\"0.025\""]),
        Some(0.0)
    );
    assert_eq!(
        job_sample("count", &[read, total, "outcome=\"success\""]),
        Some(1.0)
    );
    assert_eq!(
        job_sample("count", &[write, total, "outcome=\"failure\""]),
        Some(1.0)
    );
    // A job that issued nothing has no queued sample.
    assert_eq!(job_sample("count", &[write, queued]), None);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn disk_bounce_bytes_exports_zero_once_without_relay_spam_and_tracks_growth() {
    use zeromq::{PullSocket, Socket, SocketRecv};

    let directory = scratch_dir("disk-bounce-relay");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let mut receiver = PullSocket::new();
    let endpoint = runtime
        .block_on(receiver.bind("tcp://127.0.0.1:0"))
        .unwrap()
        .to_string();

    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: Some(endpoint),
    })
    .unwrap();
    let mut metrics = DiskMetrics::new(
        &exporter,
        &L3Labels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
            tp_rank: 1,
            engine_role: "null".to_owned(),
        },
    );
    let scheduler = DiskSchedulerStats::default();
    let mut io = DiskExecutorStats::default();

    // First sample exports `actual_bounce_io_bytes_total` at 0.0; repeated
    // identical samples must emit zero additional relay events for it.
    metrics.record(&scheduler, &io);
    for _ in 0..4 {
        metrics.record(&scheduler, &io);
    }
    if let Some(rendered) = render(&directory) {
        let zero_line = "tokenspeed:disk_actual_bounce_io_bytes_total{app_key=\"\",dp_rank=\"0\",engine_role=\"null\",model_name=\"m\",tp_rank=\"1\"} 0.0";
        assert!(
            rendered.contains(zero_line),
            "no {zero_line} in:\n{rendered}"
        );
    }

    // Non-zero growth exports the delta once, and repeated identical samples
    // remain silent on the relay.
    io.actual_bounce_io_bytes_total = 4096.0;
    metrics.record(&scheduler, &io);
    metrics.record(&scheduler, &io);
    io.actual_bounce_io_bytes_total = 12288.0;
    metrics.record(&scheduler, &io);

    // Emit a sentinel counter update after all samples so the pull loop knows
    // when every preceding relay event has arrived.
    io.failed_jobs = 1.0;
    metrics.record(&scheduler, &io);

    let mut bounce_events = Vec::new();
    loop {
        let msg = runtime.block_on(receiver.recv()).unwrap();
        let frame: Vec<u8> = msg.try_into().unwrap();
        let frames = [frame.into()];
        let mut decoder = ts_wire::msgpack::Decoder::new(&frames);
        assert_eq!(decoder.array_len().unwrap(), 6);
        let _ts = decoder.integer().unwrap();
        let metric = decoder.str().unwrap().to_owned();
        let op = decoder.str().unwrap().to_owned();
        let value = decoder.float().unwrap();
        decoder.skip().unwrap();
        let _weight = decoder.integer().unwrap();
        if metric == "tokenspeed:disk_actual_bounce_io_bytes_total" {
            bounce_events.push((op, value));
        }
        if metric == "tokenspeed:disk_io_failed_jobs_total" {
            break;
        }
    }
    assert_eq!(
        bounce_events,
        vec![
            ("inc".to_owned(), 0.0),
            ("inc".to_owned(), 4096.0),
            ("inc".to_owned(), 8192.0),
        ]
    );
    drop(metrics);
    if let Some(rendered) = render(&directory) {
        let grown_line = "tokenspeed:disk_actual_bounce_io_bytes_total{app_key=\"\",dp_rank=\"0\",engine_role=\"null\",model_name=\"m\",tp_rank=\"1\"} 12288.0";
        assert!(
            rendered.contains(grown_line),
            "no {grown_line} in:\n{rendered}"
        );
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn l3_current_namespace_blocking_changes_without_erasing_historical_quarantine() {
    let directory = scratch_dir("l3-current-namespace");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut metrics = L3Metrics::new(
        &exporter,
        &L3Labels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
            tp_rank: 0,
            engine_role: "null".to_owned(),
        },
    );
    let mut io = L3ExecutorSnapshot {
        health_state: "healthy".to_owned(),
        unsafe_io: true,
        io_blocked: true,
        ..L3ExecutorSnapshot::default()
    };
    let value = |text: &str, name: &str| -> Option<f64> {
        text.lines()
            .find(|line| line.starts_with(&format!("{name}{{")))
            .and_then(|line| line.split_whitespace().nth(1))
            .map(|number| number.parse().unwrap())
    };
    for (round, blocked) in [true, false, true].into_iter().enumerate() {
        io.io_blocked = blocked;
        metrics.record(&io, &L3SchedulerStats::default());
        let Some(rendered) = render(&directory) else {
            std::fs::remove_dir_all(&directory).unwrap();
            return;
        };
        assert_eq!(
            value(&rendered, "tokenspeed:l3_io_quarantined"),
            Some(1.0),
            "{round}"
        );
        assert_eq!(
            value(&rendered, "tokenspeed:l3_io_blocked"),
            Some(f64::from(u8::from(blocked))),
            "{round}"
        );
        // Backend cooldown is independent of unsafe-prefix isolation.
        assert_eq!(
            value(&rendered, "tokenspeed:l3_backend_state"),
            Some(0.0),
            "{round}"
        );
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn a_relay_message_is_the_python_event_array() {
    let event = MetricEvent {
        timestamp_ns: 1_700_000_000_123_456_789,
        metric: "tokenspeed:kv_transfer_timeouts_total".to_owned(),
        operation: "inc",
        value: 1.0,
        labels: vec![
            ("model_name".to_owned(), "m".to_owned()),
            ("app_key".to_owned(), String::new()),
            ("stage".to_owned(), "bootstrapping".to_owned()),
        ],
        weight: 1,
    };
    let expected = std::fs::read_to_string(fixtures().join("relay_event.hex")).unwrap();
    let encoded: String = event
        .encode()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(encoded, expected.trim());
}

#[test]
fn peer_prediction_error_pairs_samples_and_omits_missing_predictions() {
    let directory = scratch_dir("peer-estimates");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".into(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    engine.peer.increment("landed_tokens", 8);
    engine.peer.decision("lookup_miss");
    engine
        .peer
        .unreused_tokens("landing_ready_hold_expired", 64);
    let completed = engine.peer.queue_read("a".into(), 0, 64);
    let completed_rank1 = engine.peer.queue_read("a".into(), 1, 32);
    let cancelled = engine.peer.queue_read("a".into(), 0, 128);
    completed.finish(
        std::time::Instant::now(),
        std::time::Duration::from_millis(200),
        16,
        8,
        true,
    );
    completed_rank1.finish(
        std::time::Instant::now(),
        std::time::Duration::from_millis(100),
        0,
        0,
        true,
    );
    drop(cancelled);
    let failed = engine.peer.queue_read("a".into(), 0, 256);
    failed.finish(
        std::time::Instant::now(),
        std::time::Duration::ZERO,
        192,
        0,
        false,
    );
    engine.peer.usage(Some(10), 14, "used");
    engine.peer.usage(None, 5, "used");
    engine.peer.usage(Some(8), 0, "missed");
    let Some(text) = render(&directory) else {
        return;
    };
    assert!(text.lines().any(|line| {
        line.starts_with("tokenspeed:peer_decisions_total{")
            && line.contains(r#"reason="lookup_miss""#)
            && line.ends_with(" 1.0")
    }));
    assert!(!text.contains("tokenspeed:peer_holder_events_total"));
    assert!(!text.contains("tokenspeed:peer_read_bytes_total"));
    assert!(text.lines().any(|line| {
        line.starts_with("tokenspeed:peer_unreused_tokens_total{")
            && line.contains(r#"reason="landing_ready_hold_expired""#)
            && line.ends_with(" 64.0")
    }));
    for (tier, expected) in [("host", 16.0), ("disk", 8.0), ("device", 72.0)] {
        let lines: Vec<_> = text
            .lines()
            .filter(|line| {
                line.starts_with("tokenspeed:peer_read_source_bytes_total{")
                    && line.contains(&format!("source_tier=\"{tier}\""))
            })
            .collect();
        assert_eq!(lines.len(), 1, "source_bytes must aggregate across members");
        assert!(!lines[0].contains("member="));
        assert_eq!(
            lines[0]
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<f64>()
                .unwrap(),
            expected
        );
    }
    let read_ok_lines: Vec<_> = text
        .lines()
        .filter(|line| {
            line.starts_with("tokenspeed:peer_shard_seconds_count{")
                && line.contains(r#"stage="read""#)
                && line.contains(r#"outcome="ok""#)
        })
        .collect();
    assert_eq!(
        read_ok_lines.len(),
        1,
        "peer_shard_seconds must aggregate across members"
    );
    assert!(!read_ok_lines[0].contains("member="));
    assert!(read_ok_lines[0].ends_with(" 2.0"));
    for (name, outcome, expected) in [
        ("peer_estimation_error_tokens_sum", "used", -4.0),
        ("peer_estimation_error_tokens_count", "used", 1.0),
        ("peer_estimation_error_tokens_sum", "missed", 8.0),
        ("peer_consumed_tokens_sum", "", 19.0),
        ("peer_consumed_tokens_count", "", 3.0),
        ("peer_outstanding_read_bytes", "", 0.0),
        ("peer_scheduler_events_total", "", 8.0),
    ] {
        let line = text
            .lines()
            .find(|l| {
                l.starts_with(&format!("tokenspeed:{name}{{"))
                    && (outcome.is_empty() || l.contains(&format!("outcome=\"{outcome}\"")))
            })
            .unwrap();
        assert_eq!(
            line.split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<f64>()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn host_state_recovery_gain_is_independent_of_loaded_kv_tokens() {
    let directory = scratch_dir("recovery-gain");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    engine.record_prefix_hits(128, 96, 0, 0);
    engine.record_prefix_recovery(64, 16);
    engine.record_prefix_recovery(0, 0);
    let Some(text) = render(&directory) else {
        return;
    };
    assert!(text.contains("tokenspeed:prefix_host_gain_tokens_total{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 64.0"), "{text}");
    assert!(text.contains("tokenspeed:prefix_unresumable_kv_tokens_total{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 16.0"), "{text}");
}

#[test]
fn gds_totals_are_exported_once_and_watermark_can_reset_on_clear() {
    let directory = scratch_dir("gds");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    let stats = ts_metrics::GdsStats {
        evicted_units: 3,
        retention_rejections: 2,
        fallback_units: 4,
        watermark: 1.25,
        host_watermark: 2.5,
        logical_evictions: 5,
        host_copies_reserved: 7,
        host_copy_rejections: 11,
        host_clean_copies_released: 13,
        disk_route_losses: 17,
        disk_recoverable_units: 3,
        checkpoint_planned: 3,
        checkpoint_allocated: 2,
        checkpoint_materialized: 2,
        checkpoint_published: 1,
        checkpoint_cancelled: 1,
        checkpoint_extra_blocks: 4,
        checkpoint_chunk_end_fallbacks: 1,
        checkpoint_fresh_rejected: 1,
        checkpoint_rejected_extra_blocks: 2,
        checkpoint_rejected_unmeasured: 1,
        committed_plans: 2,
        planning_nanoseconds: 500_000_000,
        ready_units: 7,
        device_ready_units: 5,
        pending_units: 2,
        broken_units: 1,
        dependency_points: 10,
        dependency_ranges: 20,
        dependency_leaves: 30,
        ..Default::default()
    };
    engine.record_gds_evictions(stats);
    engine.record_gds_evictions(stats);
    engine.record_gds_evictions(ts_metrics::GdsStats {
        watermark: 0.0,
        host_watermark: 0.0,
        ..stats
    });
    let Some(text) = render(&directory) else {
        return;
    };
    for (outcome, count) in [
        ("evicted_units", 3),
        ("retention_rejections", 2),
        ("fallback_units", 4),
        ("logical_evictions", 5),
        ("host_copies_reserved", 7),
        ("host_copy_rejections", 11),
        ("host_clean_copies_released", 13),
        ("disk_route_losses", 17),
        ("committed_plans", 2),
    ] {
        assert!(text.contains(&format!("tokenspeed:gds_outcomes_total{{app_key=\"\",dp_rank=\"0\",model_name=\"m\",outcome=\"{outcome}\"}} {count}.0")), "{text}");
    }
    for (event, count) in [
        ("planned", 3),
        ("allocated", 2),
        ("materialized", 2),
        ("published", 1),
        ("cancelled", 1),
        ("extra_blocks", 4),
        ("chunk_end_fallbacks", 1),
        ("fresh_rejected", 1),
        ("rejected_extra_blocks", 2),
        ("rejected_unmeasured", 1),
    ] {
        assert!(text.contains(&format!("tokenspeed:checkpoint_events_total{{app_key=\"\",dp_rank=\"0\",event=\"{event}\",model_name=\"m\"}} {count}.0")), "{text}");
    }
    assert!(
        text.contains(
            "tokenspeed:gds_plan_seconds_total{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 0.5"
        ),
        "{text}"
    );
    for (state, count) in [
        ("ready", 7),
        ("device_ready", 5),
        ("pending", 2),
        ("disk_recoverable", 3),
        ("broken", 1),
    ] {
        assert!(text.contains(&format!("tokenspeed:gds_recovery_units{{app_key=\"\",dp_rank=\"0\",model_name=\"m\",state=\"{state}\"}} {count}.0")), "{text}");
    }
    for (kind, count) in [("points", 10), ("ranges", 20), ("leaves", 30)] {
        assert!(text.contains(&format!("tokenspeed:gds_dependency_metadata{{app_key=\"\",dp_rank=\"0\",kind=\"{kind}\",model_name=\"m\"}} {count}.0")), "{text}");
    }
    assert!(
        text.contains("tokenspeed:gds_watermark{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 0.0"),
        "{text}"
    );
    assert!(
        text.contains(
            "tokenspeed:gds_host_watermark{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 0.0"
        ),
        "{text}"
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn physical_release_samples_distinguish_slots_parents_groups_and_tiers() {
    let directory = scratch_dir("cache-releases");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let mut engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    let samples = vec![
        ts_metrics::CacheReleaseStats {
            group_id: 0,
            host: false,
            child_slots: 2,
            parents: 1,
        },
        ts_metrics::CacheReleaseStats {
            group_id: 0,
            host: true,
            child_slots: 3,
            parents: 2,
        },
        ts_metrics::CacheReleaseStats {
            group_id: 1,
            host: false,
            child_slots: 1,
            parents: 0,
        },
    ];
    engine.record_cache_releases(samples.clone());
    // A reordered sample is still the same cumulative observation.
    engine.record_cache_releases(samples.into_iter().rev().collect());
    let Some(text) = render(&directory) else {
        return;
    };
    for (group, tier, unit, count) in [
        (0, "device", "child_slots", 2),
        (0, "device", "parents", 1),
        (0, "host", "child_slots", 3),
        (0, "host", "parents", 2),
        (1, "device", "child_slots", 1),
    ] {
        assert!(text.contains(&format!("tokenspeed:cache_releases_total{{app_key=\"\",dp_rank=\"0\",group=\"{group}\",model_name=\"m\",tier=\"{tier}\",unit=\"{unit}\"}} {count}.0")), "{text}");
    }
    assert!(!text.contains("group=\"1\",model_name=\"m\",tier=\"device\",unit=\"parents\""));
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn classified_samples_keep_video_separate_from_images_and_text() {
    use ts_metrics::{RequestMedia, RequestMetricKind};
    let directory = scratch_dir("request-media");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    for (media, value) in [
        (RequestMedia::Text, 1.0),
        (RequestMedia::Multimodal, 2.0),
        (RequestMedia::Video, 3.0),
    ] {
        for kind in [
            RequestMetricKind::Ttft,
            RequestMetricKind::Tpot,
            RequestMetricKind::PromptTokens,
        ] {
            engine.observe_classified_request(kind, value, media);
        }
    }
    let text = render(&directory).expect("prometheus_client is required for this test");
    for (label, value) in [("text", 1), ("multimodal", 2), ("video", 3)] {
        for metric in ["ttft_seconds", "tpot_seconds", "prompt_tokens"] {
            assert!(text.contains(&format!("tokenspeed:classified_{metric}_sum{{app_key=\"\",dp_rank=\"0\",model_name=\"m\",request_type=\"{label}\"}} {value}.0")), "{text}");
            assert!(text.contains(&format!("tokenspeed:classified_{metric}_count{{app_key=\"\",dp_rank=\"0\",model_name=\"m\",request_type=\"{label}\"}} 1.0")), "{text}");
        }
    }
    for value in [0.003, 0.009] {
        engine.observe_classified_request(RequestMetricKind::Tpot, value, RequestMedia::Text);
    }
    let text = render(&directory).unwrap();
    for (bound, count) in [("0.002", 0), ("0.005", 1), ("0.01", 2)] {
        assert!(text.contains(&format!(
            "tokenspeed:classified_tpot_seconds_bucket{{app_key=\"\",dp_rank=\"0\",le=\"{bound}\",model_name=\"m\",request_type=\"text\"}} {count}.0"
        )), "{text}");
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn completed_forward_counts_separate_mixed_rows_and_ignore_idle_padding() {
    let directory = scratch_dir("completed-forwards");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    metrics.record_target_forward_dispatch();
    metrics.record_target_forward_dispatch();
    metrics.record_forward_completed(2, 0, 4096);
    metrics.record_forward_completed(1, 3, 128);
    metrics.record_forward_completed(0, 5, 0);
    metrics.record_forward_completed(0, 0, 0);
    let text = render(&directory).expect("Prometheus rendering is required for this test");
    let value = |name: &str, phase: Option<&str>| -> f64 {
        text.lines()
            .find(|line| {
                line.starts_with(&format!("{name}{{"))
                    && phase.is_none_or(|phase| line.contains(&format!("phase=\"{phase}\"")))
            })
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };
    assert_eq!(
        value(
            "tokenspeed:completed_forward_batches_total",
            Some("prefill")
        ),
        2.0
    );
    assert_eq!(
        value(
            "tokenspeed:completed_forward_requests_total",
            Some("prefill")
        ),
        3.0
    );
    assert_eq!(
        value("tokenspeed:completed_forward_batches_total", Some("decode")),
        2.0
    );
    assert_eq!(
        value(
            "tokenspeed:completed_forward_requests_total",
            Some("decode")
        ),
        8.0
    );
    assert_eq!(
        value("tokenspeed:computed_prefill_tokens_total", None),
        4224.0
    );
    assert_eq!(
        value("tokenspeed:target_forward_dispatches_total", None),
        2.0
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn host_cache_occupancy_replaces_gauges_and_reports_empty_pool() {
    let directory = scratch_dir("host-cache-occupancy");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".into(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    for expected in [[100, 20, 6500, 1000], [100, 100, 0, 0], [0, 0, 0, 0]] {
        metrics.record_host_cache_blocks(expected[0], expected[1], expected[2], expected[3]);
        let text = render(&directory).expect("Prometheus rendering is required for this test");
        for (state, count) in ["total", "free", "cached", "pinned"]
            .into_iter()
            .zip(expected)
        {
            let metric = if matches!(state, "total" | "free") {
                "tokenspeed:host_cache_blocks{"
            } else {
                "tokenspeed:host_cache_entries{"
            };
            let line = text
                .lines()
                .find(|line| {
                    line.starts_with(metric) && line.contains(&format!("state=\"{state}\""))
                })
                .unwrap();
            let value: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            assert_eq!(value, f64::from(count));
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn prefill_execution_time_reports_total_and_configured_new_token_buckets() {
    let directory = scratch_dir("prefill-exec-buckets");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    )
    .with_prefill_execution_time_new_tokens_buckets(vec![16384, 1024, 16384, 4096]);

    engine.observe_prefill_execution_time(f64::NAN, 100);
    engine.observe_prefill_execution_time(-0.1, 100);
    engine.observe_prefill_execution_time(0.1, 0);
    engine.observe_prefill_execution_time(0.2, 1024);
    engine.observe_prefill_execution_time(0.4, 1025);
    engine.observe_prefill_execution_time(0.8, 16384);
    engine.observe_prefill_execution_time(1.6, 16385);

    let text = render(&directory).expect("Prometheus rendering is required for this test");
    assert!(
        text.contains(
            "tokenspeed:prefill_execution_time_seconds_count{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 5.0"
        ),
        "{text}"
    );
    for (bucket, expected_count) in [
        ("le_1024", "2.0"),
        ("le_4096", "1.0"),
        ("le_16384", "1.0"),
        ("gt_16384", "1.0"),
    ] {
        assert!(
            text.contains(&format!(
                "tokenspeed:prefill_execution_time_by_new_tokens_seconds_count{{app_key=\"\",dp_rank=\"0\",model_name=\"m\",new_tokens_bucket=\"{bucket}\"}} {expected_count}"
            )),
            "{text}"
        );
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn prefill_execution_time_omits_bucket_series_when_unconfigured() {
    let directory = scratch_dir("prefill-exec-unbucketed");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let engine = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    );
    engine.observe_prefill_execution_time(0.25, 2048);

    let text = render(&directory).expect("Prometheus rendering is required for this test");
    assert!(
        text.contains(
            "tokenspeed:prefill_execution_time_seconds_count{app_key=\"\",dp_rank=\"0\",model_name=\"m\"} 1.0"
        ),
        "{text}"
    );
    assert!(
        !text.contains("tokenspeed:prefill_execution_time_by_new_tokens_seconds"),
        "{text}"
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
#[should_panic(expected = "bucket bounds must be positive")]
fn prefill_execution_time_rejects_zero_bucket_bound() {
    let directory = scratch_dir("prefill-exec-zero-bound");
    let exporter = Exporter::new(&MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let _ = EngineMetrics::new(
        &exporter,
        &EngineLabels {
            model_name: "m".to_owned(),
            app_key: String::new(),
            dp_rank: 0,
        },
    )
    .with_prefill_execution_time_new_tokens_buckets(vec![0, 1024]);
}
