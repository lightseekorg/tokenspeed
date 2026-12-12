# L3 cache tier observability

With `--enable-metrics`, the `prometheus` reporter, and a configured
`--kvstore-storage-backend` option, every engine rank exports the Mooncake
Store L3 tier's metrics on the node's `/metrics` endpoint
([Prometheus metrics](../configuration/observability.md#prometheus-metrics)). This
page explains what the series mean and how to alert on them. The design is in
[asynchronous L3](../design/async-l3-cache.md).

## How the values are sampled

The engine's event loop reads the executor's counters under its lock and
writes them out at most once a second, and whenever storage turns pending or
idle. Reading them makes no store call and reads the backend's health state
without taking its recovery probe, so a scrape never waits for storage I/O.
L3 adds no HTTP endpoint. Because the event loop writes the values, a stalled
loop leaves the last ones in place: pair these alerts with the scrape's `up`
and the engine's request metrics.

## Labels and scope

The `tokenspeed:l3_*` executor and scheduler series carry `model_name`,
`app_key`, `dp_rank`, `tp_rank`, and `engine_role`, plus at most two
fixed labels: `kind` (`query`, `get`,
`put`), `state` (`queued`, `running`, `completed`), `event`, `result`,
`stage`, `resource`, `phase`, or `reason`. No request ID, object key, or other
unbounded value becomes a label. The `tokenspeed:prefix_*` counters instead
carry only `model_name`, `app_key`, and `dp_rank`; they have no TP-rank or
engine-role label.

The series come from two owners, and they aggregate differently:

| Owner | Series | Across attention-TP ranks |
| --- | --- | --- |
| The rank's executor: its own shard of the I/O | `tokenspeed:l3_io_*`, `tokenspeed:l3_backend_state`, `tokenspeed:l3_backend_epoch` | Each rank reports its own work and health; sum the counters for a replica total |
| The scheduler, mirrored on every TP rank | `tokenspeed:l3_scheduler_resources`, `tokenspeed:l3_preparation_expirations_total`, `tokenspeed:l3_pressure_bypasses_total`, `tokenspeed:l3_pressure_dropped_backup_keys_total`, `tokenspeed:l3_dropped_backup_keys_total`, `tokenspeed:l3_retained_capacity_warnings_total` | Every rank reports the same value: use `max without (tp_rank)`, never `sum` |

`tokenspeed:l3_io_operations` counts this rank's executor jobs;
`tokenspeed:l3_scheduler_resources{resource="operations"}` counts the
scheduler's tickets, which also include Ready holds and quarantined
operations after the executor finished them.

## Operation age

`tokenspeed:l3_io_oldest_operation_age_seconds` is, for each
operation kind and state, the time since the oldest job now in that state
was submitted to this rank's executor, on its monotonic clock; it is 0 when
the state holds no job.

- `queued`: waiting for a worker.
- `running`: a store call in progress. A job whose request was cancelled
  stays here until the store call returns. A GET or PUT call can still access
  its Host memory; a QUERY has no Host payload.
- `completed`: finished, including rejected and cancelled queued jobs, but
  not yet collected by the event loop. The gauge returns to 0 when no
  completed jobs remain.

All three count from submission, not from entering the state. The gauges
include retained jobs from older cache generations. The scheduler compares
its pressure age with `operation_high_age_ms` and `operation_low_age_ms`.
That age uses only unfinished jobs in the current generation, so an older
running job can dominate a gauge without closing current-generation
pressure admission. A running age well past `wait_timeout_ms` means a
store call that has not returned: its request may already have fallen back
to recomputation, but the job still holds its operation credit and, for a
GET or PUT, its Host references. A high `completed` age can also come from
a slow call that has just finished; it is not the time spent waiting for
collection. Check completed-job counts, request progress, and
event-loop health before attributing persistent old completions to a polling
backlog.

The age gauge reports the oldest job only. The cumulative
`tokenspeed:l3_io_seconds_total{stage=~"queue|backend"}` gives mean times
through `rate()`, such as the mean store call:

```promql
sum without (kind, stage) (rate(tokenspeed:l3_io_seconds_total{stage="backend"}[5m]))
  / sum without (kind, event) (rate(tokenspeed:l3_io_events_total{event="backend_calls"}[5m]))
```

No L3 series gives latency percentiles.

## Bytes and hits

Three quantities are easy to confuse:

- `tokenspeed:l3_io_adapter_bytes_total` counts payload bytes the store
  adapter reported successful on this rank. It includes PUTs of objects that
  already existed and GETs whose request had detached. It is not network
  traffic; use the store's own transport metrics for that.
- `tokenspeed:prefix_l3_hit_tokens_total`, one series per DP rank, counts
  the tokens covered by keys that storage queries found, once per cache
  group. It shows what L3 could offer, not what admission reused.
- Prefix reuse that admission actually used is in
  `tokenspeed:prefix_host_hit_tokens_total`, which counts L2 and
  L3-supplied tokens together.

## L3 health signals and serving readiness

These states are independent, and each needs a different response:

| Signal | Meaning | Recovery |
| --- | --- | --- |
| `tokenspeed:l3_backend_state` 1 (open) or 2 (half-open) | Store calls failed. The executor refuses jobs (`tokenspeed:l3_io_events_total{event="rejected"}`) for `recovery_interval_ms`, then lets one probe call through | Automatic, once a probe succeeds. A probe needs a job, so an idle rank stays open |
| `tokenspeed:l3_io_quarantined` 1, `tokenspeed:l3_scheduler_resources{resource="quarantined"}` above 0 | Historical native retirement is unproven and old Host references remain held; this does not identify whether the active namespace accepts work | Plan a process restart when retained capacity becomes insufficient |
| `tokenspeed:l3_io_blocked` 1 | The active namespace cannot accept new native work safely | An explicit `flush_cache` (see [RL weight updates](../configuration/weight-updates.md#rl-weight-updates)) can isolate a fresh generation; old references stay held until retirement is proven or the process restarts |
| `tokenspeed:l3_scheduler_resources{resource="pressure_gate_closed"}` 1 | Queue depth, queued bytes, or operation age reached a high watermark. New requests skip L3 preparation (`tokenspeed:l3_pressure_bypasses_total`) and backups are dropped | Automatic, once every observation is at or below its low watermark |

None of these is a readiness signal. Under `ts serve` the gateway (SMG)
decides whether an engine serves traffic; a degraded or quarantined L3 tier
can still serve from the Device and Host caches and by recomputing prefill
within the remaining capacity. Use gateway readiness and request health to
decide routing, rather than treating cache-tier health as serving readiness.
For quarantine, plan a drained process restart when retained capacity limits
L3 work. Watch
`tokenspeed:l3_scheduler_resources{resource=~"retained_operations|retained_host_blocks|retained_capacity_exhausted"}`
and `tokenspeed:l3_retained_capacity_warnings_total`.

## Alerts

The [example L3 alert rules](https://github.com/lightseekorg/tokenspeed/blob/main/examples/monitoring/tokenspeed-l3-alerts.yaml)
use only the series documented on this page. Their thresholds assume the
default [`async` settings](../configuration/cache-tiers.md#asynchronous-settings);
scale them with your `wait_timeout_ms` and watermarks.

The example rules fire the following alerts:

| Alert | Trigger condition | Severity |
| --- | --- | --- |
| `TokenSpeedL3OperationStuck` | A queued or running age stays above 30 s for 5 minutes | warning |
| `TokenSpeedL3CompletionsUndelivered` | A completed age stays above 30 s for 5 minutes | warning |
| `TokenSpeedL3Quarantined` | A rank or the scheduler reports quarantine for 1 minute | critical |
| `TokenSpeedL3BackendUnavailable` | The backend stays open or half-open while the executor rejects jobs and the active namespace is not blocked, for 10 minutes | warning |
| `TokenSpeedL3PressureGateClosed` | The pressure gate stays closed while requests bypass L3, for 10 minutes | warning |

The `ts-metrics` crate's exporter tests check metric names, label values,
counter growth, and gauge reset behavior.

The Prometheus rule tests check firing delays, the age threshold, idle
traffic suppression, active-blocking suppression, a new-generation backend
outage despite historical quarantine, and deduplication of mirrored TP reports.
Run them from the repository root with `promtool`:

```bash
promtool check rules examples/monitoring/tokenspeed-l3-alerts.yaml
promtool test rules examples/monitoring/tokenspeed-l3-alerts.test.yaml
```
