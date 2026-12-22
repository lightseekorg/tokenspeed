# Metric output plugins

Metric output plugins receive the observations already collected by TokenSpeed.
They adapt those observations to an external monitoring service and own their
delivery mechanism. They do not replace metric definitions, request timing, or
rank selection. Prometheus remains the default and retains its native aggregation
and `/metrics` endpoint.

Use this document to package, register, and select an output plugin, and to look
up the event and lifecycle contracts that its destination adapter must implement.

## Prerequisites

Before you integrate a plugin, make sure that you have:

- A working TokenSpeed engine launch command and permission to install a Python
  package in the environment used by every participating node.
- A Python package for your plugin and the monitoring service's endpoint,
  credentials, and destination SDK, if required.
- The reporter name and configuration fields that your package will support.
  The examples use `example_output`, `endpoint`, and `queue_size`; replace these
  values with your plugin's registered name and settings.

For metric definitions, engine roles, and the Prometheus endpoint, see
[server observability](configuration/server.md#observability).

## Register creation callbacks

The metrics API version is independent of the model plugin API. Check the
metrics API version before registration, and declare the compatible TokenSpeed
versions in the package's dependencies. A package entry point can register more
than one output name.

The following example registers one output without launcher-owned shared
resources:

1. In `example_metrics/adapter.py`, validate the plugin settings and construct
   the destination sink. This example requires `endpoint` and a positive integer
   `queue_size`, rejects unsupported settings, and defers importing the
   destination adapter until TokenSpeed creates a sink. Replace `HttpMetricSink`
   with your destination adapter and adjust the validation to its settings.

   ```python
   def validate_config(config):
       unknown = set(config) - {"endpoint", "queue_size"}
       if unknown:
           raise ValueError(f"Unsupported settings: {sorted(unknown)}")

       endpoint = config.get("endpoint")
       queue_size = config.get("queue_size")
       if not isinstance(endpoint, str) or not endpoint:
           raise ValueError("endpoint must be a nonempty string")
       if type(queue_size) is not int or queue_size <= 0:
           raise ValueError("queue_size must be a positive integer")

       return {"endpoint": endpoint, "queue_size": queue_size}


   def create_sink(producer_config):
       from example_metrics.http_sink import HttpMetricSink

       return HttpMetricSink(
           endpoint=producer_config["endpoint"],
           queue_size=producer_config["queue_size"],
       )
   ```

   The validation callback returns a new JSON object. The factory creates the
   sink only when a producer process requests it. Implement the sink according
   to the [event semantics](#event-semantics) and
   [asynchronous delivery and shutdown](#asynchronous-delivery-and-shutdown)
   contracts in this document.

2. In `example_metrics/__init__.py`, publish the factories through the runtime
   plugin API:

   ```python
   def register():
       from tokenspeed.runtime.metrics.registry import (
           METRIC_REPORTER_API_VERSION,
           register_metric_reporter,
       )
       from example_metrics.adapter import create_sink, validate_config

       if METRIC_REPORTER_API_VERSION != 1:
           raise RuntimeError("Unsupported metric reporter API")

       register_metric_reporter(
           "example_output",
           validate=validate_config,
           create_sink=create_sink,
           start_node=None,
           override=False,
       )
   ```

   TokenSpeed calls `register` once per process during plugin discovery.
   Registration declares factories only; it must not start threads or acquire
   external resources. Pass `start_node=None` explicitly when the output needs
   no shared node resource. In this case, the normalized configuration becomes
   the producer configuration directly, and `create_sink` can construct the
   plugin's SDK adapter in each producer process.

### Registration arguments

The `register_metric_reporter` function accepts the following arguments:

| Argument | Contract |
| --- | --- |
| `name` | A nonempty, unpadded reporter name used by `--metrics-reporters`. The name `prometheus` is reserved. |
| `validate(config)` | Validate and normalize settings without creating resources. Reject unsupported arguments. Return a JSON object. |
| `create_sink(producer_config)` | Create one process-local `MetricEventSink`, reused by its collectors. |
| `start_node(config)` | Create launcher-owned resources shared by the node, or pass `None` when no shared resource is needed. Return a `MetricNodeSession` with `producer_config` and `close(timeout)` when used. |
| `override` | Pass `True` to replace an existing registration. Registering an existing name with `override=False` fails. |

Use only JSON values in `producer_config`, including finite floating-point
numbers and string object keys. TokenSpeed validates and independently copies
both configuration results before passing them to another process.

Failed plugin registration rolls back its metric registrations along with its
other runtime registrations. A selected plugin that fails registration or is
disabled through `TOKENSPEED_DISABLE_PLUGINS` causes an unknown-reporter startup
error rather than silently dropping the requested output.

## Discovery and selection

Publish the package with an ordinary Python runtime plugin entry point, install
it on every participating node, and then select its registered reporter name.
Installation makes an output available; selection enables it.

1. In the package's `pyproject.toml`, declare the entry point. Replace the
   `example_metrics` entry-point name and module with your package's names, and
   keep `register` aligned with the registration function:

   ```toml
   [project.entry-points."tokenspeed.plugins"]
   example_metrics = "example_metrics:register"
   ```

   TokenSpeed discovers installed entry points in the `tokenspeed.plugins` group
   and calls the target registration function once per process.

2. In the Python environment used by every participating node, install the
   package. Replace `/path/to/example-metrics` with your package directory or
   distribution:

   ```bash
   python3 -m pip install /path/to/example-metrics
   ```

3. To verify discovery without starting the engine or creating a sink, load the
   installed plugins and inspect the registered validation callback:

   ```bash
   python3 - <<'PY'
   from tokenspeed.runtime.metrics.registry import (
       ensure_metric_reporters_loaded,
       get_metric_reporter,
   )

   ensure_metric_reporters_loaded()
   reporter = get_metric_reporter("example_output")
   print(reporter.validate.__name__)
   PY
   ```

   The command prints `validate_config`. An `Unknown metric reporter` error
   means that the entry point was not installed in this environment, plugin
   loading was disabled, or registration failed.

4. Create `/etc/tokenspeed/metrics.json` with an object for each selected
   external reporter. Replace the endpoint with your monitoring service's ingest
   URL and set the queue size supported by your adapter:

   ```json
   {
     "example_output": {
       "endpoint": "https://metrics.example.com/ingest",
       "queue_size": 10000
     }
   }
   ```

   The configuration file maps external reporter names to plugin-specific
   settings. An external output without a configuration entry receives an empty
   object; the example adapter rejects that object because it requires both
   settings. Configure Prometheus with its existing command-line flags, not this
   file.

5. Add the following arguments to your existing engine command. Keep the
   `prometheus` selection to retain its aggregated `/metrics` endpoint alongside
   the external output:

   ```bash
   --enable-metrics \
   --metrics-reporters prometheus \
   --metrics-reporters example_output \
   --metrics-reporter-config /etc/tokenspeed/metrics.json
   ```

   If you omit the `prometheus` selection and select only external outputs,
   TokenSpeed does not start a Prometheus endpoint.

6. Start the engine with the updated command and send inference traffic. Confirm
   that startup completes without unknown-reporter or configuration errors, and
   that the monitoring service receives TokenSpeed metric observations after
   traffic arrives. If you retained Prometheus, also confirm that the bound
   `/metrics` endpoint returns Prometheus text; startup logs contain its bound
   address.

### Selection and configuration behavior

The following rules apply when TokenSpeed prepares metrics:

| Configuration | Behavior |
| --- | --- |
| `--enable-metrics` without `--metrics-reporters` | Selects Prometheus only, preserving the default behavior. |
| Metrics disabled | Creates no output plugin resources. |
| Selected external output without a configuration entry | Passes an empty object to `validate(config)`. |
| Unknown selected reporter | Fails startup. |
| Duplicate JSON keys | Fails startup. |
| Configuration for an unselected output | Fails startup. |
| Invalid plugin settings | Fails startup. |
| A `prometheus` entry in the JSON file | Fails startup; use the existing Prometheus command-line flags instead. |

## Headless launcher relay

The headless launcher's metrics relay uses a standalone Python entry point so it
does not re-import the engine's main module. The launcher passes a snapshot of
its `sys.path` list and the entry-point targets of successfully loaded plugins
that registered the selected reporters. The relay restores that list, registers
those plugins in the same order, creates its sinks, and binds the event socket
before acknowledging readiness. Unrelated model and kernel plugins are not
discovered again. A lightweight reporter plugin can keep model dependencies out
of its registration callback.

Configuration preparation and other producers still perform normal discovery,
including its loading lock and rollback behavior. Only the isolated relay replays
the launcher's selections. Missing reporters remain startup errors. Relay startup
failure still fails the launcher before GPU workers start. Shutdown drains sinks
within its budget and terminates an unresponsive relay, including on normal
launcher exit.

## Event semantics

`MetricEvent`, `MetricEventSink`, `MetricNodeSession`, and `MetricConfig` are
defined in `tokenspeed.runtime.metrics.events`. A sink implements `emit(event)`
and `close(timeout)`. Neither method requires inheriting a base class.

### Event fields

| Event field | Type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | `int` | Observation wall-clock timestamp in Unix nanoseconds. |
| `metric` | `str` | Existing metric name, including the counter `_total` suffix. |
| `operation` | `inc`, `set`, or `observe` | Counter increment, gauge assignment, or histogram observation. |
| `value` | `float` | Counter delta, current gauge value, or histogram observation, in the metric's documented unit. |
| `labels` | `dict[str, str]` | Labels supplied by the collection point. |
| `weight` | `int` | Observation multiplicity; defaults to `1` and is `1` for `inc` and `set`. |

Treat the event and its labels as read-only and retain a stable snapshot before
returning from `emit`. An `observe` event with value 0.01 and weight 3 contributes
three samples of 0.01: a count of 3 and a sum of 0.03. Preserve this weight when
adapting a destination SDK. It does not recover per-token timing that the
collector never measured.

Events are observations before reporter aggregation, not cumulative Prometheus
snapshots, request summaries, or request payload logs. Labels and collection
ranks retain their existing meanings; a plugin must not independently discard
every nonzero global rank. Request metrics from the client's side (time to
first token, end-to-end latency) are the frontend's, not the engine's. For metric
definitions and engine roles, see
[server observability](configuration/server.md#observability).

### Output token latency

For `tokenspeed:time_per_output_token_seconds` and
`tokenspeed:classified_tpot_seconds`, the engine sends one event per nonempty
chunk after the first. Its value is the elapsed seconds divided by the number
of tokens in that chunk, and its weight is that token count. To compute a
fleet mean, divide the sum of histogram sum rates by the sum of count rates
over the same series and time range. Earlier releases counted chunks, so
keep rollout windows separate when comparing counts, means or percentiles.
`tokenspeed:e2e_time_per_output_token_seconds` keeps one sample per eligible
request. See [engine timing boundaries](design/event-loop.md#per-token-tpot-and-request-e2e-tpot).

### Gauge updates

For each metric and label set, plugins receive the first gauge value and every
value change. Repeated assignments of the same value are suppressed before event
construction and fan-out. If the value stays unchanged, the next assignment at
least one second after the last emitted event produces a fresh snapshot. The
interval uses a monotonic clock; event timestamps remain wall-clock observation
times. There is no timer emitting values when the producer stops updating, and
a long gap does not backfill snapshots. Plugins do not need to implement this
filtering themselves.

Gauge events describe state changes, not uniformly spaced samples. Carry the
last value forward between updates and use elapsed time for time averages; do
not sum successive gauge values. Counter increments and histogram observations
are never deduplicated. Prometheus continues to receive every update.

## Asynchronous delivery and shutdown

Delivery is best-effort unless a particular plugin documents stronger guarantees.
The runtime does not provide durable queues or exactly-once reporting. A later
gauge snapshot can restore the current value but cannot recover a lost
transition.

### Event delivery

Multiple collector threads can call `emit`. It must return promptly without
waiting for network I/O, disk I/O, serialization, or free queue capacity. Use a
bounded queue, perform delivery in the background, and report errors and dropped
events with rate-limited logs. Do not report output failures recursively through
the same metric channel.

TokenSpeed lazily creates one shared sink per selected output in each producer
process. A sink that raises during `emit` is disabled without stopping other
outputs; its resources are retained for shutdown. TokenSpeed does not rebuild a
failed sink on the observation path.

### Cleanup and failure handling

Stop accepting new events when `close` begins, and make repeated `close` calls
safe. Each process that reaches metrics cleanup drains its local sinks within a
shared time budget. The launcher closes its local sinks before shared node
resources. Metric reporters do not change worker termination: a forcibly
terminated worker may lose queued events without running `close`.

Factories must clean up resources they allocate before raising; TokenSpeed closes
objects that were successfully returned. An exception while closing one object
does not skip the others.

These are cooperative contracts for trusted Python plugins. Catching exceptions
cannot prevent a plugin from blocking inside `emit` or ignoring its `close`
timeout.

## Transfer retirement errors

`tokenspeed:transfer_retirement_errors_total` emits one `inc(1)` per failed
memory deregistration attempt, or per throttled stalled-retirement diagnostic.
Labels are `model_name`, `app_key`, `protocol`, `stage`, and physical `rank`.
Every affected rank reports; this is not a count of unique failed requests.

| Stage | Trigger |
| --- | --- |
| `memory_release` | Deregistration fails before cache memory release. |
| `pd_send` | PD source pages still await transfer retirement. |
| `pd_receive` | PD destination pages still await cancellation acknowledgments. |
| `epd_receive` | EPD receive slots still await a matching retirement fence. |

The last three stages report after 30 seconds and at most once per 30 seconds
per owner. Host ERROR diagnostics remain available with metrics disabled.
Deregistration failures log `event=ts_transfer_deregistration_failed`, including
protocol, rank, stage, failed-region count, and up to eight native errors with
sessions. Stalls log `event=ts_transfer_retirement_stalled` with the affected
rooms. Reporters can treat these as error observations without parsing logs.

These events do not release memory or change cancellation deadlines.
Normal memory-release failures use `memory_release`; PD request cancellation
does not revoke or replace a shared engine.

`tokenspeed:decode_kv_timeout_releases_total` records one increment on the
replica leader when a failed receive retires after its cancellation
acknowledgment wait expires. Its labels are `model_name`, `app_key` and
`protocol`. The matching `ts_decode_kv_timeout_release` log includes the
room and missing targets. Early retirement with all acknowledgments does
not increment the counter.
