# Rust engine CPU benchmark

`engine_cpu` measures the existing ingress, logprob output, and frontend
transport paths using only CPU metadata. It runs the real
`EngineRequest`/`EngineOutput` codecs, `ingress::admit`, `OutputProcessor`,
`output_batch`, `EngineTransport`, `EngineClient`, and `RequestStream`, using
the host's mimalloc allocator.

The workload supplies valid `ForwardBatchView` and `ForwardResult` values
instead of running a model or C++ scheduler. It does not measure GPU work, D2H
copies, Python result extraction, tokenization, HTTP/JSON/SSE handling, Python
client bindings, multi-rank collectives, or scheduler admission. Measure these
boundaries separately: a fast channel enqueue does not mean that an output send
has completed. Request logging, metrics, tracing, and grammars are disabled in
this workload.

## Build and run

Use the engine's normal native build prerequisites and a Python environment with
nanobind and tokenspeed-spdlog. `cargo bench` uses an optimized profile:

```bash
cargo bench -p tokenspeed-control --bench engine_cpu --no-run
# Run the executable path printed by Cargo, with all arguments explicit:
./engine_cpu SUITE TRANSPORT BATCH PROMPT STEPS LOGPROBS TOP_K PERIOD_US CONSUMER_DELAY_US CLIENT_THREADS WARMUPS REPEATS PHASE_TIMERS
```

| Argument | Meaning |
| --- | --- |
| `SUITE` | `stages` for synchronous component measurements; `pipeline` for genuine client/engine sockets |
| `TRANSPORT` | `none` for stages; `ipc` or loopback `tcp` for pipeline |
| `BATCH` | Simultaneously offered requests and rows in each result batch |
| `PROMPT` | Tokens per request; 128K means 131,072 and 1M means 1,048,576 |
| `STEPS` | Output tokens per request, one streamed chunk per step |
| `LOGPROBS` | `none`, `output`, or `prompt` (all prompt positions plus output logprobs) |
| `TOP_K` | 0–20 alternatives per scored position, subject to the production ingress restriction below |
| `PERIOD_US` | Pipeline result-ready cadence; 0 means run as fast as possible; must be 0 for stages |
| `CONSUMER_DELAY_US` | Pipeline consumer delay between chunks; 0 for immediate consumption and for stages |
| `CLIENT_THREADS` | Pipeline client Tokio worker count; must be 0 for stages |
| `WARMUPS` | Complete unrecorded trials |
| `REPEATS` | Complete recorded trials |
| `PHASE_TIMERS` | `on` or `off`; `off` disables component timers for paired pipeline calibration, preserving all work and correctness checks |

Run each configuration in a new process. Pin stage benchmarks to an otherwise
idle CPU. For pipeline benchmarks, use an explicit CPU set large enough for the
control thread, the engine's single I/O worker, and the requested client
workers. Record CPU topology, source revision, binary hash, compiler, allocator,
affinity, and maximum RSS. Do not compile or run other measurements
concurrently.

Current production ingress allows `top_logprobs_num > 0` only when
`max_new_tokens <= 1`. Streaming cases therefore use selected-token logprobs,
and top-5/top-20 cases use one prefill output. Do not bypass ingress to create an
unsupported streaming top-k result. Output-only requests follow the real
protocol, including its first-position placeholder for the last prompt token.

## Timers and interpretation

Each process emits JSON containing every recorded trial. Stage timers report
wall time and current-thread CPU time in milliseconds. Pipeline also reports
total process CPU time while requests and chunks are active. Thread-CPU clocks
are read through rustix, and all benchmark Rust code remains safe.

Latency buffers are allocated before requests are released, and the JSON report
is constructed after timing. `all_received_ms` ends when the last chunk is
received; `consumer_completed_ms` also includes final validation, disposal, and
task joins. The `PHASE_TIMERS` switch calibrates component clocks only: latency
timestamps and constant-sized validation remain enabled in both runs.

`run_engine_cpu.py` runs the documented survey and selected repeat/calibration
matrices in separate processes, retaining raw samples and nonzero exit codes:

```bash
python run_engine_cpu.py --binary /path/to/engine_cpu --output results \
  --matrix full --stage-cpu 20 --pipeline-cpus 20-23 \
  --warmups 1 --repeats 3 --rounds 1 --round-offset 0 --timeout-seconds 900
```

The full survey covers 8K/32K/128K/256K/512K/1M at batches 16/128/512 for
output-only and complete-prompt logprobs. Top-k alternatives use a smaller,
explicit first-packet matrix; it is not the full Cartesian product. `anchors`
repeats representative configurations and `calibration` pairs component timers
on/off. Choose the CPU set for your machine; process affinity is inherited by
the benchmark's threads.

The stage suite measures request encoding, decoding, Rust admission and state
registration, logprob planning, commit, wire batch construction, encoding,
decoding, client chunk materialization and client chunk destruction. Fixture
construction and correctness checks are outside these stage timers. Returned
values are consumed, and every chunk's lengths, IDs, logprobs and finish status
are validated.

The pipeline performs the normal handshake before timing, then releases all
request tasks through a barrier. Every request has the same offer timestamp, so
waiting for a runtime worker remains part of ingress latency. The engine admits
all offered requests, then commits one batch per scheduled result-ready tick.
It does not wait for each batch to be consumed before producing the next.

Two chunk latency clocks are retained: actual model-result-ready to consumer,
and scheduled-result-ready to consumer. Producer lateness is reported separately.
Thus an overloaded producer cannot improve apparent latency simply by generating
fewer batches. All expected chunks must arrive, in order, before a trial ends.
Prompt logprobs must appear exactly once. The first large prompt-logprob payload
can delay later decode chunks; do not call those chunks steady-state throughput
until that backlog has drained.

`max_pending_output_rows` is the observed high-water mark of produced minus
consumed rows across all transport and client queues combined. It is not the
length of any particular internal queue. Both transport and request-stream
channels are currently unbounded. Slow-consumer cases therefore quantify
backlog and drain time rather than treating enqueue time as network latency.

A consumer checks a constant-sized sample of each chunk's values and immediately
drops it; its optional delay is explicit. The behavioral tests check complete
small prompt/top-k values and real IPC/TCP lifecycle cleanup.

Prefix arrays and the initial synthetic model-result arrays are built before the
pipeline timer. No model compute time is simulated. Long request encoding,
validation, prompt copies, logprob assembly and actual wire/client work are timed.
The C++ scheduler's token copy and planning are outside this benchmark.

Report the first chunk separately from subsequent streaming chunks. Compute
end-to-end totals and percentiles from matching sample records, never by adding
independent phase medians. Rows and chunks within a batch share queues and are
correlated; retain trial counts and raw distributions. Peak RSS includes the
fixture, native libraries, live state, queues and allocator-retained memory, so
it is not a pure engine-cache memory gauge.

Large full-prompt top-k cases can contain billions of alternatives. Increase
batch and prompt sizes gradually, publish the tested matrix, and keep untested
combinations explicit. Bounds on available memory do not establish a production
KV-cache capacity.

## Python result conversion diagnostic

The host's optional `data_plane::tests::cpu_benchmark` tests measure the result
boundary that the core benchmark excludes. A CPU PyTorch plane constructs the
real `ModelExecutionResult`, calls the production `completed_result` exporter,
then invokes the real Rust `complete` extractor. It replaces only the GPU-dependent producer;
it does not call the full Python host or wait on a device event. PyTorch must be
importable by the embedded interpreter. These tests are ignored by default so
normal Rust tests do not acquire a PyTorch dependency.

```bash
cargo test --release -p tokenspeed-host --no-run
# Run the ts-host test executable printed by Cargo:
./ts-host-tests --ignored --exact \
  data_plane::tests::cpu_benchmark::cpu_results_cross_the_real_extractor_with_optional_logprob_columns
./ts-host-tests --ignored --exact \
  data_plane::tests::cpu_benchmark::exported_buffers_remain_readable_by_the_legacy_sequence_extractor
TS_BRIDGE_BATCH=128 TS_BRIDGE_PROMPT=131072 TS_BRIDGE_MODE=prompt \
TS_BRIDGE_TOP_K=0 TS_BRIDGE_WARMUPS=1 TS_BRIDGE_REPEATS=3 \
TS_BRIDGE_OUTPUT=bridge.json taskset -c 20 ./ts-host-tests --ignored --exact \
  data_plane::tests::cpu_benchmark::benchmark_python_result_bridge
```

All `TS_BRIDGE_*` arguments are required. Modes are `none`, `output`, and
`prompt`; positive top-k measures a single prefill result, as in the core
workload. Array allocation and validation are outside the timers. Output
includes Python export CPU/wall time (`python_export_*`), the entire extractor
call, and Rust result destruction. The exported NumPy arrays also support older
hosts' sequence extraction; the second optional test checks that contract
through the production exporter.

The difference between outer CPU and Python CPU includes buffer copying,
numeric conversion, and Python buffer cleanup; it is not a pure copy timer. IDs
are outside Python's small-integer cache. Tensors use float32 values, int32
sampled tokens and lengths, and int64 top-k IDs, matching host results. Tensor
operations use one CPU thread.

The standalone measurement mirrors serving GC startup (`collect`, `freeze`, and
generation-2 threshold 10,000); run it alone in its process. No competing Python
forward thread runs, so GIL contention is not included.

`BATCH * (PROMPT - 1)` prompt positions cross this callback together. Under
chunked prefill the real per-callback count follows the scheduled token budget;
the largest cases are burst stress tests, not assumed production batch shapes.

## Synchronized request completion

`tests/finish_burst.rs` drives the real C++ scheduler and Rust output processor
with CPU-only forward results. Every request ends in the same result batch.
One full-history cache group uses explicit page granularity, with ample capacity
and distinct prefixes per row. `steps=1` finishes immediately after prefill;
`steps=2` first publishes the prompt through an ordinary decode admission.
Larger step counts exercise longer generation before the same completion burst.
A positive hit percentage seeds each request's page-aligned prefix through the
real scheduler before admission. All setup, seeding, earlier forwards and
scheduler destruction are outside the completion timers. Each trial constructs
a fresh scheduler, so cache occupancy is controlled rather than accumulated.

```bash
cargo test --release -p tokenspeed-control --test finish_burst --no-run
# Use the test executable printed above, on an otherwise idle CPU.
TS_FINISH_CONFIG='{"batch":512,"prompt":131072,"steps":2,"page":64,"hit_percent":0,"prefix_cache":true,"events":false,"profile":false,"warmups":3,"repeats":21}' \
TS_FINISH_OUTPUT=finish.json taskset -c 20 ./finish_burst-tests \
  --ignored --exact benchmark_finish_burst
```

Every JSON field is required. `prefix_cache=false` requires zero hits.
`events` enables real KV-event generation and draining. `profile=true` records
the scheduler's existing nested spans during the final advance; use separate
profiled runs for attribution because recording adds overhead. `profile_ms`
contains inclusive durations summed over requests; nested spans must not be added.

| Timer | Work included |
| --- | --- |
| `commit` | Final token processing, stop checks, output construction, Rust request-state removal and destruction |
| `scheduler_finish` | Rust/C++ event conversion, final results and Finish events, cache publication, page-reference and request-slot release |
| `cleanup_plan` | The next plan, which erases finished scheduler requests and destroys their token history and other remaining state |
| `events` | Drain the final advance's KV events through the Rust bridge; earlier events were drained before timing |
| `kv_encode` | Call the real KV codec synchronously for decomposition; serving encodes on the publisher thread |
| `output_batch`, `encode` | Build and encode the final output batch; serving normally runs these on the I/O worker |
| `metadata_drop` | Destroy retained execution plans, batch/result columns, and event/release-ID lists |
| `wire_drop` | Destroy encoded frames, KV-event payload and drained KV-event objects |
| `before_finish_plan` | For `steps>1`, the last preceding decode plan; excluded from completion cost |

Sum `scheduler_finish` and `cleanup_plan` from matching samples to obtain
scheduler completion cost, then compute percentiles. Do not add phase
percentiles.

The benchmark does not run the event loop, Python data-plane release, GPU work,
network sends, publisher queue backpressure, overlap draining, PD, L2/L3,
grammar, logging, tracing, metrics, or hybrid cache groups. Its stage sum
measures CPU work across these APIs, not end-to-end latency or a complete event
loop. Extremely large prefill batches deliberately ignore a production
deployment's chunk budget.

The ordinary test runs small immediate/decode completions, cache enabled/disabled,
seeded prefixes and KV events. It checks final output, zero active pages, empty
subsequent plans, reusable request IDs and the next request's actual prefix hit.

## Completion A/B matrices and the real event loop

The measured completion optimization results and control checks are in
[finish_optimization.md](finish_optimization.md).
The checked-in `finish_stages_matrix.json` and `finish_loop_matrix.json` contain
the measured primary matrices; `finish_profiles_matrix.json`,
`finish_control_matrix.json`, and `finish_purge_matrix.json` provide the diagnostics.
Adjust CPU affinity for the machine running them.

`run_finish_burst.py` runs an explicit JSON matrix sequentially and preserves
per-trial wall/thread-CPU samples, process maximum RSS and binary hashes. A case
is `{"name": "unique-label", "config": {...}}`; all configuration fields pass
through to the workload. Use one output directory per binary/matrix. Completed
matching cases are reused after an interrupted run; mixing binaries is rejected.
Build and finish all compilation before measuring on otherwise idle CPUs.

```bash
python crates/ts-control/benches/run_finish_burst.py \
  --binary ./finish_burst-tests --suite stages --matrix crates/ts-control/benches/finish_stages_matrix.json \
  --output results/stages --cpu-set 20 --revision REVISION --timeout-seconds 1800
```

`tests/bench.rs` also registers
`finish_event_loop::benchmark_finish_event_loop`. It runs real ingress,
`EventLoop::round`, the C++ scheduler, output processing, KV publisher, and output
encoding with immediate CPU-produced forward results. Plans and token outputs
are freed/encoded on worker threads. Whole batches arrive in successive waves;
each wave is submitted after the preceding wave finishes its outputs, including
when its scheduler retirement still waits for an overlapping forward. Requests
have distinct prefixes. The pool fits two full waves, avoiding prefix hits and
deliberate capacity thrashing in the documented two-wave matrix.

All `TS_LOOP_CONFIG` keys are required:

```json
{"batch":128,"prompt":524288,"steps":2,"waves":2,"page":64,"overlap":1,"events":true,"queue_capacity":1,"control_cpu":20,"warmups":1,"repeats":7}
```

Use `--suite loop` and a process CPU set such as `--cpu-set 20-23`; workers are
created with that set before the control thread is pinned to `control_cpu`.
A null `control_cpu` leaves affinity unchanged (the small behavioral test uses
it). The workload is Linux-only because it reads `/proc` RSS and uses `taskset`.
It checks actual length finishes and output tokens, waits for plan/output workers
and all accepted KV batches, then samples total process CPU and final RSS. Cache
and interpreter teardown are outside the active interval. The publisher uses a
real local IPC socket without subscribers: this measures encoding and queue work,
not delivery to a slow remote consumer. The separate KV-event tests exercise
subscriber delivery and replay against real sockets.

Each sample retains every round's wall/thread CPU and the publisher backlog,
plus active wall time, total process CPU, final/peak RSS and publisher drain time.
Report control-round P50/P95 together with trial count, total CPU, RSS and queue
high-water marks. Queue capacity is a batch-count bound; pending bytes describe
the data queued by that binary, not total memory or network buffers. Do not treat
fast enqueueing alone as completed event processing.

For an allocator diagnostic, repeat a case in a separate output directory with
`MIMALLOC_PURGE_DELAY=-1`; the runner records this override in its metadata.
Keep the default allocator for primary comparisons. Short runs do not establish
the long-term RSS cost of disabling purge.

Native profile runs record `SchedulerBridge::convertForwardEvents` and
`destroyForwardEvents` around event conversion and destruction. Conversion
includes backing-array growth and string/token payload allocations. Nested
`Scheduler::Advance` measures the core. The bridge keeps its event array local
to the call, while the routing view reuses its traversal and change buffers.
`KvEvents::encode`, `releaseBatch`, and `send` identify the publisher worker's
work. Use profiling separately from the uninstrumented distributions.

Interpreter initialization and fixture construction stay outside completion
timers.
