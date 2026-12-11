# Reload the forward pass during development

<a id="reloading-the-forward-pass-development"></a>

Use forward reload to iterate on a model's Python forward code or its Triton,
Gluon, and CuTe DSL kernels without restarting the server after every edit. The
running server re-executes the edited modules in place, warms their kernels, and
recaptures its CUDA graphs. It retains the loaded weights, KV cache pools,
communicators, and autotuned tactics.

The `--allow-reload-forward` flag only permits the operation. Trigger each
reload with `ts reload-forward` or the `reload_forward` control call.

::: danger Development only
Never enable `--allow-reload-forward` in production. Without this flag, the
engine refuses the `reload_forward` call on arrival, before it drains anything.
:::

## Prerequisites

- Set up a [TokenSpeed development environment](getting-started.md#from-source)
  and obtain access to the model checkpoint and serving options you plan to use.
- Identify the gateway URL. The examples use `http://127.0.0.1:8000`.
- To call the control endpoint directly, make sure `curl` and `uuidgen` are
  available.
- To profile across reloads, install Nsight Systems and make sure `nsys` is
  available.

## Start the development server

From your source checkout, start the server once with reload support. Replace
`MODEL` with the model path or Hugging Face repo ID, and append the serving
options your model requires:

```bash
ts serve MODEL --allow-reload-forward
```

The flag also enables the gateway's `/v1/rl` routes. No code reloads until you
send a reload request.

Graph recapture takes most of a reload. To shorten each iteration, capture only
the batch sizes and prefill buckets under study. For example, the following
command captures decode batch sizes `1`, `16`, and `64`, and limits the largest
prefill token bucket to `2048`. Replace `MODEL` and adjust the capture values
for your workload:

```bash
ts serve MODEL --allow-reload-forward \
  --cudagraph-capture-sizes 1 16 64 \
  --prefill-graph-max-tokens 2048
```

<a id="the-loop"></a>

## Reload the forward pass

After the server is ready, use this edit-and-measure workflow:

1. Benchmark or profile the unedited code to establish a baseline. Keep the
   model, hardware, parallelism, serving options, and workload fixed for later
   comparisons.
2. Edit the forward modules or kernels in your source checkout.
3. Reload every changed forward module. Replace the gateway URL if yours is
   different:

   ```bash
   ts reload-forward --url http://127.0.0.1:8000
   ```

   The command re-executes the changed modules and their dependents, warms the
   kernels, and recaptures the graphs. By default, it uses `--mode wait` and a
   `--timeout` of `3600` seconds. Use `--modules MODULE [MODULE ...]` to
   re-execute selected modules instead, or `--mode abort` to end running
   requests. The timeout covers draining and attention-DP coordination, not
   kernel warmup or graph recapture.
4. [Verify the reload](#verify-a-reload), and then repeat your generation or
   benchmark workload to confirm the edited behavior.
5. Repeat the edit, reload, and measurement steps for each iteration.
6. Before relying on final performance results, start a fresh server with the
   same configuration and repeat the benchmark. A reload retains state that a
   fresh start rebuilds.

## Verify a reload

`ts reload-forward` prints one result per worker. A successful command exits
with status `0` only when every worker returns HTTP `200` and its reply contains
`body.success: true`. A refused or undone reload on any worker produces exit
status `1`.

Each successful reply describes the reloaded modules and the time spent on each
phase. The message is similar to the following:

```text
reloaded tokenspeed.runtime.models.qwen3 and 0 dependent module(s), 31 object(s) patched in 0.05 s;
warmed in 1.2 s; recaptured in 7.9 s; JIT-compiled 3 kernel(s) in 0.4 s
```

Inspect the full message even when the reload succeeds. It can also contain the
following diagnostics:

- `NOT reloaded, outside the forward code (restart to apply)` identifies edits
  that require a server restart.
- `left stale where referenced before the reload` identifies definitions that
  the reload could not patch or redirect.
- `module state returned to its import-time value` identifies module state that
  re-execution reset.

Repeat the baseline workload and check that the output or profile reflects your
edit. If your changed module appears in a restart or stale diagnostic, address
that diagnostic before comparing performance.

## Optional: Call the reload endpoint directly

Call the gateway's fan-out route to run the same operation without the CLI's
Python startup time. The route sends the request to every engine. Set
`GATEWAY_URL` to your gateway URL. This example uses `uuidgen` to create the
required request ID and sets a `600`-second coordination timeout:

```bash
GATEWAY_URL=http://127.0.0.1:8000
curl -X POST \
  "$GATEWAY_URL/v1/rl/engine/reload_forward?selector=engine=tokenspeed" \
  -H 'Content-Type: application/json' \
  -d "{\"mode\": \"wait\", \"id\": \"$(uuidgen)\", \"timeout_s\": 600}"
```

Inspect the response's success fields and messages; HTTP `200` alone does not
establish that every engine reloaded successfully.

The JSON body accepts the following fields:

| Field | Behavior |
| --- | --- |
| `id` | Required. Use the same ID on every engine for one reload. `ts reload-forward` generates a fresh ID for each invocation. |
| `mode` | `wait` (the default) lets running requests finish. `abort` ends them. |
| `modules` | Optional list of modules to re-execute instead of every changed module. Naming a module outside the default forward packages forces its re-execution. |
| `timeout_s` | Optional coordination timeout. The reload gives up if it has not drained or reached every engine before this timeout. It does not bound kernel warmup or graph recapture. |

<a id="what-a-reload-does"></a>

## Reload lifecycle and failure behavior

Each reload performs the following phases in order:

1. **Drain.** The engine holds new requests instead of rejecting them. Running
   requests finish with `mode: wait` (the default) or end with `mode: abort`.
   The reload joins the weight-operation queue when it arrives, preserving its
   order relative to weight updates. With attention data parallelism, every DP
   rank must drain and hold the same reload ID before any rank runs it. Send
   the request to every DP engine, as the CLI and gateway fan-out route do.
   Before the reload runs, `continue_generation` cancels it.
2. **Flush.** The engine flushes the prefix caches so it does not reuse KV
   computed by the old code.
3. **Reload.** The engine re-executes every changed module under the forward
   packages, together with modules that import or use it, providers before
   their users. The first rank reads the sources and sends the same bytes to
   every rank.

   The reload patches functions, classes, cached functions, and Triton kernels
   in place. Existing imports, kernel plans, registry entries, and live layers
   therefore run the new code without being rebuilt. Module-level caches,
   including compiled CuTe DSL kernels and `functools` caches, start empty.
   Other data bound by a module or class body returns to its source value.
   State prepared at run time, such as a collective workspace, survives only
   when the module retains it with `globals().setdefault` or the class body
   takes it from the live class.
4. **Warm.** The engine warms the kernels with the same dummy prefill runs and
   startup dummy inputs used at startup. The old graphs remain available as a
   fallback during warmup. Startup kernel choices apply again to warmup and
   capture. The engine retains tuned tactics, constructed modules, processed
   weights, and objects' own caches.
5. **Recapture.** The engine recaptures the decode and prefill graphs on the
   existing KV pools.
6. **Resume.** Held requests run on the new code. If a `pause_generation`
   preceded the reload, the scheduler remains paused.

If compilation, import, warmup, or capture fails on any rank, every rank undoes
its in-place changes and the server continues serving the old code. The reply
carries the error. Top-level effects that a failed module had on other objects
are not undone. A failure to recapture the old code is fatal. If only some ranks
fail inside a collective—for example, an edit raises on one tensor-parallel
rank—the engine stops responding until the NCCL watchdog stops it.

<a id="what-is-reloaded"></a>

## Reloadable code and restart requirements

By default, a reload re-executes changed Python modules under the following
packages:

- `tokenspeed.runtime.models`
- `tokenspeed.runtime.layers`
- `tokenspeed.runtime.moe`
- `tokenspeed.runtime.sampling`
- `tokenspeed_kernel.ops`
- `tokenspeed_kernel.thirdparty`

An edited module elsewhere under `tokenspeed.runtime` or `tokenspeed_kernel` is
reported as requiring a restart and continues running unchanged. Naming that
module in `modules` forces its re-execution.

Kernels written in Triton, Gluon, and CuTe DSL reload. Restart the server for
the following changes:

- CUDA C++ kernels in the prebuilt `thirdparty/cuda` libraries, and vendor
  libraries such as FlashInfer, TRT-LLM, and DeepGEMM.
- A module's `__init__` method, parameters, buffers, or weight layout. The
  server loaded and processed the weights once at startup.
- A different attention or MoE backend, which determines the KV cache or weight
  layout.
- A multimodal model's vision encoder graphs.

The definition patcher has the following behavior and limits:

- A function whose closure changed shape is redirected to its new definition.
- A method deleted by an edit is removed, and a changed base class is set on the
  live class.
- A definition that can be neither patched nor redirected, such as a function
  that became a different kind of object, is reported as stale where it was
  referenced before the reload.
- A kernel compiled once and stored on a long-lived object rather than in a
  module cache keeps its old binary.

<a id="keep-previous"></a>

## Optional: Keep the previous version for A/B comparisons

Comparing a kernel or model edit with the code it replaces normally costs two
recaptures per round trip: one to reload the edit, one to reload the revert. Add
`--reload-forward-keep-previous` to keep the version a reload replaces, with its
graphs, so that going back to it captures nothing:

```bash
ts serve MODEL --allow-reload-forward --reload-forward-keep-previous
```

With the flag, the reload workflow changes as follows:

- A reload captures the new decode and prefill graphs beside the serving ones,
  each family into its own graph memory pool as at startup, and keeps the
  serving graphs and the definitions they ran as the previous version.
- A reload whose sources are exactly the previous version's switches back to
  it: put the previous source on disk, for example with `git stash`, and run
  `ts reload-forward`. The reply reads `switched to the previous version of ...
  and its resident graphs in N ms; nothing re-executed, warmed or captured`.
  The version it leaves becomes the previous one, so restoring the edit
  switches again.
- A reload of different sources replaces the previous version. To compare
  several candidates against one baseline, switch back to the baseline before
  you edit the next candidate.
- A capture that fails leaves the old graphs serving without the recapture of
  the old code that an ordinary reload needs.
- A reload with `--modules` re-executes the named modules and never switches.
  A reload that changes no source keeps the previous version.

The switch restores the previous version's own function, class and kernel
objects, including the binaries their kernels compiled, so its graphs replay
exactly the launches they captured and its eager forwards compile nothing. The
prefix caches are flushed as for every reload.

The new capture neither rebinds the cache pools nor initializes the attention
backends' prefill graph state again, so both sets read the static buffers that
the metadata refresh and the prefill replay write. The previous graphs are kept
only while each decode graph reads the same attention metadata tensors as the
new capture of its batch size (the identities that `TOKENSPEED_GRAPH_DEBUG=1`
verifies). An edit that reallocates such a tensor drops the previous graphs,
and the reply says which tensor moved. Prefill graphs keep their attention in
eager breaks, which run the serving version's code.

The flag has the following costs and limits:

- A second set of graphs stays in GPU memory. Each family's two sets share
  its graph memory pool and output buffers, so the extra memory is mostly the
  second set's graph outputs, its static prefill inputs and any pool growth its
  capture needs.
- Drafters that capture graphs of their own are refused at startup: round
  graphs (adaptive DSpark verification, EAGLE-Harness) and, with prefill graphs
  on, prefill or extend graphs. So is the draft graph overlap.

<a id="profiling-across-reloads"></a>

## Profile across reloads

Use one Nsight Systems session for all iterations so each profile window becomes
a separate report without restarting the profiler:

1. Start the development server under Nsight Systems. Replace `MODEL` and append
   your serving options. The `run_%n` output pattern numbers the reports:

   ```bash
   nsys profile \
     --capture-range=cudaProfilerApi \
     --capture-range-end=repeat \
     -o run_%n \
     ts serve MODEL --allow-reload-forward
   ```

2. After the server is ready, open a CUDA profiler capture range that ends after
   20 forward steps. Replace the gateway URL if yours is different, and adjust
   `num_steps` for your workload:

   ```bash
   curl -X POST http://127.0.0.1:8000/start_profile \
     -H 'Content-Type: application/json' \
     -d '{"activities": ["CUDA_PROFILER"], "num_steps": 20}'
   ```

3. Run a workload that produces at least the configured number of forward
   steps. Nsight Systems closes the capture range and writes a report. After
   you edit and reload the code, repeat the profiling request and workload to
   write another report for comparison.

## Limits

Forward reload has the following configuration and runtime limits:

- `--allow-reload-forward` cannot be combined with `--enable-memory-saver`.
  The memory saver's tagged graph pool cannot be discarded and captured again.
- Prefill/decode disaggregation is incompatible with forward reload because its
  roles would reload and resume independently.
- The KV cache retains the size planned at startup, and the workspace stays
  frozen while the old graphs exist. Code that needs more graph memory or
  workspace than startup provided fails warmup or recapture and is reverted.
- While a reload runs, the engine answers no other control call, including a
  stop.
