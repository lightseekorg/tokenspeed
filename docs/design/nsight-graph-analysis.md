# Offline CUDA graph replay analysis

`tokenspeed_kernel.profile_nsys` consumes the runtime graph collector's actual
per-replay artifacts. It exports the completed Nsight report with the matching
`nsys` version and produces rank-local Model, Layer and Op metrics. Analysis
runs on CPU and does not initialize CUDA or import model execution.

```sh
python -m tokenspeed_kernel.profile_nsys \
  --nsys /path/to/nsys --report run.nsys-rep \
  --graph-replays run/rank-0.replays.jsonl \
  --graph-window run/rank-0.window.json \
  --hbm-policy logical_io_once \
  --cost-provider builtin --output graph-metrics.json
```

Use the same Nsight version as capture. Keep the original paths of the
capture files, binary payloads, replay index and window. The CPU analyzer
checks fingerprints, lengths, identity, slot generation, dtype and bounds,
then recomputes costs with each replay's lengths and route IDs. Include
speculative work even for rejected tokens.

Select `--cost-provider builtin` or name a trusted CPU-safe extension
`my_model.profiling:register_costs` taking `(registry, *, hbm_policy)`.
Only the user selects code to import. Python callers can pass a CostRegistry
to `finalize_graph_nsight` or `registry=None` for builtins. Keep all ranks'
config, communication and MNNVL allocation JSON alongside the window.
`provenance.sealed_communication_sources` records the verified inventory.
See [communication evidence](../hardware-profiles/communication.md).

## Attribution and metric coverage

- Match one NVTX range on the recorded process and thread to exactly one
  cudaGraphLaunch and its runtime correlation ID. Follow explicit same-process
  clone parents to captured CUPTI nodes. Reject cycles or conflicting parents.
- Only proven Empty, WaitEvent and EventRecord nodes (5/6/7) may lack activity.
  Capture caches node types once. Exclude observer copies. Eager uses native
  NVTX projection. Neither path infers ownership from temporal overlap.
- Charge descendants once by recorded ancestry. GPU span includes gaps.
  Duration sum and union are diagnostics. Work outside Model affects whole-graph
  coverage only. Missing nodes, costs or invalid timing invalidate affected scopes.
- Dropped steps leave valid steps usable but coverage partial. Unresolved
  results, writer failures or unexplained counts invalidate the window.
  For valid joins, unknown engine, memory or communication evidence affects
  the corresponding metric independently. Native verification requires coverage.

## Native report annotations

The offline writer requires the actual report target selected from the matching
`ImportNvtxt --cmd info -i REPORT` metadata. Supply its `Hw:Vm` ID explicitly;
there is no assumed target such as `0:0`.

```sh
python -m tokenspeed_kernel.profile_native_report \
  --report run.nsys-rep --metrics graph-metrics.json \
  --output annotated.nsys-rep --nsys /path/to/nsys \
  --import-nvtxt /path/to/ImportNvtxt --target-id HW:VM
```

Use a fresh output path. The writer adds synthetic lanes by rank and nesting
level, omits scopes without GPU intervals and retains N/A reasons.
The `.nvtxt` sidecar preserves labels and boundaries.

After importing, the writer exports both reports and verifies all original
CUPTI and graph-clone columns exactly. Original NVTX measurements retain their
complete non-`eventId` multiset and referenced `StringIds`. Only the export-local
integer-primary-key `NVTX_EVENTS.eventId` may change; equivalent duplicate rows
retain complete audited locator sets. Existing derived ranges and every added
label/timestamp must also match. A new `.verification.json` records the audit.
The source report and metadata are never overwritten.
