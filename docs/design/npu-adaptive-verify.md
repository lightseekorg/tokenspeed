# Adaptive DFlash verification on Ascend

Opt in with `--enable-adaptive-verify` on a DFLASH decode worker using
`ascend_full`, chain candidates, owner-local sampling and ACLGraph. For
the eight-token candidate window, the target may execute fewer physical
rows. The draft, accepted outputs and recurrent state keep their original
coordinates. Every DP participant must use the same graph ladder.

Enabling `--enable-adaptive-verify` on Ascend also requires a target model
and target attention backend (in-tree or registered through
`tokenspeed.runtime.plugins`) that declare `supports_packed_verify = True`.
Current in-tree Ascend attention backends keep `supports_packed_verify = False`
and fail fast in `DFlash.bind_target_verify_backend` until a packed-capable target
attention backend is selected.

The built-in `ascend_full` sampler handles fixed-width chain rejection and
packed verification with dense proposals. Both paths count the first anchor
from Prefill once on Decode and use the same random draw selection.
The packed path reads FP32
`draft_probs[slot, step]` with the original request slots and the shared
`DRAFT_REJECT_THRESHOLD`. Greedy draws require one-hot rows. Producers record
the sampled IDs at the write slots before publishing the draft window.
The final prefill chunk transfers anchor, candidate IDs and full proposal
rows to Decode. Calibration reads these same distributions. A confidence
summary alone cannot establish the proposal law.

| Global graph batch per rank | Physical target capacities |
| --- | --- |
| 1 | 8 |
| 2 | 8, 16 |
| 4 | 16, 24, 32 |
| 8 | 24, 32, 64 |

BS1 bypasses agreement only after the global graph shape has been proven.
`TOKENSPEED_VERIFY_DIAG_T4=1` restores the BS1 T4 candidate for diagnosis.
`TOKENSPEED_VERIFY_DIAG_T12_T20=1` adds diagnostic capacities at BS4/8.
`TOKENSPEED_VERIFY_DIAG_PACKED_FULL=1` adds the full-width `packed_full` diagnostic capture variant.
`TOKENSPEED_VERIFY_DENSE_BUCKETS=1` enables the dense step-`bs` capacity ladder at BS4/8.
`TOKENSPEED_VERIFY_FEEDBACK_GRAPH=1` captures the NPU online calibration feedback step in an ACLGraph.
`TOKENSPEED_VERIFY_EARLY_NATIVE=1` (default `0`) extends the global-graph native short-circuit beyond BS1 to any batch size whose profiled packed tiers cannot beat native verification by `min_gain` across all contexts and variants; startup verifies this setting and the profiled cost signature across all ranks and rejects mismatches.
Set these before capture, identically across ranks.
On attention TP1, `TOKENSPEED_VERIFY_OVERLAP` (default `1`) overlaps host budget agreement on a background CPU worker thread with decode metadata preparation; single-node local transport uses it by default, while two-node `hierarchical` transport leaves background overlap off unless `TOKENSPEED_VERIFY_HIERARCHICAL_OVERLAP=1` (default `0`) is also set.
`AdaptiveVerifyLayout.scatter_rows`
publishes the inverse packed-to-fixed-width row map once inside the graph so
downstream Ascend operators can share it without recomputation. Tail entries may
alias row zero in the input map; cache writers must always mask those entries
before committing.

The NPU policy uses completed feedback, reserves eight positions for each
unknown request and selects a common capacity with measured replay costs.
Use `TOKENSPEED_VERIFY_PARTIAL_FEEDBACK=1` for that reservation on DP32/TP1.
Under partial feedback, `TOKENSPEED_VERIFY_BULK_KNOWN_ENCODE=1` (default off)
encodes known score rows with one bulk NumPy copy and reuses a boolean scratch
buffer on decode, and `TOKENSPEED_VERIFY_CACHE_FORCE_MASK=1` (default off)
caches the last uploaded `force_full_width` mask to skip redundant H2D copies
when unchanged.
Each replica's reward estimate reserves one anchor per live request
(`reserve_padding_anchors=False`). Padding consumes no anchors, even when
replicas use the same graph batch size.
A slot restore discards stale feedback on the restoring rank. All ranks retain
the same policy timing history until a coordinated calibration reset. Replay
publishes the live request mask even without request-token history, so padding
neither reserves query rows nor contributes observations.
For diagnostics, `TOKENSPEED_VERIFY_STATS=1` (default `0`) enables rank-0
in-memory counters readable via `snapshot_stats()` for multi-rank budget
exchanges (and early-native short-circuits), tracking per-tier selection
counts and unknown-request totals; single-rank runs without a budget transport
do not record capacity selections, and the `atexit`-registered
`verify_window_stats` summary runs only on normal Python finalization (not
when the Rust host terminates via `std::process::exit`).
`TOKENSPEED_VERIFY_TRACE_EVERY=N` (default `0`, nonnegative integer) logs a
JSON `verify_trace` record every `N` non-early-native selection steps.

Startup replay updates registered ACLGraph KV lengths after staging each
context, just as serving does. With memory saving enabled, feedback inputs
belong to `runtime_states` and the feedback graphs follow the `acl_graph`
policy. Graph release also clears the native-only batch decisions and graph
scope so recapture records proposal preparation before the next profile.

The existing DSpark controller and native sampling graph remain separate.

## Two-node transport

A single node uses local sockets. Multiple nodes use Gloo by default.
Set `TOKENSPEED_VERIFY_TRANSPORT=hierarchical` on every rank to exchange
packets over local Unix sockets and a TCP connection between node leaders.
This requires exactly two equally sized nodes with attention TP1. Assign
each node a contiguous block of global ranks in local rank order.

| Variable | Setting |
| --- | --- |
| `TOKENSPEED_VERIFY_NODE_IPS` | Two comma-separated private IPv4 addresses in node order, identical on all ranks. |
| `TOKENSPEED_VERIFY_PORT` | The same TCP port (1024–65535) on all ranks. The second leader connects to the first leader on this port. |
| `TOKENSPEED_VERIFY_SESSION` | A nonempty identifier shared by all ranks and unique to this run. |
| `GLOO_SOCKET_IFNAME` | One local interface per node. Its IPv4 address must match that node's entry in the address list. |
| `TOKENSPEED_VERIFY_TIMEOUT_S` | Optional timeout in seconds, greater than zero and at most 300. Defaults to 10. |

Use Linux for two-node serving. Non-Linux hosts support only loopback tests
on `lo0`. The leaders check session and packet geometry at startup. A failed
exchange closes the transport without switching to Gloo.

## Host extension hooks

Runtime plugins can integrate specialized decode-graph execution without adding
model-specific logic to the host through five generic extension points. When no
plugin registers or overrides them, every hook is a no-op and preserves the
in-tree path verbatim.

- `register_post_profile_reserve_hook(name, hook)` (`tokenspeed.runtime.plugins.registry`):
  synchronous callback `hook(server_args, max_batch_size) -> int` invoked once
  per engine rank in deterministic name order inside `build_device_side` after
  post-model-init hooks and before `kv.build`. Return values are nonnegative
  byte counts subtracted from the KV-cache budget alongside the EPD receive
  pool; negative values raise `ValueError`. Names must be unique (duplicate
  registration raises `ValueError`) and registrations roll back on failed
  plugin activation. Default without plugins: 0 bytes reserved.
- `BaseDrafter.decode_step_runner_type(base_cls)` (`ModelExecutor._build_graph_owners`):
  called whenever decode graph owners are constructed or rebuilt on
  `set_cache_pool` / `recapture_graphs` (skipped on prefill-only ranks).
  Default returns `base_cls` (`ForwardStepRunner`).
- `ForwardStepRunner.graph_capture_scope(graph, capture)` and
  `ModelExecutor.run_target_forward(ctx)`: enter host capture mode
  (`_is_capture_mode` / `_is_cuda_graph_phase` and `capture_session(graph)`)
  for custom decode graphs and restore prior flags on normal or exceptional
  exit, while keeping target execution behind an explicit host entry point.
- `AdaptiveVerifyLayout.decode_write_locations(group_id)` and
  `owns_recurrent_state_commit` / `layout_owns_recurrent_state_commit(layout)`:
  a custom layout may return device-resolved decode write locations for the
  writing layer's cache group (bypassing `CacheGroupRouter`'s host
  `source_rows` gather; other groups return `None`) and declare ownership of
  recurrent-state commits so drafter/head paths do not duplicate commits or
  scatter steps. Default `AdaptiveVerifyLayout` returns `None` and sets
  `owns_recurrent_state_commit = False`.
- `DFlash._create_ascend_adaptive_verify()` and `protect_first_draft`:
  `DefaultDFlashVerifyProvider.create(drafter, *, protect_first_draft)` and
  `ascend_prefix_lengths(..., *, protect_first_draft)` require the first-draft
  protection policy (`q >= 2` when budget permits) to be passed explicitly.
  The in-tree `DFlash` factory passes `protect_first_draft=False`.
