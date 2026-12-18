# Sparse KV offloading

Use this reference to configure sparse KV offload and understand its execution constraints, memory-pressure behavior, and client retry contract.

## Offload configuration

`--kv-offload-config` accepts a JSON object with four required fields and one
optional field. The following table describes the fields:

| Field | Type | Purpose |
| --- | --- | --- |
| `layers` | Array of nonnegative integers | Unique target attention layer IDs. |
| `hot_tokens` | Integer | Hot-token capacity for each request, as a positive power of two. |
| `host_gb` | Number | Finite positive Host budget in GiB. |
| `overlap` | Boolean | Explicitly enable or disable cross-layer prefetch. |
| `independent_host_groups` | Boolean (optional, default `false`) | Give fully offloaded `full_attention` groups their own Host page pool decoupled from GPU LCM parents, when supported by the recipe. |

Omitting `--kv-offload-config` disables offload.

The following example selects attention layers 1 and 3, sets a 4096-token hot
capacity and a 1.5 GiB Host budget, and enables prefetch overlap. Replace the
layer IDs and resource values with those supported by your model and deployment:

```bash
--kv-offload-config '{"layers": [1, 3], "hot_tokens": 4096, "host_gb": 1.5, "overlap": true}'
```

The model cache recipe validates supported fields, selection capacity, and
execution constraints. Unsupported recipes reject the configuration.

## Plugin execution options

Plugin execution options use `--extra-server-args`, a flat JSON object whose
fields are registered and validated by the owning plugin. For more information,
see [Plugin server arguments](plugins.md).

If a plugin supports a window ring, set `kv_offload_window_ring` in
`--extra-server-args` explicitly. Do not put `window_ring` in the offload
object; TokenSpeed rejects fields other than those listed in the preceding
table. The legacy `hf_overrides.kv_offload` entry neither enables offloading nor
overrides `--kv-offload-config`.

The `kv_offload_window_ring` option does not implicitly enable multi-token
prediction (MTP), CUDA Graph, or scheduler overlap, and does not change
numerical settings.

## Retraction, capacity aborts, and client retries

Memory-pressure behavior depends on `independent_host_groups`:

- **Coupled offloading (`independent_host_groups: false`, default):** Uses
  capacity aborts instead of snapshot recovery. TokenSpeed automatically
  disables its snapshot pool and rejects:
  - Positive `--retraction-snapshot-host-gb` or `--retraction-snapshot-ratio`
    values.
  - Positive `--retraction-snapshot-max-requests` values.
  - Nonzero `--debug-force-retraction-interval` values.
  An explicit `--retraction-snapshot-ratio 0` remains valid.
- **Independent Host pool offloading (`independent_host_groups: true`):**
  Supports GPU-only snapshot retraction. On GPU shared-pool pressure, the
  scheduler snapshots only GPU-resident cache groups and slot state into the
  retraction snapshot pool while retaining offloaded `full_attention` Host pages
  in place (restoring with copy-on-write only for published or shared writable
  tails). `--retraction-snapshot-host-gb`, `--retraction-snapshot-ratio`,
  `--retraction-snapshot-max-requests`, and `--debug-force-retraction-interval`
  are supported; pass `--retraction-snapshot-ratio 0` to disable snapshot
  recovery explicitly. When the Host pool itself is exhausted or an image does
  not fit in the snapshot pool, the scheduler falls back to aborting the
  lowest-priority Host holder (preferring `Retracted` requests that release
  Host pages) or active resident.

When a request is aborted under capacity pressure, the scheduler releases its
history blocks and request slot and reports `CapacityAbort` (or
`ImageDoesNotFit` when snapshot/Host recovery cannot fit) to the client. To
continue after an abort, submit a new request.

The fixed hot allocation persists. Before another prefill/decode (PD) owner
uses a request partition, TokenSpeed invalidates that partition.
