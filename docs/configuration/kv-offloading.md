# Sparse KV offloading

Use this reference to configure sparse KV offload and understand its execution constraints, memory-pressure behavior, and client retry contract.

## Offload configuration

`--kv-offload-config` accepts a JSON object with three required fields (`layers`,
`hot_tokens`, `overlap`), a Host budget (`host_gb`, which may be omitted only when
a positive `--kvstore-size` supplies the unified Host budget), and one optional
field (`independent_host_groups`). The following table describes the fields:

| Field | Type | Purpose |
| --- | --- | --- |
| `layers` | Array of nonnegative integers | Unique target attention layer IDs. |
| `hot_tokens` | Integer | Hot-token capacity for each request, as a positive power of two. |
| `host_gb` | Number (optional if `--kvstore-size > 0`) | Finite positive Host budget in GiB; cannot be combined with a positive `--kvstore-size`. |
| `overlap` | Boolean | Explicitly enable or disable cross-layer prefetch. |
| `independent_host_groups` | Boolean (optional, default `false`) | Place fully offloaded `full_attention` groups in the unified Host pool (`primary_tier=Host`) decoupled from GPU LCM parents, when supported by the recipe. |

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

## Retraction snapshots and capacity aborts

Behavior under decode memory pressure depends on whether the resolved recipe
uses coupled offloading or independent Host groups:

- **Coupled offloading (`independent_host_groups: false`, or a recipe with no
  independent Host groups)**: Uses capacity aborts instead of snapshot recovery.
  TokenSpeed automatically disables its snapshot pool and rejects:
  - Positive `--retraction-snapshot-host-gb` or `--retraction-snapshot-ratio`
    values.
  - Positive `--retraction-snapshot-max-requests` values.
  - Nonzero `--debug-force-retraction-interval` values.

  An explicit `--retraction-snapshot-ratio 0` remains valid.
- **Unified Host pool (`independent_host_groups: true` on a supported recipe)**:
  Host-primary offloaded groups, Host L2 prefix cache (when KVStore is enabled),
  and retraction snapshots share one unified Host pool sized by `host_gb` (or
  `--kvstore-size`). Retraction snapshots are enabled by default on retracting
  roles using the shared Host pool with `retraction_parent_reserve`, and accept
  `--retraction-snapshot-max-requests`, `--debug-force-retraction-interval`, or
  `--retraction-snapshot-ratio 0` to disable retraction. Separate snapshot pool
  sizing (`--retraction-snapshot-host-gb` or positive
  `--retraction-snapshot-ratio`) is rejected. The unified Host pool cannot be
  combined with `--shared-l2-config`, `--peer-prefix-port`,
  `--kvstore-storage-backend`, `--disk-tier-paths`, `--kvstore-huffman-config`,
  GDS eviction, or `--kvstore-evict-tail-checkpoints-first`.

When no eligible retraction image fits—or when snapshots are disabled—the
scheduler releases the victim's history blocks and request slot and reports
`CapacityAbort` to the client. To continue after a capacity abort, submit a new
request.

The fixed hot allocation persists. Before another prefill/decode (PD) owner
uses a request partition, TokenSpeed invalidates that partition.
