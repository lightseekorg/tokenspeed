# KV cache tiers

Use this reference to configure prefix reuse across Host L2, Mooncake Store L3, a shared L2 pool, peer replicas, and local Disk. The following sections describe allocation, consistency, and failure behavior for each tier.

## Host L2 and Mooncake Store L3

Host L2, also called the Host KVStore after its `--kvstore-*` flags, is a
compact pinned buffer under the GPU cache (flat KV). It is on by default on
every role except encode; `--disable-kvstore` turns it off, and
`--kvstore-ratio` or `--kvstore-size` sizes it (see
[Host L2 sizing](#host-l2-sizing)). `--kvstore-storage-backend mooncake` adds
Mooncake Store as L3 under that buffer:

```text
GPU Device KV (L1)
  ↕ D2H / H2D
Host pinned buffer (L2 / flat KV)
  ↕ batch_put_from / batch_get_into
Mooncake Store (L3)
```

Host L2 and the retraction snapshot pool pack each group's payload independently
of Device strides. A shared Host parent fits the largest single group payload,
and each group fits as many whole children in it as possible. When that
payload is a recurrent-state checkpoint, or a replayable sliding-window page
that Host L2 never stores, the KV pages of every parent leave a gap smaller
than one page, so the parent may instead round up to a whole number of pages
of the KV group that stores the most Host bytes per token: those pages then
fill it without a gap, but every parent of the largest payload gains the same
bytes as slack. The parent rounds up only when that lowers the Host bytes per
cached token, assuming one State checkpoint per 8,192 cached tokens (a
request publishes only a few, so a prefix cache of long prompts holds far
fewer). Empty parents are available to every group, including recurrent
State; no group has reserved capacity.
Mirrored ranks must have the same Host packing; startup refuses local layouts
that would give the same Host block ID different meanings across ranks.

### Write policy

`--kvstore-write-policy` chooses when pages of the GPU prefix cache are copied
to Host L2:

- `write_through` (the default): on the fused and prefill roles, every page
  the GPU caches is also copied to the Host, which keeps it after the GPU
  evicts the page. The decode role copies nothing then: its Host L2 holds
  retraction images only.
- `write_back`: nothing is copied when a page is cached. When the GPU
  evicts cached pages to make room for a request, or to resume a retracted
  one, it copies them to the Host in the same scheduling step, and they can
  be reused from there once the copy completes.

Under `write_through`, `--kvstore-store-hold-max-plans N` and
`--kvstore-store-hold-max-blocks B` (which must be given together) let a
copy to the Host wait for a scheduling step that already carries other cache
work, so a decode-only step launches no copy: starting a copy costs a decode
step a fixed amount whatever its size. A copy waits at most `N` steps, and the
waiting copies at most `B` block transfers (GPU pages pinned); a step with a
prefill chunk, a step without a forward, a step where a request waits for
GPU memory, or one with another copy to or from the GPU takes every waiting
copy. Both 0, the default, wait for nothing. Positive values are refused under
`write_back`, without the local Host L2, and on a prefill or decode server,
where both 0 is accepted: every prefill-server step carries a prefill chunk or
no forward, so there is nothing to hold. Negative values are refused.

`write_back` lets the two tiers cache more together: the GPU and the Host
hold mostly different pages, up to about the sum of their capacities less
pages in use or in transit, where under `write_through` the Host spends its
room on a copy of what the GPU holds. Eviction trims a conversation from its
end, so the GPU keeps its beginning and the Host the rest, and a later
prompt resumes from both. The cost: a step that evicts must finish copying
the evicted pages to the Host before its forward pass can write over them,
so the copy adds to that step's time.

With local `write_back`, LRU and a cacheable State group, the optional
`--kvstore-evict-tail-checkpoints-first` ranks dirty Host-only partial-page
State checkpoints before other dirty Host-only entries during segment
placement. This favors page-aligned resume points over exact tails. By
default both use the same Host retention order.

For hybrid models, `--prefix-cache-evict-policy gds` with explicit
`--prefix-cache-gds-prefill-cost D E` coordinates Device and Host logical
retention. It requires prefix caching after role resolution; the vision-only
`encode` role disables that cache and rejects GDS. Enabling GDS requires an
engine whose bundled scheduler supports it. Default `lru` and disabled
checkpoint options leave optional native fields unset for older engines;
explicit unsupported options fail instead of being ignored.
Under write-back it reserves necessary Host copies before releasing
Device addresses; this may copy additional history needed for a legal Host
suffix. Pure migration and duplicate removal do not advance logical eviction
watermarks. Host pressure uses the same dependency contract. Under
write-through, an optional replica may be skipped to preserve another point's
only recovery route; sources remain pinned until ACK. See
[hybrid recovery eviction](../design/cache-concepts.md#hybrid-recovery-eviction).
The default `lru` policy retains the existing retention policy. With a Disk
tier, both policies reclaim safe clean Host copies before dirty entries.

GDS with Disk additionally requires `--prefix-cache-gds-disk-read-cost A B`,
where finite `A >= 0` is cost per read block and `B > 0` is cost per aligned
byte, in the same units as the prefill coefficients. The estimate sums unique
blocks across cache groups; it does not model queue delay or SSD concurrency.
Published Disk copies preserve recovery routes and lower Host placement cost;
Disk itself keeps its existing LRU/retention policy and requires write-back L2.
Cleaning follows current Host GDS scores, with history written before State.

See the [GDS calibration tools](https://github.com/lightseekorg/tokenspeed/blob/main/test/cache_gds_calibration/README.md) for
measuring prefill and native Disk costs, fitting `D/E` and `A/B`, and validating
the coefficients before exporting configuration; native collection defaults to
the eight-case `cases_quick.json` matrix.

`write_back` runs on every role. On `--disaggregation-mode decode` the
history a decode server evicted stays reusable from its Host: a later
request's remote admission loads its Host hit, and the prefill server sends
only the rest ([RFC 0005](../rfcs/0005-runtime-pd-roles.md)). Both cached and replayable sliding-window
groups are supported. It requires Host L2,
`--pipeline-parallel-size 1`, `--query-context-parallel-size 1` and no
`--kvstore-storage-backend`, and a model with at most 64 cache groups;
startup refuses it otherwise, the group limit once the model's cache groups are
built.

Under `write_back`:

- Clearing only the GPU cache, as `POST /release_memory_occupation` does
  when it releases only `kv_cache`, loses what only the GPU holds. The Host pages
  that continue a prefix only the GPU held stay in Host L2: they serve hits
  again once a request recomputes that prefix on the GPU, and otherwise leave
  through Host pressure eviction. `/flush_cache` clears both tiers under
  either policy.
- Not everything the GPU evicts reaches the Host: what a request releases
  itself, what nothing can resume from any more, and pages evicted together
  that the Host cannot fit as a whole are dropped.
- [KV cache events](observability.md#kv-cache-events) report a page the GPU
  evicts as `BlockRemoved` on the GPU and, once its copy lands, as
  `BlockStored` on the Host (medium `CPU_PINNED`). A router that reads only
  the GPU events does not see the Host's share of the reusable cache, which
  `write_back` makes larger.
- Under attention TP, every rank copies its own part of what the engine
  evicts to its own Host L2 (under `--kv-parallel-size`, the pages it owns),
  and an evicted page can be reused from the Host once every rank's copy has
  completed. Where every rank holds whole pages (an MLA cache without
  `--kv-parallel-size`), the ranks copy the same bytes: attention TP then
  multiplies the copy traffic without letting the Host hold more pages.

Elsewhere on this page, "write-back" means any copy from the GPU to Host L2,
whichever policy is set, not only the copies `write_back` makes. How the
scheduler implements the two policies is in
[cache concepts](../design/cache-concepts.md#the-coordinator-layer-csrccachecoordinator)
and, for `write_back`,
[scheduler §3.1](../design/scheduler.md#31-p--prefill-worker) and, on the
fused role,
[§3.3](../design/scheduler.md#33-fused--one-engine-everything-local).

### Proactive Device eviction

By default, the scheduler evicts cached blocks on demand. To spread the
work across rounds under sustained cache pressure, enable prefix caching
and set both options together.

```bash
--kv-cache-proactive-eviction-watermark 0.95 \
--kv-cache-proactive-eviction-fraction 0.5
```

The watermark is the target fraction of Device KV capacity in use and
must be between 0 and 1, exclusive. The fraction sets how much of the
remaining gap to recover per round and must be greater than 0 and at most
1. At 99% occupancy, the settings above target 97% in the next round.
Live references and cache layout can limit reclamation. Admission can
still use all available space.

Smaller, more frequent evictions can reduce tail latency when a full cache
would otherwise trigger a large eviction during admission. They can also
increase total scheduling CPU time, especially when each round places
write-backs on Host. Compare both planning CPU time per token and high
percentiles of the interval between batches on your workload.

Omit both options to disable proactive eviction. They are incompatible
with `--disable-prefix-caching` and the encode role.

### Host L2 sizing

`--kvstore-size` (gigabytes per rank) wins over `--kvstore-ratio` (a multiple
of this rank's Device LCM block count, 2 by default). Host parents use compact
payload geometry, so the ratio counts parents rather than allocated bytes. Use
`--kvstore-size` to request a byte budget. A parent rounded up to whole KV
pages, as described earlier, is less than one KV page
larger than the largest payload, a large share when it holds few pages: with
Qwen3.8-Flash-Next and FP8 KV it grows 4.3% at attention TP 1 and 2, 16% at
TP 4 and 39% at TP 8, where the recurrent state keeps splitting across the
ranks but the two KV heads stop at TP 2. Sizes that count parents (the
ratios and the derived retraction snapshot pool) pin that much more Host
memory; the gigabyte sizes keep their byte budget.

Every rank of a node pins its Host buffers at the same point of startup, so
each rank checks the Host L2 and the retraction snapshot pool against an
equal share of the Host memory its node has available, less
`--kvstore-host-headroom-gib` per rank (10 GiB by default).
Available means the smaller of the host's free memory and
what the process's memory cgroup still allows (its limit, `memory.max` or
`memory.high` on cgroup v2, less its usage with page cache counted as free;
the tightest limit over its cgroup and the ones above it, found through
`/proc/self/mountinfo`), so a container or a Slurm step is sized against its
own limit; the sizing warning and the refusal name which one was used.

Each buffer counts at the size its configured pinned
allocator reserves. When the CUDA/ROCm allocator supports it, the launcher sets
`pinned_max_round_threshold_mb:1024` as the default before starting the ranks.
Allocations up to 1 GiB round to a power of two; larger buffers use their
requested size.
This avoids reserving 274.88 GB for a 140 GB L2 buffer. Allocators without this
option keep their native defaults.

The capability probe has a 60-second timeout. Probe failures stop startup.
Explicit thresholds and other allocator options are preserved. To override the default, set
`PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:<MiB>` before launch;
the legacy `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` variables
take precedence, in that order. The check reads the effective allocator
settings. A `pinned_max_cached_size_mb` limit also disables rounding above
its threshold and releases those blocks when unused; it limits individual
block size, not total cached bytes. Device backends without allocator
snapshots retain the conservative power-of-two estimate.

On Linux, enable `--kvstore-release-checkpoint-cache` to ask the kernel to
reclaim clean checkpoint pages before allocating the Host cache.

A ratio size larger than a rank's share is capped to the largest whole-LCM
buffer that fits under those allocator settings beside its snapshot pool,
with one size agreed across ranks. Each rank logs the requested and capped
size. An explicit
`--kvstore-size` may lose whole LCM blocks to keep alignment padding within its
original pinned reservation, when at least one block remains. A size that still
does not fit is refused at startup, as is a share without room for a single
LCM block. Every rank must also resolve the same page counts: startup compares them across the
ranks and refuses a difference on every rank. A size in gigabytes is a
different page count wherever the ranks' LCM blocks differ in bytes, as
they usually do on pipeline stages, which store different layers, so with
`--pipeline-parallel-size > 1` size Host L2 with `--kvstore-ratio` rather
than `--kvstore-size`.

An external Host L2 allocator caps both `--kvstore-ratio` and `--kvstore-size`
to the smallest requested or available whole-LCM block count across scheduler
ranks, with the capped size logged. An unreadable external pool or a rank
without capacity for one block still stops startup.

### Lossless Host KV compression

Use `--kvstore-huffman-config` to pack more full-history KV blocks into each
Host L2 parent. It is off by default. This requires a single rank, local L2
with kernel IO, prefix caching, LRU and `write_back`. Shared L2, L3, Disk and
peer prefix sharing cannot participate in local overflow reservations.

For a layout that normally fits two KV blocks per parent, one possible
configuration is

```sh
--kvstore-write-policy write_back \
--kvstore-huffman-config '{"packing":3,"online":{"target_pages":96,"groups_per_kind":16}}'
```

- `packing` is the requested number of KV blocks per parent. Choose a value
  above the raw packing. The worker derives the aligned slot size from its
  merged target and draft layout. If multiple full-history groups exist,
  specify `group_id`. Each participating layer needs equal-size K and V fields
  in a common byte arena.
- The scheduler reserves one overflow slot per codec page of up to 64
  tokens before write-back. Slots share the Host L2 pool with KV and state
  blocks. The write acknowledgment frees unused slots. A raw page retains
  its slot until the last reference to the KV block is released. Empty
  parents return to the shared pool. A write must fit as a whole, including
  its temporary reservations. The `Host Huffman L2` startup log reports
  `tail_slots_per_parent`, the number of slots per overflow parent.
- `chunk_blocks` optionally sets the maximum KV blocks processed together on
  the GPU, up to the Device group's block count. By default each raw buffer
  fits 32 MiB or one larger block, capped by that count. Larger chunks reduce
  launches but increase GPU memory use. With 3.25 MiB blocks, raising
  `"chunk_blocks"` from 9 to 64 adds about 358 MiB for reads, including slots
  and tails. Online calibration or staged writes require the same amount
  again for writes. A saved codebook with direct writes needs only the read
  buffers. The `Host Huffman writer` startup log reports the selected writer
  and whether staged buffers were allocated. The whole write still reserves
  its tails up front.
- Choose exactly one codebook source. `online` learns from the first
  `target_pages` codec pages on each start. All pages written during calibration and
  background table construction use raw storage and retain their tails.
  A later write installs the finished table for subsequent encoding.
  For reuse, replace
  `"online":{...}` with `"table_path":"/path/to/table.npz"` on the worker.

For offline calibration, save a representative sample as a `uint8` NumPy
array with axes `[page, K/V, layer, token, byte channel]`, keys first.
Use the serving model's consumer order and omit padding and unused rows.

```sh
python -m tokenspeed.runtime.cache.l2.calibrate_kv pages.npy tables.npz --groups-per-kind 16
```

Choose at most one group per layer-channel pair and at most 128 per kind.
The saved table covers all 256 byte values, including unseen ones. Reuse it
across starts with the same model and layout. A shape check cannot detect
a change in field order.

### Requirements and deployment

L3 requires Host L2 (omit `--disable-kvstore`) and currently supports PP=1.
Cyclic KV-page sharding (`--kv-parallel-size`) is supported when the payload is replicated within
each owner subgroup; head-partitioned payloads in a sharded group are
rejected at startup. Existing model and parallelism restrictions still apply.
Use a scheduler built from the matching runtime source.

Deploy a Mooncake master and storage providers before starting inference.
The master holds metadata; providers hold the cached bytes. Providers backed
by CPU DRAM need no GPU memory. Set `global_segment_size` to `0` in inference
workers to use those providers without mounting storage in the workers.
Reuse after inference restarts requires the master and providers to retain
the objects. `--kvstore-size` sizes each rank's Host L2, not the shared L3
capacity. Account separately for provider segments and client staging memory.
A positive `global_segment_size` mounts storage in the inference workers;
TokenSpeed divides it across attention-TP × PP ranks, using the resolved
`mapping.attn.tp_size`, so their total matches the configured size.

Pass client settings as JSON in
`--kvstore-storage-backend-extra-config`. For example, a client using a
separate DRAM provider over RDMA:

```json
{
  "master_server_address": "store.example:50051",
  "local_hostname": "10.0.0.2",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "rdma",
  "global_segment_size": 0,
  "tenant_id": "example-model",
  "async": {
    "max_operations": 32,
    "max_keys_per_operation": 256,
    "wait_timeout_ms": 2000,
    "ready_timeout_ms": 1000,
    "clear_cache_drain_timeout_ms": 500,
    "max_prefetch_tokens": 8192,
    "query_workers": 2,
    "read_workers": 2,
    "write_workers": 1
  }
}
```

Set `local_hostname` to this node's reachable address. For RDMA, validate
connectivity between all clients and providers and set `device_name` when a
specific HCA is required. `device_name` applies to every rank on the node. To
give each rank the NICs nearest its GPU, set `device_names` instead: a list
indexed by local GPU, as in the [shared L2 pool](#shared-l2-pool-configuration),
with one entry for each local GPU index. On a two-GPU node,
`["rdma0", "rdma1"]` gives GPU 0 `rdma0` and GPU 1 `rdma1`. Each rank then
registers its share of Host memory
on its own NICs only, rather than every rank registering on every NIC. Set one
or the other, not both. The default protocol is `tcp`; choose `rdma`
explicitly. Without JSON connection settings, the client reads
`MOONCAKE_MASTER` / `MOONCAKE_CLIENT` and the other Mooncake environment
settings. `global_segment_size` defaults to 4 GiB, so explicitly set `0` for
clients that must not mount storage. The default tenant is `default`.

### Asynchronous preparation before admission

Queries and GETs hold no Device pages or request-pool slots. Once a GET has
retired on every owner, rows with full-length success on every owner become ordinary Host entries.
The group matcher chooses the reusable prefix, which may be shorter than
requested. A soft deadline permits local computation while native I/O keeps
its Host references until retirement. A result detached by timeout or
cancellation cannot publish data. Unknown native retirement quarantines the
buffers and blocks new L3 work in that cache generation. An accepted full-clear
recovery isolates those references and permits L3 in a fresh generation using
remaining Host and operation capacity; it never frees the unsafe buffers merely
because the clear succeeded. Valid L2 hits and ordinary computation can continue.
D2H publication and Device-source release
wait for replica copy agreement, independently of L3 PUT. The PD prefill role
can prepare L3 hits; decode receives its missing cache from the prefill peer.

### Asynchronous settings

The `async` object tunes this single execution path. The following table lists
its defaults. Unspecified settings use these defaults, and unknown options are
rejected:

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_operations` | `32` | Outstanding operations, including undelivered completions, Ready holds, and quarantine |
| `max_keys_per_operation` | `256` | Key limit per query, GET, or PUT |
| `max_host_blocks` | `max(1, min(256, host_blocks // 2))` | Logical Host references across operations, Ready holds, and quarantine; `host_blocks` is the Host pool's blocks in its densest group (the usable LCM parents times the largest packing) |
| `metadata_entries` | `max(1, host_blocks * 4)` | Limit for negative-key metadata and for backup candidates |
| `min_prefetch_tokens` | Model prefix granularity | Minimum extension beyond the local hit worth preparing |
| `max_prefetch_tokens` | `8192` | Maximum extension beyond the local hit, rather than a prompt-length limit |
| `wait_timeout_ms` | `2000` | Shared soft wait budget for query and GET |
| `ready_timeout_ms` | `1000` | Hold time for completed Host results awaiting ordinary admission |
| `clear_cache_drain_timeout_ms` | `500` | Full-clear budget for healthy outstanding L3 work to retire through normal rounds; `0` skips this wait and isolates pending work immediately |
| `query_workers` / `read_workers` / `write_workers` | `2` / `2` / `1` | Independent executor worker counts |
| `failure_threshold` / `recovery_interval_ms` | `1` / `30000` | Backend-health failure threshold and recovery-probe interval |
| `queue_high_operations` / `queue_low_operations` | `min(8, max_operations)` / high divided by two, rounded down | Queue-count admission watermarks |
| `queue_high_bytes` / `queue_low_bytes` | `268435456` / `134217728` | Queued payload-byte watermarks (256 / 128 MiB) |
| `operation_high_age_ms` / `operation_low_age_ms` | `500` / `250` | Oldest queued/running operation age watermarks |

Prefetch length is also constrained by keys, Host references, and group
geometry: Full history, SWA windows, and State checkpoints must fit together.
Raising `max_prefetch_tokens` alone does not guarantee a longer restore.
`max_host_blocks` is a logical-reference budget, not bytes or a per-worker
quota, and cannot exceed `host_blocks`. A hybrid model's GET holds every KV
page under the State checkpoint it restores, so a long prompt needs a budget
of at least its KV pages up to that checkpoint, plus the checkpoint. PUTs may use at most
half of the operation and Host credits, rounded down, to leave room for reads.

`clear_cache_drain_timeout_ms` accepts integers from `0` through
`(2**63 - 1) // 1000`; booleans, negative values and non-integers are rejected.
Use the same budget on all cooperating ranks. Clear decisions are agreed across
the replica and attention-DP ranks: if any rank's budget expires, all select
isolation together. An active-generation unsafe result skips healthy draining
and enters recovery directly. Setting `0` changes only the wait policy; it does
not claim native retirement or release unsafe references. This budget does not
bound the ordinary synchronous remote namespace purge RPC.

Any high watermark closes new L3 read/write admission; all observations must
reach their low watermarks before it reopens. The gate bypasses new requests'
L3 preparation and drops nonowning backup candidates. Already submitted I/O
keeps its lifetime and deadlines; completions, ordinary forward work, and L2
publication continue. Pressure admission and backend health are independent.
See [asynchronous L3](../design/async-l3-cache.md) for queue and ownership
invariants. The four legacy `--kvstore-prefetch-*` arguments are removed.

### Object compatibility and maintenance

Each packed Host `CacheBlock` is one object, keyed as
`{tsl3-<sha256>}_{content_hash}|g{group}|o{page_offset}|r{object_rank}|c0`.
For replicated groups, `object_rank` is the attention-TP rank; for cyclic
page groups it is `tp_rank // shard_count`, independent of which cyclic owner
allocated the block. The literal `c0` is a reserved format field.
The namespace isolates loaded target/draft checkpoints, explicit weight
versions, packed Host layout, parallel geometry (including ordered group shard
counts for page-sharded layouts) and cache-producing runtime
choices. Different compatibility epochs start cold caches. See
[cache concepts](../design/cache-concepts.md) for the identity contract.

Host eviction leaves shared objects intact. A full clear first checks non-storage
owners, then gives healthy L3 work its configured drain budget. If it retires,
the normal clear purges the shared namespace. Otherwise recovery detaches old
storage tickets, clears local indexes and starts a fresh cache generation while
retaining every old I/O reference; this path performs no remote purge. Remaining
Host and operation credits support subsequent L2, L3, and recomputation. Repeated
unknown I/O can exhaust that retained capacity and still require a restart to
reclaim it safely. Device/PD/tier transfers and unrelated pinned owners can still
refuse clear. The normal remote purge remains a synchronous administrative RPC;
neither preparation deadlines nor the healthy-drain budget bounds it, and purge
failure prevents local clearing on that path. With L3 enabled, weight updates
require an explicit `weight_version` and a successful flush; the
metadata-only `/update_weight_version` endpoint is rejected. Independent
inference jobs sharing a namespace are outside this flush agreement.

Omitting `--kvstore-storage-backend` creates no L3 executor, workers or SDK
client. `--kvstore-storage-backend memory` selects an in-process test store;
it is separate from Mooncake's distributed DRAM mode. The engine host loads
the Mooncake store client from the Mooncake wheel's `libmooncake_store.so`
(the store's C ABI), which `tokenspeed-kernel` installs;
`TOKENSPEED_MOONCAKE_STORE_LIBRARY` names another build. CPU tests cover the
scheduler, executor, and replica agreement; GPU tests cover packed-byte
D2H/PUT/GET/H2D round trips. See the
[validation scope](../design/async-l3-cache.md#initial-scope-and-validation)
for native Mooncake test requirements.

Mooncake Store is the offload backend. PD KV transfer still uses the
separate Mooncake TransferEngine (`--disaggregation-transfer-backend`).
On a host whose address is IPv6, the PD transfer engine sets `MC_USE_IPV6=1`
(unless it is already set) so Mooncake's handshake uses IPv6. The Mooncake L3
store client reads `MC_USE_IPV6` on its own when the store starts. If the L3
store runs on an IPv6 host, export `MC_USE_IPV6=1` yourself.

## Shared L2 pool

`--shared-l2-config` joins a rank to one paged pool that every rank of a
deployment's prefill and fused instances uses in place of its Host L2: one cache index and one eviction
policy (the Host L2's), with the bytes spread over the nodes' host memory. A
prefix one rank computed is loaded by any rank on any node, straight from the
pool into its GPU cache by RDMA.

### Scope of the first version

Prefill and fused instances with attention TP 1
(attention DP is fine), replicated cache groups (no KV sharding:
`--kv-parallel-size` above 1 is refused) and `--pipeline-parallel-size 1`. A
rank passes `--disable-kvstore`: the pool takes
the Host L2's place and the rank allocates no Host memory for it. The pool is
written when a page is published, so `--kvstore-write-policy` stays at its
default (`write_back` is refused). It cannot be combined with
`--kvstore-storage-backend` or KV offloading, and `--enable-memory-saver` is
refused: the pool's client registers the Device cache memory for RDMA once,
and nothing registers it again after a memory release and resume. Peer
prefix sharing (`--peer-prefix-port`) is refused: it needs the local Host L2,
which `--disable-kvstore` turns off, and the scheduler's configuration check
refuses the pair as well. A `DSPARK` draft that needs captured-context replay is refused,
as it is with the local Host L2: the Host tier cannot restore a
drafter-private context. Pool ranks never retract: a fused instance runs
without a retraction snapshot pool and refuses the
`--retraction-snapshot-*` and `--debug-force-retraction-interval` overrides.
`--enable-startup-requests` is refused: the flush after the startup requests
clears the rank's own caches, so their prefixes would stay in the pool.
Weight loads (`update_weights_from_distributed`, `update_weights_from_disk`,
`update_weights_from_mooncake`) and forward reloads (`reload_forward`) are
refused on a rank with a pool, with the message "a shared L2 pool holds KV of
the weights and forward the server started with; restart the ranks and clear
the pool instead": a rank is admitted by the checkpoint it loaded at start,
and the pool would go on serving KV of the old weights or the old forward.

### Owner and provider services

Two services run beside the engines (`python -m
tokenspeed.runtime.cache.shared_l2`); nothing starts them for you. Start the
owner, then the providers, then the engines.

* `owner`: one per deployment. It serves the cache index and holds no bytes.
  Its service runs in the engine's host extension and logs as a rank's host
  does, to stderr (`TS_HOST_LOG` sets the level).

  Every flag in the following table is required:

  | Flag | Meaning |
  | --- | --- |
  | `--address tcp://HOST:PORT` | Where the ranks and providers reach it. There is no authentication: bind it to a cluster-internal address. |
  | `--num-providers K` | Provider processes to wait for (a node may run several). The pool is built when all `K` have joined and the first rank reports its cache geometry: the owner takes that rank's LCM block size and cuts each provider's bytes into whole blocks (a provider smaller than one block stops the pool from being built: every rank's start fails with that provider's name and both byte counts). The pool's size is fixed from then on. |
  | `--headroom-lcm-blocks H` | When fewer than `H/2` LCM blocks are empty, a write evicts back up to `H` in one pass. |
  | `--client-timeout-s S` | A rank silent for `S` seconds loses its pins and reservations, and the owner answers its next request with an error, which stops the rank's engine. A rank pings the owner whenever it has had no release or touch to send for 5 seconds; a ping fails after at most the rank's `request_timeout_ms`, and the engine's loop reads the failure at the head of its next round (an idle rank runs a round about every 10 ms). A running rank that cannot reach the owner therefore stops about 5 seconds plus its `request_timeout_ms` after the owner last heard it: keep `S` well above that, so that it stops before the owner drops its pins, and well above any pause a rank process can take (the frozen rank under [Known limits](#known-limits)). |
  | `--checkpoint-retention-requests R` | `--checkpoint-retention-requests` of the scheduler, counted over the lookups of every rank together, hit or miss. One prompt can count twice if the owner handles both a provisional lookup during a forward and its admission refresh. Each counts even on a miss or if the rank later discards the reply. A Device-only hit that requires no owner lookup does not count. A rank's own default is 16 x its batch size; for the pool use about 16 x the sum of the ranks' batch sizes. `0` ranks every entry by its own last use. |
  | `--checkpoint-retention-leaf-distance D` | As the scheduler's option of that name. |

* `provider --owner-address ADDRESS --hostname HOST --device-name NICS --bytes B`: one
  or more per node, each a process hosting `B` bytes of pool memory registered
  for RDMA on the NICs it names. A provider
  announces its memory once, at start, and the owner counts every
  announcement as one provider: a provider that is started again counts as one
  more until `--num-providers` have joined, and is refused after that. The owner
  cannot tell that the earlier one's memory is gone, so restart the owner
  together with a provider.

  A provider does not bind its CPUs or memory to a NUMA node. On a node with
  several NUMA domains, run one provider per domain under `numactl` and give
  it the NICs of that domain (`cat /sys/class/infiniband/NIC/device/numa_node`),
  so that a provider's memory and the NICs that read and write it are in one
  domain. `--num-providers` counts each of these processes.

  The following example starts one provider for each of two NUMA domains.
  Replace `HOST:PORT` with the owner address, `NODE` with the node's reachable
  hostname, `B` with the provider's memory size in bytes, and the example NIC
  names with the NICs for each NUMA domain:

  ```bash
  numactl --cpunodebind=0 --membind=0 python -m tokenspeed.runtime.cache.shared_l2 provider \
      --owner-address tcp://HOST:PORT --hostname NODE --device-name mlx5_0,mlx5_1 --bytes B
  numactl --cpunodebind=1 --membind=1 python -m tokenspeed.runtime.cache.shared_l2 provider \
      --owner-address tcp://HOST:PORT --hostname NODE --device-name mlx5_2,mlx5_3 --bytes B
  ```

The owner keeps everything in memory, and a provider announces its memory
only when it starts: a restarted owner waits for new providers and knows none
of the ranks that joined the owner before it. **A restart of the owner is
therefore a restart of the providers and of the ranks too:** stop the ranks,
the owner, and the providers, then start the owner, the providers, and the
ranks again. A rank that is still running when its owner goes away stops by
itself, at its first request the owner does not answer.

A provider that is stopped or killed stops the ranks that use it: a load whose
RDMA read fails and a write whose RDMA copy fails each stop the rank's engine
and, under attention DP, its whole instance.

A rank that is stopped or restarted does not release what it holds at the
owner. The owner drops that client's pins and reservations once it has been
silent for `--client-timeout-s`, which it checks every quarter of that time.
Until then the pages they cover are not evicted. A restarted rank joins the
pool as a new client.

### Shared L2 pool flushing

The engine's cache flush clears a rank's Device cache and leaves the pool as
it is. To empty the pool, send the owner `clear`. Replace `HOST:PORT` with the
owner address:

```bash
python -c "from tokenspeed.runtime.cache.shared_l2.wire import OwnerConnection as C; print(C('tcp://HOST:PORT', timeout_ms=5000).request('clear'))"
```

It answers `cleared: False` and changes nothing while a rank holds pins or
reservations. Those of a rank that is gone count until the owner has dropped
them: after stopping the ranks, `clear` succeeds within 1.25 x
`--client-timeout-s`. `request('stats')` shows the pool's counters, its
providers and how many ranks have joined.

### Shared L2 pool sizing

The pool is laid out as a rank's compact Host L2: one LCM block is
as large as the largest block of any cache group, a KV group packs as many
pages into a block as fit, and a State checkpoint takes one LCM block for each
State group. A pool therefore holds about `pool bytes / (State groups x LCM
block bytes)` checkpoints, less the blocks its KV pages take. A rank logs the
block size when it joins (`shared L2 client ... joined: ... LCM blocks of N
bytes`). Measured on K3 with attention DP: an LCM block of about 143 MiB and
about three LCM blocks (about 429 MiB) a checkpoint, so about 150 checkpoints
in a 64 GiB pool.

### Shared L2 pool configuration

The following JSON example shows a rank's shared L2 configuration. Replace
`HOST:PORT` with the owner address and the example RDMA device names with the
devices for your local GPUs:

```json
{"owner_address": "tcp://HOST:PORT",
 "device_names": ["mlx5_0,mlx5_1", "mlx5_0,mlx5_1"],
 "request_timeout_ms": 2000, "join_timeout_s": 600,
 "read_workers": 4, "write_workers": 4,
 "scheduler": {"max_writes_in_flight": 4, "max_keys_per_write": 512}}
```

The following table describes every field in the rank's JSON configuration:

| Field | Meaning |
| --- | --- |
| `owner_address` | The owner's address. |
| `device_names` | A list: the RDMA devices of each local GPU index, as Mooncake names them. Name the fastest GPU-side NICs. |
| `request_timeout_ms` | How long a request may wait for the owner's answer, from the moment the rank sends it. A request that passes it has failed, which stops the rank's engine: set it above the longest pause the owner can have. A lookup holds the rank's scheduling until it is answered or has failed, for up to this long. |
| `join_timeout_s` | How long a starting rank waits for the pool to be ready; the rank fails to start after it. |
| `read_workers` | Threads reading one load's providers in parallel. A layer is read with one request for each provider that holds its pages, so more threads than providers are never busy. |
| `write_workers` | Threads writing newly published blocks to the pool. |
| `scheduler.max_writes_in_flight`, `scheduler.max_keys_per_write` | Writes in flight at once, and blocks in one write; Device blocks stay pinned only while their write is in flight. |

Before it plans a round, the engine's loop sends the owner one request with
the lookup of each waiting prompt that has none yet, and waits for the answer.
A prompt the pool holds no prefix of is a miss and is computed.

A write reserves pool pages for newly published blocks, copies the blocks by
RDMA and commits them. A block the owner gives no page (the pool holds it,
another rank is writing it, or the pool has no room) is skipped. A rank tells
the owner when it is done with a hit (a release) and when it reuses blocks of
its own GPU cache that the pool holds too (a touch), and pings it whenever it
has had neither to send for 5 seconds.

With `--kv-events-config`, a pool rank reports the Host entries that stand
for the pages of a hit with the Host medium (`CPU_PINNED`) for as long as it
holds the hit, although the bytes are in the pool.

### Shared L2 pool failure behavior

A starting rank repeats its hello until the pool is ready; after the join no
request is sent twice, and a rank does not serve without its pool. Each of
these failures stops the rank's engine, as a failed forward does; under
attention DP the other ranks of the instance stop with it (they report that a
rank left the mesh):

| What fails | How |
| --- | --- |
| A lookup | The owner does not answer within `request_timeout_ms` (after a restart of the owner too: the rank's next request leaves on the connection to the earlier owner and is lost), answers with an error (an owner that does not know the rank answers so: it dropped the rank after `--client-timeout-s` of silence), or answers with anything but one well-formed hit for each prompt. A failed lookup is never taken for a miss. |
| A write | Its reservation or its commit is not answered within `request_timeout_ms` or is answered with an error, or its RDMA copy fails (a dead provider included). |
| A release, a touch, or a ping | It is not answered within `request_timeout_ms` or is answered with an error. |
| A load of an admitted prompt | A provider died or an RDMA read failed (reported after the RDMA retries, some seconds), or a hit named a page the pool does not have (refused before any read). The forward already depends on the pages; none of its results is returned. |

The engine's loop reads a failed write, release, touch or ping at the head of
its next round, before that round plans, on an idle rank as on a serving one.

### Known limits

* An owner that is paused or unreachable for longer than `request_timeout_ms`
  stops every rank that uses the pool.
* After a restart of the owner every rank has to be restarted.
* A rank process that is frozen for longer than the owner's
  `--client-timeout-s` loses its pins and reservations at the owner. After it
  resumes, and until its next poll or request to the owner fails and stops it,
  a load may read pool pages that now hold another rank's blocks, and a write
  that was in progress may finish into pages the owner has since given to
  another rank. That rank's entry then serves wrong KV to every rank that hits
  it, until it is evicted. Nothing in the engine guards against this: keep
  `--client-timeout-s` well above any pause a rank process can take, and send
  the owner `clear` after a rank was frozen for that long.

The owner admits a rank by two checks: its cache geometry (prefix page, group
kinds and packing, LCM block bytes) and its deployment identity, the one L3
names its objects under (checkpoint, cache layout and quantization, attention
backends, and runtime compatibility). The first rank sets both; a rank that
differs is refused at start.

A load reads the pool pages layer by layer, `read_workers` providers at a
time, and the forward waits per layer as for a Host L2 load. It needs GPUDirect
RDMA writes ordered for the GPU that owns the memory and CUDA stream memory
operations; a rank refuses to start on a device without either.

Not in this version: a pool that survives its owner, providers joining a
running pool, a quota per rank, one pool for several models, KV sharding, and
attention TP above 1.

## Peer prefix sharing

`--peer-prefix-port PORT` lets replicas reuse each other's cached prefixes
(design: [RFC 0004](../rfcs/0004-peer-prefix-sharing.md)). A request the
router sends with a holder (`peer_holder`, the holder's `host:port`) asks
that replica for a recoverable prefix. The reader fetches missing pages into
Host cache. Ordinary prefill admission allocates Device pages for load-back
and the remaining prompt. Every replica serves its own
cache the same way. If the holder does not answer, or a read fails, the
request computes the prefix itself.

Each engine tells its frontend both facts a router picks a holder by when it
registers: `peer_prefix_endpoint`, the exact name a request gives as
`peer_holder`, and `peer_prefix_identity`, the digest of its cache namespace.
A read needs equal digests. While both engines serve the weights they started
with, a Prefill or fused engine can read from any engine that registered its
digest, and from no other. A Decode engine reads from nobody, but others can
read from it.

The digest is a snapshot of the engine's start, and a live weight update does
not register a new one. Runtime matching after an update depends on
`--enable-memory-saver`:

* Without `--enable-memory-saver`, an update that does not change
  `weight_version` (including `flush_cache=False` updates, the default for
  `update_weights_from_distributed`, and `flush_cache=True` updates that repeat
  the current `weight_version`) leaves the startup identity active, so engines
  with equal startup digests still match and transfer KV across different
  weights rather than falling back to local compute. A flushed update that
  changes `weight_version` invalidates and disables peer admission on that
  engine until it restarts: peer reads to or from that engine fall back to
  computing the prefix locally, and it never matches new peers before
  restarting.
* With `--enable-memory-saver`, resuming KV memory after a live weight reload
  installs a new live identity without restarting. Equal startup digests then
  no longer promise a match, and only in this mode do different startup
  digests stop ruling one out. A request naming a holder without a live match
  computes the prefix itself, and a router pairing by digest finds an updated
  engine's new peers only after that engine restarts and registers again.

### Peer prefix sharing configuration

The following table lists the peer prefix sharing flags and their defaults:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--peer-prefix-port` | off | One public peer control port per node, shared by its attention-DP ranks. |
| `--peer-prefix-preconnect` | off | Warm reader links within one memory domain on KV resume before publishing the restored layout. Cross-engine links remain cold. Decode-only workers and workers without peer sharing or Memory Saver log a warning and skip warmup. |
| `--peer-prefix-host` | detected | The host others reach the endpoint at. Rank zero is named `host:PORT` and rank `r > 0` is named `host:PORT/r`, and a holder hint must name it exactly so. |
| `--peer-prefix-answer-timeout-ms` | 50 | How long a request waits for each of the holder's answers (lookup, pin, release). |
| `--peer-prefix-min-fetch-tokens` | 256 | Minimum possible gain over the local prefix needed to issue a lookup. A valid reply can extend the prefix by fewer tokens. |
| `--peer-prefix-landing-tier` | required on readers | Prefill and fused readers use `host`. Omit on decode-only holders. Older Decode launchers may still pass `device` or `host`. |
| `--peer-prefix-max-host-landing-size` | half the usable Host L2 size | Maximum decimal GB per reader rank (1 GB = 10⁹ bytes). In-flight and ready landings share this budget. Values at or above the usable L2 capacity allow the full pool. Omit on decode-only holders. |

### Peer prefix sharing requirements

Peer sharing requires prefix caching. Prefill and fused workers also require
Host L2 (omit `--disable-kvstore`). A Decode worker receives its prompt through
the [PD path](../rfcs/0005-runtime-pd-roles.md) and offers the prompt and
generated tokens to subsequent Prefill requests. With Host L2 enabled, use
`--kvstore-write-policy write_back` to retain pages evicted from Device.

A TP1/KVP1 Decode worker can serve device-resident prefixes with
`--disable-kvstore` and a configured
`--peer-prefix-port`. Omit the Host write-back policy in this mode. A
TP8/KVP8 Prefill worker can read the resident history, including draft cache
fields. Once the Decode worker evicts those pages, it cannot serve them.

Peer sharing is refused with
`--kvstore-storage-backend`, `--pipeline-parallel-size > 1`,
`--query-context-parallel-size > 1`. KV-page sharding
requires the [sharded peer protocol](../rfcs/0004-peer-prefix-sharing.md).
RDMA devices come from `--disaggregation-ib-device`.

Each RDMA device registers the whole Host L2 pool and Device cache. If a large
pool stops startup with
`peer prefix sharing: registering N bytes at ADDRESS failed (-202)`, back it with
2 MiB pages as described in
[RDMA registration of the Host pool fails](../operations/host-memory-troubleshooting.md#rdma-registration-of-the-host-pool-fails).

Replicas read
each other within one namespace when their configured model and draft revisions,
cache layout, and numerical settings are compatible. Deploy the same weights on
all peers and identify each generation with the same `--weight-version`. At
startup, rank 0 warns if the version is left at its default and any loaded target
or draft revision is unpinned. Live peers trust the configured versions.
A flushed weight update must name its `weight_version`,
which moves the namespace, as it does for L3.

With `--enable-memory-saver`, single-member unified, Prefill and Decode
replicas (attention TP1/KVP1) can share KV using local cache tiers and an
explicit weight version. Readers land in Host memory. Ordinary target-only KV
requires identical layouts. Workers with the same served model name may keep
identical checkpoints in different local directories. Qwen3 resolves the backbone
prefix from checkpoint tensor names. A checkpoint containing both spellings of
the same backbone tensor is rejected. A custom state recipe supplies its ABI
and, when present, the retained DFlash draft's weight identity and layout.
On Ascend, CPU-backed target weights preserve reusable Device KV across a same-checkpoint sleep.
Disk reloads require released KV, a complete flushed load and an agreed version.
Publish the complete checkpoint before starting a load and keep its files stable
until the load returns. Each load fingerprints the local checkpoint contents,
including paths under the Hugging Face snapshot cache. If the loader can read
the shards but cannot fingerprint the local checkpoint, the worker serves with
a private peer identity for that load. Run:ai object-store loads use the versions
of the selected shards, including indexed subdirectories. With `sharded_state`,
each replica fingerprints the parts loaded for its rank. When a forward uses
other ranks’ weights, its identity also includes their ordered fingerprints.
An independent replica
reads Run:ai shards locally during a disk reload.
Later loads may reuse the directory. Weights can change
on reload, but each worker keeps the model configuration it started with. Peers
must agree on that configuration, including settings such as RoPE, to reuse KV.
A CPU-backed peer refuses a disk reload before flushing its cache if startup
repacked its weights. It also refuses updates it cannot validate as complete.
A WeightStore request requires a configured Model Updater. After a refusal the
peer can resume with its resident weights.
The worker retains the identity of its loaded checkpoint across remaps, including
when a WeightStore updater is configured. A dummy bootstrap uses a private
identity. Only a complete, replica-wide WeightStore commit moves a worker into
the shared store version.
Call `resume_scheduler` after restoring all memory regions.
Separate calls to restore KV and graph memory leave scheduler dispatch paused.

## Local Disk tier

`--disk-tier-paths DIR [DIR ...]` caches prefixes on the node's local SSD
below Host L2 (design: [RFC 0006](../rfcs/0006-disk-tier.md)). Each rank keeps
one file in one of the directories, sized by `--disk-tier-size-gb`. Host L2
writes the entries the GPU evicted into it in the background, and a prompt
whose prefix only the file holds waits while it is read back into Host, then
is admitted as a Host hit. The file is recreated empty at every start: its
contents never outlive the process. The directories must be on a file system
that supports `O_DIRECT` (XFS or ext4, not tmpfs).

### Local Disk configuration

The following table lists the local Disk flags and their defaults:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--disk-tier-paths` | off | One directory per drive; ranks spread over them. |
| `--disk-tier-size-gb` | — | The file's size per rank, in gigabytes. |
| `--disk-tier-io` | required | `io_uring`, or `psync` (a thread pool calling `pread`/`pwrite`) where io_uring is unavailable. |
| `--disk-tier-write-mbps` | required | The MB per second each rank may write: the SSD's endurance budget. Reads are never throttled and go first. |
| `--disk-tier-config` | — | A JSON object with the tuning keys in the following table. |

### Disk tier tuning settings

The following table lists the `--disk-tier-config` tuning keys and their
defaults:

| `--disk-tier-config` key | Default | Meaning |
| --- | --- | --- |
| `queue_depth` | 32 | Requests in flight on the drive; with `psync`, threads. |
| `write_queue_depth` | 8 | Of those, at most this many writes. |
| `max_io_bytes` | 4194304 | Longer ranges are issued as several requests; a multiple of 4096. |
| `max_operations` | 16 | Disk operations in flight, reads and writes. Cleaning writes are capped at `max(1, max_operations / 4)` concurrent operations (or up to `max(1, max_operations / 2)` when `clean_reserve_fraction` is set, no read is in flight, and fewer than 10% of Host parents are empty), and one operation is reserved for reads when `max_operations > 1`. |
| `max_blocks_per_operation` | 4096 | Blocks one operation moves. |
| `host_blocks_fraction` | 0.25 | The share of Host L2 blocks Disk operations may hold at once. |
| `write_host_blocks_fraction` | 0.5 | Of those, the share writes may hold; also derives the default Host clean-reserve watermark (in whole LCM parents) when `clean_reserve_fraction` is unset. |
| `clean_reserve_fraction` | `null` | Optional share of Host L2 blocks in `(0, 1]` to maintain as clean (Disk-backed or empty) reserve, decoupling the cleaning watermark from `write_host_blocks_fraction`. When unset (`null`), falls back to `host_blocks_fraction * write_host_blocks_fraction`. |
| `max_queued_cleanings` | 65536 | Deprecated compatibility field (must remain positive); cleaning discovers dirty Host entries directly from residency under both GDS and LRU. |
| `min_prefetch_tokens` | 256 | The fewest tokens past the local hit worth a read. |
| `wait_timeout_ms` | 10000 | How long a prompt waits for its read before it runs from the local hit. |
| `ready_timeout_ms` | 5000 | How long a finished read is held for its prompt. |
| `push_ring_mb` | 512 | With `--peer-prefix-port`, the staging ring budget a peer push maps and registers for Disk reads, rounded up to whole sub-chunk slots (at most 4 MiB each). With coalescing enabled (the default), up to `min(total_slots / 2, 16)` slots are carved out of this budget as reserved pack slots for gathering fragmented writes (keeping at least 1 read slot and 1 pack slot when the budget fits only 1 slot). Set `TOKENSPEED_PEER_PUSH_COALESCE=0` to devote every slot to reads. |
| `min_clean_tokens` | 0 | Minimum prefix branch length (in tokens) required to clean a Host tip to Disk when the branch length is known; `0` disables the length filter. |
| `require_reuse_for_cleaning` | false | When `true`, skip cleaning Host tips that were never reused after initial publication. |

### Disk tier requirements and behavior

The Disk tier needs `--kvstore-write-policy write_back` and prefix caching,
and is refused with `--kvstore-storage-backend` and
`--pipeline-parallel-size > 1`. With it, every Host block is padded to a
multiple of 4096 bytes so each one moves in one direct I/O. With peer prefix
sharing, a replica serves the prefixes its Disk tier holds too: it pushes
them into the reader's landing, reading each block into a staging ring and
writing it over RDMA as soon as it is read. A cache flush or
weight update waits up to 30 s for the Disk operations in flight to finish,
and fails if one does not.

### Disk tier metrics

With `--enable-metrics`, every rank exports the tier's state. The scheduler's
counts are the same on every rank of a replica; do not sum them across TP
ranks.

The following table lists the Disk tier metrics:

| Metric | Labels | Meaning |
| --- | --- | --- |
| `tokenspeed:disk_scheduler_resources` | `resource` | `disk_blocks`, `free_disk_parents`, `operations`, `held_host_blocks`, `queued_cleanings` (compatibility gauge, always `0` under residency cleaning), `waiting_requests`, `ready_requests`. |
| `tokenspeed:disk_blocks_total` | `direction`, `result` | Blocks written or read (`success`), failed (`failure`), or cleaning candidates truncated/cancelled before Disk publication (`write`, `skipped`). |
| `tokenspeed:disk_read_expirations_total` | `phase` | Reads a prompt stopped waiting for (`waiting`), or did not take in time (`ready`). |
| `tokenspeed:disk_io_bytes_total` | `direction` | Bytes this rank moved to and from its file. |
| `tokenspeed:disk_io_queued_bytes` | `state` | `queued_read`, `queued_write` (including what waits for the write budget) and `inflight` bytes. |
| `tokenspeed:disk_io_failed_jobs_total` | | Executor jobs that failed on this rank. |
| `tokenspeed:disk_job_seconds` | `direction`, `stage`, `outcome` | Each Disk operation's executor job on this rank: `queued` until its first request reached the kernel (behind reads, other jobs, and the write budget), and `total` until it reported. |

A `/start_profile` trace shows each Disk operation on a `Disk read` or
`Disk write` row from submission to report, with its `queued` part; a
holder's pushes on `Peer push` rows, with each block's RDMA write; and a
reader's landings on `Peer landing` rows, phase by phase.
