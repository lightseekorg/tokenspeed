# Scheduler and memory

Use this reference to size scheduler work, prefix and graph execution, and snapshot capacity. Review Host allocation and NUMA behavior before choosing pool sizes.

## Host memory allocation

The following sections describe how the engine allocates and registers Host
memory.

### Host transparent huge pages

On Linux, the launcher defaults `MIMALLOC_ALLOW_THP=0` for all engine ranks
when the page middle directory (PMD) page size is at least 512 MiB and its
effective transparent huge page (THP) policy is `always` or `madvise`. This can
disable THP for the entire rank process and its children. The launcher and
system policy are unchanged.

The per-size policy takes precedence over the global policy. If only smaller
THPs are enabled or the policy is unknown, the launcher keeps the allocator
defaults. Set `MIMALLOC_ALLOW_THP=1` before launch to opt out.

### Pinned-memory registration

By default, Host L2 allocation honors PyTorch's original allocator environment variables;
TokenSpeed does not temporarily override your registration or thread
settings. With no registration option set, NVIDIA uses the original serial
path.

On ROCm, `--host-pinned-memory` chooses how pinned Host memory is page-locked.
NVIDIA and NPU accept only the default, `auto`.

| Value | Where it applies | Pinned buffers | Host L2 and snapshot pools |
| --- | --- | --- | --- |
| `auto` (default) | The host can give registered buffers huge pages and runs no NUMA balancing (below); neither `HSA_USERPTR_FOR_PAGED_MEM` nor a registration option is set; PyTorch's native allocator backend; no other large buffer pinned whole outside the pools' check, and no NIC or disk that reads and writes the Host L2 directly (below); the GTT pool's free capacity holds at least the node's ranks' `--kvstore-host-headroom-gib` | GTT pool | GTT pool when the node's pools fit in it; otherwise registered in parallel on huge pages |
| `auto` | As above, with no GTT pool or less free capacity than that headroom, another allocator backend (such as `backend:hipMallocAsync`), another large buffer pinned whole outside that check, a NIC or disk that reads and writes the Host L2 directly, or `HSA_USERPTR_FOR_PAGED_MEM` set to anything but `0` | Registered in parallel on huge pages | Same |
| `auto` | Anywhere else | Your settings; without any, PyTorch's `hipHostMalloc` of paged memory | Same |
| `gtt` | Any ROCm host with a GTT pool | GTT pool | GTT pool; startup fails before any rank allocates them when they do not fit |
| `register` | Any ROCm host | Registered in parallel, on huge pages where the host allows | Same |

The amdgpu GTT pool (`HSA_USERPTR_FOR_PAGED_MEM=0`, which `auto` and `gtt`
set for the engine's processes) holds pages the driver allocates itself and
the kernel never moves. That includes the small staging buffers that
PyTorch's pinned allocator adds while the engine serves. The pool is about
half the node's memory (ttm's `pages_limit`; `mem_info_gtt_total` and
`mem_info_gtt_used` under each GPU's sysfs device), shared by every GPU and
process on the node. Once the ranks have sized their Host L2 and snapshot
pools, and before any rank allocates them, they check whether the node's
pools, plus each rank's `--kvstore-host-headroom-gib`, fit in its free
capacity. Every rank decides alike, as if each rank pinned as much as the
largest and the node had the least room any rank reads; a rank that cannot
read the counters counts no room. The startup log states the sizes and the
outcome. Under `gtt`, pools that do not fit stop
startup on every rank with the sizes: shrink the Host L2 or the snapshot pool,
lower the headroom, or choose `auto` or `register`.

The check counts only the Host L2 and snapshot pools. The other pinned
blocks come from the GTT pool unchecked: runtime-sized buffers, such as
staging blocks and structured output's token masks, whose budget is each
rank's `--kvstore-host-headroom-gib` (0 leaves them none). So `auto` takes
the GTT pool only when its free capacity holds at least the node's ranks'
headroom. Other large buffers are pinned whole outside the check, most at
startup:

- An encode server's Host embedding cache
  (`TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB`, see
  [disaggregation](../serving/disaggregation.md#encoder-embedding-cache)).
- With `TOKENSPEED_EPD_RVQ_TRANSPORT=http` (see
  [disaggregation](../serving/disaggregation.md#optional-send-rvq-embeddings-over-http)),
  an encode server's send ring (`TOKENSPEED_EPD_ENCODE_RING_SLOTS` slots of
  up to 1 MiB) and the receive pools of a prefill server, or of an
  aggregated one with `--enable-external-encoder`
  (`TOKENSPEED_EPD_RECV_POOL_SLOTS` slots of up to 1 MiB).
- The Host regions of sparse KV offloading (`host_gb` in
  `--kv-offload-config`, see [KV offloading](kv-offloading.md)).
- With `--enable-memory-saver`, the Host backups that a release keeps: of
  the weights, per `--weight-memory-policy`, and of persistent runtime
  buffers (see
  [GPU memory release](weight-updates.md#releasing-gpu-memory---enable-memory-saver)).
  ROCm's memory saver allocates them with `hipHostMalloc` at a release, not
  at startup.
- Offloaded PLE tables (`ple_offload_embedding`, set by the checkpoint's
  config or by `--hf-overrides`; the launcher reads the model's config, with
  the overrides applied, to tell).
- A pinned reserve segment (`pinned_reserve_segment_size_mb` in the PyTorch
  allocator configuration), which the allocator takes on its first pinned
  allocation.

With any of them, `auto` registers every buffer, as before, since nothing
would catch them overrunning the GTT pool; `gtt` takes them from the GTT
pool too.

`auto` also registers every buffer when a NIC or a disk reads and writes the
Host L2 directly: peer prefix sharing (`--peer-prefix-port`) and a Mooncake
L3 over RDMA (`"protocol": "rdma"` in
`--kvstore-storage-backend-extra-config`, or `MOONCAKE_PROTOCOL=rdma`)
register it for RDMA, and the Disk tier (`--disk-tier-paths`) moves its pages
with direct I/O. Both need pages the kernel can pin, which GTT pages are not.
Under `gtt`, their RDMA registration of the Host L2 can fail at startup, and
the Disk tier copies through bounce buffers.

ROCm takes all GTT memory from the NUMA node of the host's first GPU,
whichever GPU a rank drives. On a host with more than one NUMA node, every
rank's GTT memory, its Host pools included, sits on that one node, and the
GPUs attached to other nodes reach it across the inter-socket link. Choose
`register` if that placement costs more than pages that never move.

Parallel registration
(`pinned_use_hip_host_register:True,pinned_num_register_threads:64`, with the
huge pages below) page-locks large buffers faster than `hipHostMalloc` of
paged memory, most of all on cloud VMs behind a virtualizing IOMMU, where
serial allocation of a large Host L2 can hold startup for a long time. It was
the ROCm default before `--host-pinned-memory`; `register` gives exactly that
setup on the hosts where it applied, and registers on any other host too.

Explicit settings keep working, and settings that contradict an explicit
choice stop startup with a message naming both, instead of one silently
overriding the other:

- `auto` keeps your settings as they are. `HSA_USERPTR_FOR_PAGED_MEM=0` takes
  every pinned buffer, the pools included, from the GTT pool without the fit
  check; use `gtt` for the check. Any other value registers every buffer in
  parallel, as before. Any registration option, in either the `cuda` or `hip`
  spelling, keeps your choice and gets no defaults.
- `gtt` accepts `HSA_USERPTR_FOR_PAGED_MEM` unset or `0`, and refuses a
  registration switch set to `True`.
- `register` accepts `HSA_USERPTR_FOR_PAGED_MEM` unset or set to anything but
  `0`, and refuses a registration switch set to `False`. It keeps your
  `pinned_num_register_threads` and `glibc.malloc.hugetlb`.

Registered buffers, like `hipHostMalloc` of paged memory, are private
anonymous memory that the GPU driver tracks without pinning it. Whenever the
kernel moves one of their pages, the driver suspends all of the process's GPU
queues while it revalidates the whole registered range, which stalls the
forward pass. Two kernel mechanisms move such pages:

- **Compaction** migrates movable 4 KiB pages whenever an allocation needs
  contiguous memory the host lacks, which happens routinely on a host whose
  memory the page cache fills. Compaction does not move transparent huge
  pages, so the launcher backs registered buffers with them where the host
  allows it: it sets `glibc.malloc.hugetlb=1` in `GLIBC_TUNABLES` for the
  engine's processes, so glibc maps the buffers PyTorch registers with
  transparent huge pages. This needs glibc 2.35 or later and a PMD-sized THP
  policy of `always` or `madvise`; `auto` also needs Linux 6.1 or later (for
  `MADV_COLLAPSE`, below) and keeps `hipHostMalloc` elsewhere. Other glibc
  tunables are kept. An explicit `glibc.malloc.hugetlb` is kept too; `0`
  keeps 4 KiB pages, so `auto` then keeps `hipHostMalloc`. Registration
  options set explicitly under `auto` get no tunable from the launcher: add
  `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` yourself to keep the huge pages.
  Pages faulted while the host had no free huge page stay 4 KiB, so after
  registering a Host L2 or snapshot pool the engine collapses them into huge
  pages (`MADV_COLLAPSE`) and logs the coverage; it warns about pages left in
  4 KiB, which compaction can still move, and about registration on an older
  kernel, which cannot collapse them.
- **Kernel NUMA balancing** (`/proc/sys/kernel/numa_balancing` nonzero)
  migrates pages between NUMA nodes, huge pages included, so `auto` keeps
  `hipHostMalloc` on such hosts; ROCm binds `hipHostMalloc` memory to the
  GPU's node with `mbind`, and NUMA balancing skips bound pages. In a
  container, add `--cap-add SYS_NICE` to `docker run` (`--privileged`
  includes it): Docker otherwise denies `mbind`, and the stalls can occur with
  `hipHostMalloc` too. The launcher warns then. GTT memory needs no `mbind`.
  To get `auto`'s choice on such a host, disable NUMA balancing
  (`sysctl kernel.numa_balancing=0`), or choose `gtt`. `register`, or
  registration options set explicitly, on a host that keeps NUMA balancing
  bring the stalls back; the launcher warns about `register` there.

To opt into parallel page touching and `cudaHostRegister` on NVIDIA, set before
startup:

```bash
export PYTORCH_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
```

The legacy name `PYTORCH_CUDA_ALLOC_CONF` remains supported by PyTorch; older
builds that ignore `PYTORCH_ALLOC_CONF` require this legacy name. Keep any
existing allocator options in the same value. `pinned_num_register_threads`
accepts powers of two from 1 to 128; use 1 for serial page touching, or disable
registration with `pinned_use_cuda_host_register:False`.

The parallel task count is not the thread-pool size: PyTorch 2.14 creates a
persistent 128-thread pool on the first sufficiently large parallel registration.
Choosing 2 or 4 tasks still creates that pool. Leave registration disabled or
use one task in environments with tight thread or virtual-memory limits.
These options affect PyTorch pinned allocations, including the snapshot
pool when chunked registration is disabled. They do not bind CPUs or memory
to NUMA nodes.

### NUMA binding and buffer alignment

On NVIDIA, TokenSpeed binds the Host L2 and snapshot pools to the host NUMA
node the GPU reports (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`; this needs libnuma).
Binding reclaims that node's page cache, such as checkpoint files just read,
instead of placing pages on another node, where the GPU's write-through stores
run several times slower and stall its other kernels meanwhile. Pages that
PyTorch's parallel registration threads touch keep those threads' policy.

The L2 buffer uses a 4 KiB-aligned view when the Disk tier requires direct I/O
alignment, or on NVIDIA with the native allocator and registration enabled.
Its alignment padding is included in the Host memory budget. Both ratio and
explicit sizes stay within their original pinned bucket by dropping whole
LCM blocks when possible. Other policies keep their original allocation sizes.

## Scheduler and memory parameters

The following table describes the parameters that control scheduling, prefix reuse, graph execution, and snapshot capacity:

| Parameter | Purpose |
| --- | --- |
| `--max-model-len` | Maximum sequence length. If omitted, TokenSpeed uses the model config. |
| `--gpu-memory-utilization` | Fraction of the minimum free GPU memory across ranks at distributed initialization to use for weights and cache. The remaining fraction provides runtime headroom. |
| `--gpu-memory-reserve-gib` | Extra GiB per GPU to subtract from the cache budget for other processes. Accepts non-negative fractional values. Defaults to `0`. See [sharing GPUs with a trainer](weight-updates.md#sharing-gpus-with-a-trainer). |
| `--max-num-seqs` | Maximum number of active sequences the scheduler may process concurrently. |
| `--chunked-prefill-size` | Token budget the scheduler may issue in one iteration; it also bounds the multimodal placeholder tokens one encoder call produces (an item larger than that runs alone). Defaults to `8192`; with `--all2all-backend gluon_petit` the default is capped at the most tokens per rank Gluon Petit fits for the model and EP size, and a larger explicit value is refused. Set `-1` to disable chunked prefill. On Muse Spark with Iris (gfx950, attention TP4 or TP8), increasing the chunk size past 8192 raises the owned-row limit to the chunk size, up to 24576 rows. With `--numerics rl-bitwise` the limit stays at 8192. Expert tensor parallelism also keeps 8192 unless expert TP8 uses column-split down projections. Batches replicate rows if they exceed the limit or a padded shard exceeds its scratch space. Larger owned batches change the order of attention and expert sums and use more memory per GPU for row buffers. At expert TP8 with column-split weights, the route and intermediate buffers also grow with the chunk size. Changing the effective limit, `--owned-attention-output`, or `--prefill-collective-payload` selects a different shared KV cache namespace. It starts cold unless already populated. Peer replicas need matching settings to share pages. |
| `--prefill-chunk-yield-tokens` | Prefill servers: the room, in tokens, a prefill chunk that cannot finish its prompt makes for bootstrapped prompts waiting behind it that fit whole (counted past their prefix hit), so they run complete in the same forward instead of waiting for the long prompt's chunk to pass. The chunk ends on an earlier page and gives up fewer than N plus one page, only while such prompts wait and only what they take, so the long prompt keeps about half of every round or more. `0` (default) is off: no chunk gives way; at most half of `--chunked-prefill-size`; a decode server ignores it. Whatever N, a prefill server fills the budget a chunk leaves on its own with bootstrapped prompts that fit whole in it; [scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue) describes both. |
| `--max-prefill-tokens` | Prefill token budget used when chunked prefill is disabled. Defaults to `8192`. |
| `--prefill-scheduling-policy` | Select local engine prefill admission order: fifo preserves submission order; short-prefill-first ranks remaining work after reusable Device/Host prefixes, including replay work, with stable ties and, by default, oldest-request protection after eight successful bypasses. Both policies keep resident chunks first. Unset preserves the default or the legacy short-prefill flag; cannot be combined with `--enable-short-prefill-first` ([scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue)). |
| `--enable-short-prefill-first` | Legacy flag temporarily retained for backward compatibility. Use `--prefill-scheduling-policy short-prefill-first` for new configurations and migrate existing uses to that option. Selects the same short-prefill-first policy on prefill and aggregated servers. Cannot be combined with `--prefill-scheduling-policy`. Off by default, preserving submission order ([scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue)). |
| `--short-prefill-aging {bypass,wait-rounds,none,wait-time}` | With short-prefill-first enabled, `bypass` (default) promotes the oldest waiting prompt after eight later prompts start. `wait-rounds` counts local prefill scheduling opportunities, even when no prompt can start. From the fourth opportunity, it caps the ranking cost of each waiting prompt at one chunk. Shorter prompts still rank ahead. `none` always favors less work, so long prompts can wait indefinitely. `wait-time` requires one scheduler rank per replica. It ranks prompts by remaining work until they have waited `--short-prefill-wait-seconds`. Eligible prompts that reach the threshold take priority in submission order. |
| `--short-prefill-wait-seconds` | With `--short-prefill-aging wait-time`, you must set a positive integer from `1` to `2147483647`. Omit this flag for all other modes. The scheduler measures the wait from request creation. The threshold changes queue priority and does not guarantee a first-token deadline (see [scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue)). |
| `--prefill-decode-interval` | After a round that runs a prefill chunk, run this many decode rounds before the next prefill round, unless no decode can run or `--prefill-interval-min-decoding` waives it. Every chunk starts a new interval, but no prompt is held back more than this many decode rounds in total (per chunk under `--max-consecutive-prefill-rounds`; below `--prefill-interval-min-decoding` the count may pass it), so running decodes stall less often and, while that threshold is met or unset, TTFT grows by at most this many decode steps; below it, one decode round follows each run of at most `--max-consecutive-prefill-rounds` prefill rounds that held decodes back. Aggregated serving only. `0` (default) is off; nonzero values are mutually exclusive with the [DP prefill gate](../design/prefill-delay.md) ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-decode-min-interval` | After every round that runs a prefill chunk, run at least this many decode rounds before the next prefill round, unless no decode can run or `--prefill-interval-min-decoding` waives it. Unlike `--prefill-decode-interval`, this floor still applies once a prompt has been held back for its full interval, so a long prompt's chunks alternate with decode rounds instead of stalling running decodes back to back. Aggregated serving only. `0` (default) is off; nonzero values are mutually exclusive with the [DP prefill gate](../design/prefill-delay.md). |
| `--max-consecutive-prefill-rounds` | With `--prefill-decode-interval`: the most back-to-back prefill rounds that hold a decode back while an overdue prompt suspends the interval. The round that reaches it owes the decodes the whole interval again, and a prompt's held-back count restarts whenever one of its chunks runs, so the interval's bound applies to each chunk. Rounds with nothing to decode, and in mixed mode rounds that decode beside their prefill, end the run. Aggregated serving only. `0` (default) keeps the unbounded suspension ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-interval-min-decoding` | With `--max-consecutive-prefill-rounds` (which needs `--prefill-decode-interval`): the decode rounds of `--prefill-decode-interval` and `--prefill-decode-min-interval` are owed only while at least this many requests are ready to decode. With fewer, waiting prompts are prefilled at once instead of waiting out the interval, but once `--max-consecutive-prefill-rounds` prefill rounds in a row have held a decode back, the next round decodes, so the few running decodes stall at most that many prefill rounds at a time. This trades the running decodes' token latency for first-token latency while few requests decode; at or above the threshold nothing changes. Request slots (`--max-num-seqs`) still count prefilling and decoding requests alike. Aggregated serving only. `0` (default) always owes them ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-attempt-interval` | ALL attempt interval, in scheduling rounds, for the [DP prefill gate](../design/prefill-delay.md): every rank with decode work must also have eligible prefill work to open the window. Set together with `--prefill-any-attempt-interval`, with `1 <= ALL <= ANY`; leaving both unset (default) disables the gate. Aggregated (fused) serving only (`--disaggregation-mode null`); mutually exclusive with nonzero `--prefill-decode-interval` or `--prefill-decode-min-interval`. |
| `--prefill-any-attempt-interval` | ANY attempt interval, in scheduling rounds, for the [DP prefill gate](../design/prefill-delay.md): one eligible rank is enough to open the window. Must be set together with `--prefill-attempt-interval` and be at least its value (`1 <= ALL <= ANY`). This is an admission opportunity, not a hard TTFT deadline. Aggregated (fused) serving only (`--disaggregation-mode null`); mutually exclusive with nonzero `--prefill-decode-interval` or `--prefill-decode-min-interval`. |
| `--prefill-single-round` | One prefill round per window for the [DP prefill gate](../design/prefill-delay.md#1-the-two-attempt-points): the round after a prefill round is not an ALL point while any rank has decode work, so a backlog does not drain in consecutive prefill rounds; the next ALL point is `--prefill-attempt-interval` rounds later. An idle engine still admits at once, and ANY points are unchanged. Off by default; requires `--prefill-attempt-interval` and `--prefill-any-attempt-interval`. |
| `--max-total-tokens` | Override the automatically calculated token pool size. |
| `--enable-state-checkpoint-in-forward` | Hybrid (recurrent-state) models: the prefill forward that spans the last prefix-page boundary before a long prompt's replay tail (normally the final token) also writes the recurrent state there, so a later request that resends the prompt or diverges from it after that boundary resumes there. No extra prefill round; that forward holds one more state block. The recurrent-state checkpoints, and their KV tails, that a next turn re-rendering the end of the previous prompt and its reply cannot resume at are then kept out of the prefix cache. On prefill and fused servers this is the prompt end when it lies inside the page that boundary starts and the request did not resume past it; a prompt end published at the request's finish, as on a prefill server, is kept if the state at the boundary has left the cache by then. On fused servers it is also every finish past the prompt end, including that of a prompt too short to have such a boundary. A next turn that repeats the previous reply verbatim therefore resumes at an earlier checkpoint and recomputes the reply. Requires prefix caching; a decode server ignores it; startup refuses it unless every State group is GDN (FlashInfer prefill, a prefix granularity that is a multiple of its 64-token scan chunk), KDA, or Qwen4-Exp PLE. With prefill graphs, the GDN layers of a forward that writes one stay captured; every captured shape shares one scan scratch of (largest prefill-graph token capacity / prefix granularity) recurrent states in the scan's state dtype. KDA layers do the same where the prefill scan stores the checkpoints itself (the gfx950 Gluon scan); elsewhere the KDA layers of such a forward run at their eager breaks and scan each checkpointed row's tokens before its checkpoint a second time. When a request publishes an in-forward checkpoint past the one it resumed from, which its own predecessor wrote past an earlier one, that earlier checkpoint -- two turns back on the conversation -- is evicted early from the device and host caches, and no new store or eviction write-back copies it to host, unless another request also resumed from it, or acquired or republished it after the conversation's previous turn resumed there, so multi-turn traffic keeps more live prefixes cached. On a prefill server, a prompt too short for the in-forward checkpoint (by default, one no longer than the chunk budget) whose end lies inside a prefix page also leaves only its full pages in the prefix cache, with no recurrent state and no KV tail at its end; a longer prompt that repeats it whole resumes at an earlier checkpoint instead, a page-aligned prompt end keeps its state, and a fused server keeps short prompt ends. Off by default ([scheduler §1.2](../design/scheduler.md#12-state-groups-two-slots-natural-checkpoints)). |
| `--enable-prefix-caching` / `--disable-prefix-caching` | Enable or disable prefix cache reuse. |
| `--enforce-eager` | Disable device-graph execution (CUDA Graph on CUDA, ACL Graph on NPU). |
| `--disable-prefill-graph` | Keep prefill eager while leaving decode device graphs enabled. |
| `--decode-monokernel` | Run each decoder layer's small decode steps as one persistent monokernel launch on gfx950 ([decode monokernel design](../design/monokernel.md)). Off by default. Models: Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`), Muse Spark (`MuseSparkForConditionalGeneration`, with its DFlash2 draft), Inkling 2 (`Inkling2ForConditionalGeneration`, and `Inkling2LoopForConditionalGeneration` for looped checkpoints), DeepSeek V4.1 (`DeepseekV41ForCausalLM`, TP 2, 4, or 8 with attention TP equal to MoE TP and MoE EP 1, steps of up to 48 token rows, 32 at TP 2 and 12 at TP 4), and GLM-5.3-Flash with MXFP4 experts (`Glm53FlashForConditionalGeneration`, also named `Glm5NextForConditionalGeneration`: the FFN halves of MoE layers 3-44 and the attention front of each DSA layer after one, TP 2 or 4 with attention TP equal to MoE TP and MoE EP 1, steps of up to 12 token rows, such as one or two requests' MTP verifies). Startup fails when a layer cannot be packed; larger steps keep the regular path. |
| `--dense-fp8-small-m {none,qkv}` | Muse Spark on gfx950: `qkv` runs decode and verify forwards' QKV projection at 33-128 rows as an FP8 GEMM (per-row FP8 activations, a per-channel FP8 weight copy made while the weights load; its memory is logged at startup, and releasing `weights` releases it (contents restored on resume)). Prefill and extend forwards stay BF16, so prompt K / V stays BF16. Startup refuses what it cannot serve (for example TP8, other GPUs, `--weight-memory-policy discard`, `--model-update-config`). A numerics change: refused under `--numerics rl-bitwise` and `--batch-invariant-collectives`. `none` (default) keeps BF16. |
| `--monokernel-stuck-record-dir` | With `--decode-monokernel`: a directory on tmpfs (for example `/dev/shm`) where each rank keeps its stuck-poll record file; the file is GPU-registered host memory, and a disk filesystem's periodic writeback of it stalls decode. A launch poll that gives up writes what it waited for there before the launch traps, so the record outlives the process. Without it the records stay in pinned memory and are logged when the failure reaches Python. |
| `--inkling2-loop-num-passes` | Looped Inkling 2 checkpoints with `loop_config.is_varloop=true`: run the looped core this many times (at least 1) instead of the checkpoint's `num_passes`. Each pass is 12 more layer visits, each with its own KV cache and convolution state unless `--inkling2-loop-share-cache` is set. DSpark drafts read hidden states at fixed visits, so with a draft model only the checkpoint's count is accepted; model-free `DUMMY` drafting serves any count. With `--decode-monokernel` each visit takes one of a step's 64 launch tags, so the 24-layer checkpoint serves at most 4 passes there. Unset by default; other checkpoints refuse it. |
| `--inkling2-loop-share-cache` | Looped Inkling 2 checkpoints with `loop_config.is_varloop=true`: every pass of a core layer reads and writes that layer's one KV cache, so the KV pool holds one cache layer per decoder layer regardless of the pass count; each visit keeps its own convolution state. Off by default; other checkpoints refuse it. |
| `--disable-kda-prefill-graph` | Disable KDA prefill CUDA graphs while retaining ordinary prefill and decode graph settings. Enabled by default when prefill graphs are enabled and the KDA prefill kernel plans from capacity (`cutedsl_kda`, `cudnn`, AMD gfx950). |
| `--linear-attn-history-capacity` | FP32 decode records per execution slot and GDN or KDA layer, including a full verify window. See [retained linear-attention history](#retained-linear-attention-history). |
| `--disable-cudagraph-memory-reserve` | Size the KV cache from free memory instead of reserving what the device graphs will cost and, on CUDA, what startup keeps resident. |
| `--max-cudagraph-capture-size` | Largest decode batch size to capture as a device graph. |
| `--cudagraph-capture-sizes` | Explicit decode batch sizes to capture as device graphs. |
| `--prefill-graph-capture-token-sizes` | Total input-token capacities per forward, summed across the batch. Shorter inputs are padded. |
| `--prefill-graph-decoder-capture-token-sizes` | CED decoder graph capacities in retained token rows. By default, sizes follow the decoder window. Explicit sizes may exceed the largest encoder bucket within the forward token budget and per-rank request capacity. |
| `--prefill-graph-capture-batch-sizes` | Request capacities for inline recurrent prefill capture. Indexed GDN captures one capacity per bucket, capped by the bucket's token count. It uses the largest configured count or defaults to `--max-num-seqs` per attention-DP rank. Empty slots take zero tokens. Other recurrent scans capture each compatible count and default to `4` within the bucket's valid range. They reserve one token per empty slot. Batches exceeding the captured capacity run their recurrent layers at eager breaks. |
| `--host-pinned-memory {auto,gtt,register}` | ROCm: how pinned Host memory is page-locked. `auto` (default) takes it from the amdgpu GTT pool, whose pages never move, and registers the Host L2 and snapshot pools in parallel on huge pages only when the node's pools do not fit there, on hosts where parallel registration was the default; elsewhere it keeps your allocator settings. `gtt` takes every pinned buffer from the GTT pool and stops startup when the pools do not fit; `register` registers every buffer in parallel, the earlier default. Explicit `HSA_USERPTR_FOR_PAGED_MEM` or registration options that contradict `gtt` or `register` stop startup. NVIDIA and NPU accept only `auto`. See [pinned-memory registration](#pinned-memory-registration). |
| `--retraction-snapshot-host-gb` | Explicit size, in gigabytes, of the per-rank pinned Host pool that holds a retraction image's tail (a retracted request's blocks of groups Host L2 never holds, a state group's unpublished input block, and its slot state; the published blocks, the partial last page and the live state block included, go to Host L2 and stay pinned there until the request is restored; with `--disable-kvstore` the pool holds whole images). Wins over `--retraction-snapshot-ratio` when set; `0` (the default) means not set, like `--kvstore-size` against `--kvstore-ratio`. A request a capacity retraction suspends is imaged here and resumes exactly where it stopped once the image is copied back; nothing is recomputed. When no resident's image fits -- the pool or its rows are exhausted -- the scheduler aborts the newest resident instead (finish `err_type` 524, see [Retraction snapshot pool](runtime.md#retraction-snapshot-pool)), so the pool bounds how much can be suspended at once, never how long an admission waits. Fused and decode roles only; the prefill and encode roles never retract and ignore it with a log. Allowed under `--kv-parallel-size > 1`. |
| `--retraction-snapshot-ratio` | Size of the retraction snapshot pool as a multiple of this rank's Device KV capacity (the base `--kvstore-ratio` scales too), used when `--retraction-snapshot-host-gb` is not set. Unset (the default) derives the pool at device build: 0.1 of the Device KV without the Host KVStore (whole images, kept cheap to pin; `1` uses the Device KV pool's usable LCM-block count, with request rows limited separately), else the image tails of `--retraction-snapshot-max-requests` requests (see the [snapshot sizing table](runtime.md#retraction-snapshot-pool)). An explicit `0` is the one way to run **without a pool**: nothing can be imaged, so every capacity block aborts its victim (the newest resident). |
| `--retraction-snapshot-max-requests` | Slot-state image rows of the retraction snapshot pool, that is, the most requests suspended at once, and the request count the derived pool size is multiplied by. `0` (the default) derives to the rank-local resident capacity C: B+E on decode and B on fused, where B is max-num-seqs divided by attention-DP size. An explicit positive cap is preserved. Refused with `--retraction-snapshot-ratio 0`, which has no rows to size. When no row is free the scheduler aborts a resident rather than waiting. |
| `--debug-force-retraction-interval` | **Test only.** Every `N` scheduler plans retract the oldest quiescent decoding request (`N > 0`), or with `-N` the one prefilling request between its chunks, without capacity pressure, so a test run exercises the suspend/restore path on every request (the bitwise continuation oracle of [Numerics](../design/numerics.md)). Refused with `--retraction-snapshot-ratio 0` (no pool to image into). `0` (the default) is off; never set it in serving. |

## Retained linear-attention history

Capacity must cover the effective verify width, with a width of 1 for
ordinary GDN and KDA decode. For example, capacity 16 leaves room for 12 saved
records when the verify width is 4. A larger capacity reserves more
workspace from the KV cache budget and reduces dense-state folds. Each
execution slot also holds a convolution ring sized by the verify width and
convolution window. Prefill-only workers skip the decode workspace.

Supported KDA configurations and GDN verify windows wider than one token
default to capacity 16. GDN at verify width 1 (ordinary decode, or MTP with
`--speculative-num-steps 0`) retains history only when the option is set,
since it never replays candidates. GDN keeps its usual verify path when the
default capacity cannot hold the full window.
Retaining history for a wider window requires an explicit capacity.
GDN supports ordinary decode and ReplaySSM chain verification with one
pipeline stage and a disabled decode monokernel. The
`--enable-deferred-gdn-state` flag selects single-round GDN replay when the
capacity option is omitted. See
[retained GDN history](../design/unified_path.md#retained-gdn-history).

The deprecated `--kda-history-capacity` alias applies to KDA targets. If
both the common option and the alias are supplied, their values must agree.

## Prefill graph capacity and compatibility

For pure prefill, token capacities count newly computed tokens, not cached
prefixes or each request's full sequence length. Two requests extending by
868 and 869 tokens use the 2048-token bucket and request capacity 2 when
configured. A smaller batch can reuse that capture if there is room for its
dummy request slots. These settings do not replace the scheduler's
`--max-num-seqs` limit.

`--prefill-graph-capture-sizes` remains a compatibility alias for
`--prefill-graph-capture-token-sizes`. Specify only one spelling per command.
Both populate the existing `prefill_graph_capture_sizes` Python field.
Unset token sizes use the existing default ladder. Unset batch sizes capture 4
requests per token bucket, capped by `--max-num-seqs` per data-parallel rank and
the bucket, and at least the request count that fits each token bucket within
the model context.

`--chunked-prefill-size` is intentionally separate from
`--max-num-batched-tokens`: in TokenSpeed it is the scheduler's per-iteration
issue budget, while `--max-total-tokens` controls the global token pool.

### Prefill graph warmup

By default, each ordinary and inline target prefill graph runs one eager
forward before capture. Set `TOKENSPEED_PREFILL_GRAPH_SINGLE_WARMUP=0` to
restore three forwards if a model or backend needs more lazy initialization.
Use the same setting on every rank because warmup forwards can issue collectives.

Archive save and load still default to three forwards. The warmup count is
part of the archive layout. To use one forward, set
`TOKENSPEED_PREFILL_GRAPH_SINGLE_WARMUP=1` for both save and load. See
[Graded CUDA-graph support](../design/unified_path.md#graded-cuda-graph-support)
for the capture and rank agreement rules.

### Experimental prefill graph archives

NVIDIA workers can save ordinary and inline target prefill graphs and
restore them in fresh processes. Leave both environment variables unset
for normal capture. On AMD and Ascend, leave both unset. Requesting an
archive on an unsupported device stops startup. Decode and draft graphs
always use their usual capture.
The archive includes executable CUDA code. Use a private, trusted directory
and keep it immutable while loading. Checksums detect file damage but do
not authenticate the writer.

Install the matching `tokenspeed-kernel[foundry]` package in the worker
environment. Standard images omit the extra. For SM107 workloads with
oversized shared memory, follow the [Foundry build instructions](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/foundry/README.md).

Use Linux, the same GPU type, driver, software build, model snapshot, kernel
settings and launch arguments for both runs. Use a fixed KV budget and disable
the graph memory probe and autotuning. Memory saver, layerwise load waits
and narrowing prefill graphs are unsupported.

For an existing single-rank launch, set `MODEL` and `MAX_TOTAL_TOKENS` to
the model and its tested token budget. Choose a new archive directory.

```bash
hook=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("foundry").origin).with_name("libcuda_hook.so"))')
archive="$HOME/.cache/prefill-graphs/my-run"
args=(--model "$MODEL" --max-total-tokens "$MAX_TOTAL_TOKENS"
      --disable-cudagraph-memory-reserve --disable-autotune)

LD_PRELOAD="$hook${LD_PRELOAD:+:$LD_PRELOAD}" TOKENSPEED_PREFILL_GRAPH_SAVE="$archive" \
    python -m tokenspeed.cli serve "${args[@]}"

# Stop the first server before starting a new worker.
LD_PRELOAD="$hook${LD_PRELOAD:+:$LD_PRELOAD}" TOKENSPEED_PREFILL_GRAPH_LOAD="$archive" \
    python -m tokenspeed.cli serve "${args[@]}"
```

Check the restored and recaptured counts in the startup log. Every variant
still runs warmup and a smoke replay. A missing archive or incompatible
layout stops startup. The worker checks selected settings and addresses
but does not hash weights. Save to a new directory after changing code,
weights or configuration. Forward reloads recapture in memory and leave
the archive untouched.

#### Tensor-parallel workers

Use the same commands with your TP arguments. Each rank writes a
`rank-<global rank>` subdirectory. Load the parent on every rank, using
the same mode, rank mapping and capture plan. All shards must come from
one save. Only a single TP group is supported.

Use verified MNNVL one-shot or two-shot all-reduce kernels or shared-group
NCCL sums. New archives run those sums eagerly with the live communicator,
which adds CPU work during replay. Save again to benefit from this on
older archives. All ranks recapture through the last incompatible variant.
If none can be restored, startup fails.

#### Multiple single-rank layouts

Temporary allocations during warmup can change later addresses. To cover
multiple layouts, save each to a separate child directory under a trusted
parent. Keep one published archive per `layout_key` in the child manifests.
Point `TOKENSPEED_PREFILL_GRAPH_LOAD` at the parent to select the one
matching child. Zero or multiple matches stop startup. Point directly at
a child to select it explicitly or to load an older archive without a key.

### KDA prefill graphs

KDA prefill graphs capture the KDA scan together with the surrounding
model operations. For how they work and when a batch falls back, see
[KDA prefill CUDA graphs](../design/kda-prefill-subgraphs.md). For a supported
KDA model, add these settings to your serving command. Replace
`/path/to/model` with your model's local path. Keep the model's other options,
such as tensor parallelism and quantization, as usual:

```bash
tokenspeed serve /path/to/model \
  --kda-backend cudnn \
  --chunked-prefill-size 4096 \
  --prefill-graph-max-tokens 4096 \
  --prefill-graph-capture-token-sizes 128 256 512 1024 2048 4096 \
  --prefill-graph-capture-batch-sizes 1 2
```

Prefill graphs must remain enabled: omit `--disable-prefill-graph` and
`--enforce-eager`. Add `--disable-kda-prefill-graph` to turn off KDA graph capture
while retaining the ordinary prefill and decode graph settings.

The shared server configuration supplies this setting to every TP worker.

#### Choose token buckets and batch sizes

The following settings control token and request capacities:

| Setting | Meaning |
|---|---|
| `--prefill-graph-max-tokens` | Largest captured token capacity. Defaults to `min(8192, chunked-prefill size)`; `0` disables prefill graphs. |
| `--prefill-graph-capture-token-sizes` | Shared token buckets for outer and KDA captures. There is no separate KDA bucket list. |
| `--prefill-graph-capture-batch-sizes` | Request capacities captured with inline KDA; replay rounds up to a fitting capacity. Unset: `4`, capped by `--max-num-seqs` per data-parallel rank. Independent of the decode graph's batch-size list. |

The chunked-prefill size caps the token limit. The runtime sorts and
deduplicates an explicit bucket list, excludes entries outside the positive
range up to that limit, and always includes the effective limit. Without an
explicit list, the runtime builds a relative-spacing ladder with a 16-token
minimum step and a 512-token maximum step.

If you omit capture batch sizes, each token bucket captures 4 requests, capped
by the scheduler's per-rank request limit and the bucket, and at least the count
needed to fit within the model context. Explicit counts must
fit the scheduler's per-rank request limit. For each bucket, the runtime skips
a count that cannot fill the bucket with positive-length requests within the
model context. This option does not change `--max-num-seqs` or force the
scheduler to form batches of those sizes.

The old spelling `--prefill-graph-capture-sizes` remains an alias for
`--prefill-graph-capture-token-sizes`. Use only one spelling in a command.
Specifying both is an error.

The preceding example creates **12 merged capture configurations**: six token
buckets times two request counts, assuming each combination fits the model
context and request limit. It also retains six ordinary outer configurations
for fallback. A configuration may contain multiple graph segments, so these
counts are not counts of individual CUDA graph objects or replay launches.

Choose buckets around the work your forwards actually perform. Sparse buckets
reduce capture work but pad more tokens, including in projections and MoE
operations captured by the outer graph. Denser buckets reduce padding at the
cost of more capture time and retained memory. Additional request counts also
increase capture work and storage. Shared graph pools reuse scratch, and the
captures that produce outputs share one set of output and break-handoff buffers
(narrowing encoders keep a separate handoff map). Graph objects and stable
metadata remain resident per configuration.

## Host L2 registration chunks

On NVIDIA with Host L2 enabled, `--kvstore-host-register-chunk-size 1`
registers both Host L2 and the retraction snapshot page pool in sequential
chunks of at most 1 GiB. Each pool has its own contiguous, OS-page-aligned
mapping. Fractional GiB values are accepted if they specify whole OS pages.
The default `0` retains the PyTorch allocator. This controls registration
chunk size and preserves KV cache and OS page sizes. Different ranks register
concurrently. Add `--kvstore-host-register-serialize` to serialize both
pools' registrations with the same node-local, per-user lock. This requires a
positive chunk size. Workers must share the same `XDG_RUNTIME_DIR`, or the
same `/tmp` when it is unset or its parent directory does not exist (such as a
host `XDG_RUNTIME_DIR` inherited into a container). The lock directory must
belong to the current user with mode `0700`; when falling back to `/tmp`,
TokenSpeed creates `/tmp/tokenspeed-host-register-<uid>`. Lock files use mode
`0600`. Symlinks, hard-linked files, and unsafe ownership or permissions are
rejected. The lock file remains in place after release so workers keep using
one inode. Use an umask that preserves owner access, such as `0077`.
Permission validation errors also identify the process umask as a possible
cause.

This path bypasses the PyTorch pinned allocator, including its registration
thread setting and power-of-two reservation buckets. Each pool's reservation
is rounded up to OS pages independently. The separate slot-state arena keeps
the PyTorch allocation policy. Failed registration releases completed chunks.
Tensor views retain the mapping. Final release waits for the allocating
worker's CUDA device, unregisters every chunk, then unmaps it. Chunking reduces
the size of each registration. The full mappings still count against the
pinned memory budget.

For NUMA-bound mappings or when either Host sleep option is enabled, ratio
sizing limits the combined pools to the tighter of the configured per-rank
budget and the available prefault budget. Each NUMA node and hard memory
cgroup reserves 5% of its capacity (up to 4 GiB) before the remaining free
memory is divided among its ranks. Without a NUMA binding, the Host reserve
applies to the whole machine and is shared across all local ranks. For
nested cgroups, the smallest budget after this deduction applies, even
when a parent has more free memory than its child. The snapshot keeps
its requested size and Host L2 shrinks to fit. An explicit L2 size that
exceeds the budget is rejected. Each allocation checks free memory again
before touching the pages.

Registration chunks are rounded down to multiples of both the Host LCM block
and the OS page size; the requested limit must fit at least one such unit.
CUDA DMA may not span separate registrations. Keeping each LCM block within
one registration preserves the existing per-field DMA and mapped-host kernel
transfer paths without splitting their cache geometry.
