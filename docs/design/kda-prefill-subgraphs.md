# KDA prefill CUDA graphs

KDA prefill runs a sequence of short kernels for state preparation, convolution,
gate projection, recurrent scanning, and state writeback. Launching those kernels
from Python at every layer can leave gaps between GPU operations, especially
when an incremental request adds relatively few tokens to a cached conversation.

KDA prefill graphs reduce this host launch overhead by capturing KDA together
with the surrounding model operations. Fixed-capacity buffers let a capture
handle different input lengths: the graph keeps the same addresses and launch
shapes, while metadata supplies the live request boundaries and state pages.

The feature is on by default for supported prefill batches when prefill graphs
are on and the selected prefill kernel plans its launch from capacity alone
(the `prefill_capacity` trait): the `cutedsl_kda` and `cudnn` backends on
NVIDIA and the gfx950 Gluon kernel on AMD. It uses the existing prefill
computation and the scheduler-owned two-slot state table.
The NVIDIA backends use FlashInfer and consume strided Q/K/V views from
convolution output. The CuTe scan plans once per forward from the live device
boundaries, and every layer reads that plan; its scratch is owned by the
forward's metadata, the invocation, or the captured graph pool. The gfx950
kernel finds each chunk's sequence from the live device boundaries in its
prepare kernel and needs no plan.

## How it works

### Capture KDA with the surrounding model operations

The outer prefill graph captures the model in segments, with attention calls
normally forming breaks between them. For eligible KDA batches, KDA runs inside
those segments alongside its input projections, gated RMSNorm, output projection,
and neighboring model operations. Consecutive KDA layers can therefore share a
segment. MLA attention calls still form breaks.

For a KDA layer, the logical flow is:

```text
Input projections
  → KDA scan: read each request's input state (slot 0), process its new
    tokens, write its final state to its live block (slot 1)
  → Normalize and project the output
```

The scan is part of the outer capture, not a separately selected graph. This
removes the per-layer KDA graph launch and the output handoff copy at the
attention break.

The server captures the configured variants at startup. Requests select an
existing capture. Encountering another batch size or token length does not
create a new graph during serving.

With the feature enabled, supported pure-prefill forwards use the same
capacity-shaped metadata for eager execution, capture, and replay. Before the
forward, the backend prepares request boundaries, convolution maps, and
state-block indices once for all KDA layers. Captured shapes refresh retained
buffers at their original addresses. Uncaptured shapes use temporary storage.
The scheduler remains responsible for cache allocation and for which block a
request reads and writes. This preparation happens outside the graph and still
includes CPU work and host-to-device copies.

### Reuse captures across lengths and request counts

Two values select a merged capture:

- **Token capacity:** the total input tokens for one forward, summed across
  requests. For pure prefill, this counts newly computed tokens and excludes
  cached prefixes. The runtime selects the smallest configured bucket that fits.
- **Request capacity:** the smallest captured batch size that fits the live
  requests. With `[1, 2, 4]`, batch sizes 1 and 2 use their own captures. Batch
  sizes 3 and 4 use the batch-size-4 capture. Padding adds execution slots, not
  scheduler requests.

Each unused request slot scans one padding row past the live tokens: the
native scan needs a positive length per sequence. Selection reserves room for
those rows in addition to the live input length. If the smallest token bucket
is full, the runtime can use the next configured token bucket. If no
token/request-capacity pair fits, execution takes the ordinary fallback. A
larger token bucket also pads outer projections and MoE work, so crossing that
boundary can cost more than padding only the request dimension.

For example, two requests that add 868 and 869 tokens use the capture for 2048
tokens and a batch size of 2; so does a batch of one request adding 1737
tokens, whose unused slot scans one padding row. The live tokens keep the
packing of an unpadded forward. Captured replay and eager execution at the same
capacity agree bit for bit. cuDNN may select different scan partitions for
different token or request capacities, so padded and unpadded execution can
differ by floating-point rounding.

An unused request slot has zero convolution length, negative input/output
state-block indices, and one zero-input padding row in the scan. No padding
result reaches a real request or cache block: the masked state writer drops
rows whose block is negative, and the padded output rows are zeroed. Padding
never becomes a scheduler request or a persistent cache entry. The live batch
size is unchanged for MLA, output sampling, and scheduling. The backend
refreshes retained metadata in place when a capture alternates between
partially and fully occupied batches.

## Configure the feature

For a supported KDA model, add these settings to your serving command. Replace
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

### Choose token buckets and batch sizes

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

## Coverage and fallback

Merged KDA capture applies to pure prefill batches with a fitting request capacity
and token bucket. Live counts, lengths, and prefix hits can vary within that
configuration.

A forward writing in-forward State checkpoints
(`--enable-state-checkpoint-in-forward`) runs inline too where the prefill
kernel stores them from inside its scan at the pool's prefix granularity (the
`state_checkpoints` trait; gfx950): the captured scan stores a state at every
prefix page into a scratch every shape shares, and fixed checkpoint slots pick
the forward's, as for GDN. Elsewhere such a forward keeps its KDA layers at the
eager breaks, where a second scan computes each checkpoint.

- Mixed prefill/decode batches and request counts above captured capacity retain the
  ordinary outer graph, with attention breaks.
- Data parallelism and layerwise prefill/decode cache transfer retain the
  ordinary outer route.
- Forwards above the largest token bucket run eager. Requests with longer
  prompts can still use graphs for individual scheduled chunks that fit.
- Other KDA backends retain their existing execution behavior.

When a batch cannot use a merged capture, KDA executes eagerly at the ordinary
outer graph's attention break. The surrounding model segments remain graphed
when an outer token bucket fits. This fallback does not capture or retain
per-layer KDA graphs, even for shapes seen repeatedly.

Graph storage comes from startup capture rather than accumulating from
serving traffic. Metadata refresh and eager execution still allocate temporary
buffers; this is not a guarantee of constant total GPU memory usage.

Ordinary outer capture and fully eager execution are different fallbacks:
missing a merged KDA configuration does not by itself disable graphs for the
rest of the model. The runtime reports capture failures and invalid metadata
as errors. It does not silently treat them as unsupported batches.

See [the execution invariants](unified_path.md#recurrent-prefill-subgraphs-kda-mamba2-gdn)
for the metadata, padding, and graph-pool lifetime contracts.
