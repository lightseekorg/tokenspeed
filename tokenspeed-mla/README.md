# TokenSpeed-MLA

TokenSpeed-MLA provides CuTe DSL and Triton kernels for Multi-head Latent
Attention (MLA) on NVIDIA `SM100`, `SM103`, and `SM107`:

- **MLA prefill**:
  - Ragged varlen FMHA through a CuTe DSL JIT backend, without padding.
  - BF16 output, optional LSE output, causal and non-causal modes, and PDL
    support.
- **MLA decode**:
  - CuTe DSL kernels for FP16, BF16, and FP8 input paths.
  - BF16 output from FP8 decode for stable downstream processing.
  - Split-KV and workspace paths with runtime auto-sizing and compile caching.
- **MLA K/V pack and FP8 quantization**:
  - A fused Triton kernel that replaces `cat + cast + cast` in chunked
    prefill.
  - Grouping of adjacent token and head rows while preserving FP32 scaling
    and FP8 rounding.
  - Support for strided views and optional pre-allocated output buffers.

The package targets latency-sensitive serving workloads, including coding-agent
workloads with high request concurrency, short decode steps, and strict latency
requirements. For the MLA decode kernel, small `q_len * num_heads`
configurations can fold a query-token group (`fold_sq_factor`) into heads for
better tile utilization. The scheduler places remaining query groups across
the query sequence dimension.

SM107 support requires CuTe DSL 4.8.0 or newer and a compatible CUDA toolkit.
Decode compilation and GPU regression tests also reject CuTe DSL warnings.

## Performance benchmarks

### Prefill performance

![Prefill latency comparison](https://raw.githubusercontent.com/lightseekorg/tokenspeed/main/tokenspeed-mla/assets/latency_comp_prefill.png)

The comparison uses the following `batch_size`, `seqlen_qo`, and `seqlen_kv`
values:

| Use case | `batch_size` | `seqlen_qo` | `seqlen_kv` |
| --- | ---: | ---: | ---: |
| 1 | 1 | 8,192 | 8,192 |
| 2 | 1 | 8,192 | 32,768 |
| 3 | 1 | 8,192 | 65,536 |
| 4 | 4 | 512 | 81,920 |
| 5 | 4 | 1,024 | 81,920 |

The prefill comparison includes historical results from an AOT implementation.
Current releases ship the public CuTe DSL JIT implementation; the historical
AOT backend is not included in the package.

To collect the performance numbers, run:

```bash
python ./tokenspeed-mla/python/tokenspeed_mla/fmha.py \
  --is_causal \
  --bottom_right_align \
  --in_dtype Float8E4M3FN \
  --out_dtype Float8E4M3FN \
  --q_shape 1,8192,128,192 \
  --k_shape 1,8192,128,192 \
  --warmup_iterations 10 \
  --iterations 10 \
  --skip_ref_check
```

### Decode performance

![Decode latency comparison for 16 heads](https://raw.githubusercontent.com/lightseekorg/tokenspeed/main/tokenspeed-mla/assets/latency_comparison_numHead16.png)

![Decode latency comparison for 32 heads](https://raw.githubusercontent.com/lightseekorg/tokenspeed/main/tokenspeed-mla/assets/latency_comparison_numHead32.png)

In these test cases, `q_seqlen = 4` and `kv_seqlen = 80K`.

TensorRT-LLM uses a single MLA decode kernel, which appears to adopt a swap-AB
strategy in the tested cases. TokenSpeed instead uses two kernels: one computes
MLA decode with split-KV, and the other reduces the split-KV partial results.

To collect the performance numbers, run:

```bash
python ./tokenspeed-mla/python/tokenspeed_mla/mla_decode_fp8.py \
  --batch_size 4 \
  --softmax_scale 0.07216882 \
  --page_size 64 \
  --seq_len_k 81920 \
  --in_dtype Float8E4M3FN \
  --out_dtype Float8E4M3FN \
  --seq_len_q 4 \
  --warmup_iterations 1 \
  --iterations 10 \
  --num_heads 16 \
  --skip_ref_check
```

### Query-token folding

In `mla_decode.py`, `mla_decode_fp16.py`, and `mla_decode_fp8.py`, decode uses
`fold_sq_factor` to partially fold query tokens into the head axis when
`num_heads < 128`. `q_seqlen` can be any positive length; the runtime chooses
the largest factor `F` such that: `q_seqlen % F == 0` and
`num_heads * F <= 128`. If no factor greater than one divides `q_seqlen`, the
kernel does not fold and schedules the full query sequence dimension directly.

The folded execution shape becomes:

- `H_eff = num_heads * F`
- `q_seqlen_eff = q_seqlen / F`

This improves BMM1 `M`-dimension utilization and reduces tile waste in small-head
decode scenarios, especially token-by-token agent traffic. Example: with
`num_heads=64, q_seqlen=4`, the runtime chooses `F=2`, so the kernel folds two
query tokens into `M` (`H_eff=128`) and schedules the remaining two query
groups on the scheduler second dimension (`q_seqlen_eff=2`).

### Continuous query and head packing

`tokenspeed_mla_decode` automatically selects continuous query/head packing
on the FP8 and FP16/BF16 M128 paths when it uses fewer tiles than folding.
Ties, M64 kernels, and token-gapped Q/output views retain folding.
The packing implementation is adapted from FlashInfer PR #4178.

The packing orders rows as `query_token * num_heads + head`. Each 2-CTA
group owns 128 consecutive rows, including across query boundaries. Thus
H96/Sq4 uses three query tiles instead of four, and H96/Sq8 uses six
instead of eight. Only the final tile may contain padding. This is a tensor
view transformation, with no additional packing kernel. The kernel uses
per-row causal positions and predicates partial output/LSE rows.

For packed queries, auto split-KV uses `ceil(H * q_len / 128)` query tiles,
and workspace needs `B * 128 * ceil(H * q_len / 128) * split_kv * 513 * 4`
bytes for D512/FP32 partials, or zero when split-KV is one. Callers must
provide sufficient workspace for the selected layout. Device offsets multiply
element counts by bytes per element; forming an intermediate bit count can
overflow Int32 for partial-output buffers of 256 MiB or larger.
Output shape, output dtype
(BF16 for FP8; input dtype for FP16/BF16), and base-2 LSE semantics are unchanged.
The FP16/BF16 implementation retains its existing split-KV heuristic, reducer
capacity and PDL waits. The selected layout is part of the compile cache key.
The wrapper keeps tiling, workspace sizing, and kernel selection consistent.

### Decode memory and scheduling optimizations

On SM100 and SM103 the FP8 M128 kernel shares five stages of storage
between K and V for both fixed and variable lengths. Each CTA reads 64
keys for QK. After QK it keeps half of each 256-channel group and loads
the other 64 keys for its own channels. This halves the V transfer volume.
PV releases the stage to the K loader.

QK can run two tiles ahead of PV. The persistent kernel fits the fifth
K stage by using one probability buffer. Variable-length schedules
benefit from two probability buffers on shorter runs. They release the
RoPE portion after QK, so three RoPE stages suffice and leave room for
both buffers.

The load and MMA warps borrow registers from softmax. Split-KV marks
streaming KV reads for early L2 eviction to keep partials cached for
reduction. On SM100 each softmax lane reads its 64 FP32 scores in one
tensor memory load when splitting KV. The FP32 operation order is unchanged.

### Split-KV workspace

For variable lengths, both uniform and per-request splits store each
split's output rows and LSEs contiguously within their respective buffers.
This improves write locality without increasing workspace size. For up
to 32 splits, the reducer loads eight at a time to limit register use.

For fixed lengths (`is_var_seq=False`) with automatic splitting, the
Blackwell M128 path also considers distributing long KV sequences over
several waves of CTA pairs. It uses the caller's available workspace and
keeps the original one-wave plan for short sequences or small grids.
For example, on B200 with B16, H96 and KV64K, three splits use 36.07 MiB
at Q4 and 72.14 MiB at Q8. A caller with zero workspace can still run
these shapes unsplit. Changing the split count can change FP8 rounding.
Variable-length and per-request decode keep their original split budgets.

### Per-request split-KV

A uniform split cuts every request of the batch into `split_kv` chunks, so in
a batch of very different lengths the longest request sets the kernel time.
FP8, BF16 and FP16 decode can instead take per-request split counts
(`block_split_kvs`). `tokenspeed_mla_decode_split_kvs` takes the decode dtype
and uses the uniform split's chunk budget, subject to rounding and caps, to
give requests chunks of about the same length, at least one KV tile each.
Counts round up while the whole plan fits one wave of the decode grid, or the
uniform budget where that is larger, and to the nearest count otherwise; a
request shorter than two chunks always rounds to the nearest count. Past that,
or on a short request, an added split costs more in reduction than it saves in
KV work. One Triton launch reduces
the lengths in int64 and writes counts, exclusive split offsets and a chunk
map into the caller's buffers. Reserve map entries with
`tokenspeed_mla_decode_task_capacity(B, H, q_len, min_split_kv, num_sms)` and
pass that int64 buffer as the planner's fourth argument. Each entry packs the
request index in the high 32 bits and the split index in the low 32 bits.
Pass `block_split_kvs`, `block_split_offsets` and `block_split_tasks` to decode.
`is_var_split_kv` selects the kernel mode: uniform splitting keeps its original
workspace; per-request splitting uses the compact workspace and requires all
three metadata buffers together. Each request can use up to
`max(32, min_split_kv)` splits (`PER_REQUEST_SPLIT_KV_CAPACITY`), reduced to
avoid empty partitions. The launch grid is `(cluster_m * query_tiles,
chunk_capacity, 1)`: adjacent query tiles share a KV chunk, and each cluster
looks up its request and split directly rather than searching offsets.
The map capacity bounds the aggregate chunk budget plus rounding; padding
clusters use empty splits through the existing pipeline lifecycle. Scheduler
validity remains static, preserving warp-specialized code generation.
The partial results share a compact split axis across requests. Reserve bytes with
`tokenspeed_mla_decode_workspace_size`: total slots are bounded by the uniform
chunk budget plus `B - 1` for rounding, rather than `B` times the grid width.
The startup bound covers all batches up to the configured maximum. Counts and
offsets and the chunk map are refreshed in place between CUDA graph replays,
without recompilation. A sliced batch keeps the original plan's entire chunk
map and slices only counts and offsets; the kernel rebases its request indices.

The compact workspace covers the launch grid's chunk capacity, including
every chunk a retained slice may use. Blackwell FP8 resolves the chunk
map and KV tile range during pipeline setup. It preserves the split counts
and FP32 accumulation order and needs no host read of the device lengths.

Target verification, chain drafting, multi-depth MTP and block drafting
refresh the same metadata when their cache lengths change. With compacted
KVP/DCP pages, planning follows the local-length refresh and uses the gathered
query-head count. Ranks choose their counts independently; the output/LSE
merge is unchanged. Sliding-window and interleaved-CP calls keep uniform splits.

Sliding-window and DCP masking remain supported; window boundaries use the
packed row's original query-token position.

### Test decode kernels

Regression coverage is in [tests/test_mla_decode.py](tests/test_mla_decode.py).
It checks packed-query geometry, split-KV workspace sizing, FP8/FP16/BF16
outputs and LSE, reducer variants, CUDA-graph replay, sliding windows, and DCP.
From the repository root, select this checkout's sources explicitly:

```bash
PYTHONPATH=tokenspeed-mla/python python -m pytest -q tokenspeed-mla/tests/test_mla_decode.py
```

GPU cases require SM100, SM103, or SM107; pytest skips them on other devices.
Add `-k 'not TestGPU and not TestCompile'` for CPU checks, `-k TestCompile`
for compilation checks across all three architectures, or `-k TestGPU` for
GPU checks. Compilation checks require a CuTe DSL and CUDA toolchain that
support the target architecture, even when no GPU is visible.

### SM107 decode

FP8 and FP16/BF16 decode share the existing kernel classes, scheduler,
split-KV reducer, and masking logic across SM100, SM103, and SM107. The public
wrapper selects the architecture from `query.device` and includes it in the
compile cache key and compiler target. Direct kernel construction requires
an explicit `compute_capability=(10, 0)`, `(10, 3)`, or `(10, 7)`.

#### SM107 FP8 output grids

On SM107, an `out` tensor with dtype `torch.float8_e4m3fn` selects
[`mla_decode_fp8_sm107.py`](python/tokenspeed_mla/mla_decode_fp8_sm107.py).
The wrapper packs rows in query-token then head order. The mixed grid
schedules M256 tiles on four CTAs, splitting QK/softmax and PV between
pairs. A fallback pair handles one 128-row half. A dedicated two-CTA grid
uses the same pair code and schedules M128 tiles directly.

FP8 output uses a dedicated pair when all rows fit in M128. For three M128
tiles, a pair grid avoids the padding of two M256 tiles. At KV capacities
of at least 16K, it is useful when two splits fit in a wave or the unsplit
grid uses at least 75% of the available pair slots across waves. Wider
queries can also use pairs from 16K to 64K when at least 16 splits per
tile fit in one wave.

For 257 to 384 packed rows at KV capacities of at least 64K, a nearly
full grid with spare pairs can use one M256 tile and an M128 tail.
A four-CTA cluster processes the wide tile or two independent tails.
A two-CTA cluster processes half a wide tile or one tail. The planner
checks both cluster capacities, the split floor and the available tail
slots. It groups tails in pairs of requests, so odd batches keep their
uniform tile height. The layout and reducer capacity are compile-time
choices. Batch size, KV length and split count remain runtime inputs.

The public BF16 output path keeps using the shared kernel. Direct BF16
launches through `_sm107_fp8_out_decode` keep the mixed grid. Each grid writes
the selected dtype directly, including in the reducer and empty-row stores.
Q/KV and probabilities remain FP8. For the split-KV output precision, see
[FP8 split-KV partial storage](#configure-fp8-split-kv-partial-storage).

#### SM107 memory and scheduling

The public wrapper uses FP32 for softmax exponentials and row sums. Packed
FP16 softmax remains an explicit option for direct kernel construction.
In the two-CTA path one warp group carries the running maximum and sum in
registers. Each CTA reads 64 keys. The PV operand can reuse half the
128-channel slabs at the same shared memory offsets. After QK completes,
TMA replaces only the other half. PV completion releases the slot for K.
The shared ring includes K RoPE data. It has seven stages with separate
K and V producers. For multi-tile pair grids with more than eight splits,
one warp issues both loads with V trailing K by three tiles in a six-stage
ring. K starts before the shared Q load. Adjacent rows write adjacent
partial LSE values. For FP32 partials on these short walks, the producer
groups 16 rows of 128 channels per stripe. The reducer uses the same
layout and keeps four contiguous channels per lane. This changes neither
the workspace size nor the FP32 summation order.

In the four-CTA path, two softmax groups alternate tiles. For pages of
64 tokens or fewer, TMA multicasts the matching K slabs to the PV pair.
The two physical rings share the same stage and barrier offsets. The PV
pair reserves two slots when the QK pair loads the two halves of Q.
A 128-token page uses separate V transfers because a V load spans both
K halves. For static grids with a page per K half, the V loader reads
the next page index before it waits for the current stage. Each softmax
warp sends its 32 rows of FP8 probabilities to the PV peer in a 4 KiB
transfer. One barrier tracks all four transfers. Static mixed grids
use 12 warps per CTA. The two softmax groups use two correction slots
for uniform-height static grids and four for mixed heights or cluster
launch control (CLC).

The kernel can keep the normalization base for small increases in row
maximum to skip PV rescaling. Direct output grids and mixed-height grids
that can store M256 directly use a threshold of 4 log2 units. Other split
grids use 8. The corresponding probability bounds of 16 and 256 fit in
FP8 E4M3. Changes in partitioning can change FP8 rounding, so output
and LSE are compared with an FP32 reference.

#### SM107 split-KV planning

Automatic split-KV planning starts with one wave. A pair grid trims 17
splits to 16 and 33 or 34 to 32 to avoid extra reduction work. Up to 16
splits, the reducer keeps weights in registers. Larger reductions share
weights through shared memory. Predicated loads zero-fill inactive splits,
so the reducer can accumulate a whole prefetched group in split order.

At KV capacities of 64K or more, an M256 grid can divide the last KV
partition of overflow requests into two walks of about 2:1. Requests
that fit in the preferred clusters keep their regular splits. With one
regular partition they write the final output directly. The launch grid
omits unused slots. Both cluster shapes and the reducer compute the same
bounds from the actual KV length. Explicit split floors above one disable
this request-specific subdivision.

On mixed-height grids the M128 tail has a separate split count. For
example, on 204 SMs with 384 rows per request, B16 uses two equal walks
on M256 and three walks of about 3:3:1 on M128. B64 processes M256
directly and splits M128 about 7:1. B4 at 128K uses eight wide walks
and ten tail walks with a shorter final chunk. Static grids handle these
assignments and small mixed splits. Dedicated split FP8 pairs enumerate
adjacent splits of a query tile along X and mark streamed K/V for early
L2 eviction at eight or more splits. Other grids retain CLC.

#### SM107 workspace sizing

Workspace bytes equal the number of staged rows times the allocated
split count times `512 * P + 4`, where `P` is 2 for FP16 partials or
4 for FP32. Uniform grids stage `ceil(H * q_len / M) * M` rows per
split request. Mixed-height grids use the tail split count, FP32
partials, and 384 rows per request or just 128 when the wide tile
stores directly. The public sizing helper covers both layouts.

The SM107 kernel supports up to 1,024 query rows per request, partial final
tiles, causal and non-causal attention, split-KV, LSE, PDL and CUDA graphs.
It does not support sliding windows, DCP or `local_visible_lens`. Rows with
no visible keys produce zero output and `-inf` LSE.

SM107 FP8/BF16-output compilation and GPU regression tests reject CuTe DSL warnings.
The mixed-cluster kernel issues CLC queries directly and owns its unswizzled
grid and response decoding, avoiding the deprecated example scheduler classes.

#### Additional decode optimizations

Other optimizations include:

- FP8 split-KV candidates are normalized to nonempty K partitions before
  workspace allocation and kernel launch. The reducer's static capacity is
  the power of two covering the split count, at least 8 splits. Splits past
  the runtime count are masked, so the capacity does not change outputs, and
  batch sizes with 2 to 8 splits share one binary. The reducer also selects
  1/2/4 disjoint D512 output bands when the real output rows do not fill the
  GPU. These changes adapt the split-KV and reducer optimizations from
  FlashInfer PR #4178 to TokenSpeed's folded-query layout; both reducer
  settings are included in the compile cache.
- Use the 2CTA UTCMMA instruction to reduce shared memory usage.
- Use as few mbarriers as possible.
- Separate K and V load warps can issue requests for different tiles concurrently.
- Use multiple stages (sub-tiling) for STG in the epilogue.

#### SM107 FP8 decode latency

Compared with `d59d75f90`, the geometric mean speedup over 16 H96
cases was **3.11%** (Q4 **4.52%**, Q8 **1.71%**). Fourteen cases
improved, led by B64 Q4 at 128K KV (**12.22%**). B1 and B4 Q4 at
64K slowed down by 0.14% and 0.05%. The eight H12 control cases
slowed down by 0.14% on average.

Each table shows baseline → updated median latency in microseconds and the
relative change (`baseline / updated - 1`, computed before rounding). B is
batch size, H is heads per device, and Q is query tokens per request. KV
lengths use 1K = 1,024 tokens.

The following table lists H96 Q4 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 18.19 → 18.22 | -0.14% |
| 1 | 128K | 27.35 → 27.33 | +0.08% |
| 4 | 64K | 47.64 → 47.66 | -0.05% |
| 4 | 128K | 94.38 → 92.35 | +2.20% |
| 16 | 64K | 181.72 → 171.73 | +5.82% |
| 16 | 128K | 334.27 → 309.58 | +7.98% |
| 64 | 64K | 662.92 → 609.40 | +8.78% |
| 64 | 128K | 1371.32 → 1221.94 | +12.22% |

The following table lists H96 Q8 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 26.61 → 26.57 | +0.15% |
| 1 | 128K | 46.50 → 46.45 | +0.09% |
| 4 | 64K | 84.14 → 81.19 | +3.63% |
| 4 | 128K | 153.14 → 146.54 | +4.50% |
| 16 | 64K | 268.19 → 261.28 | +2.64% |
| 16 | 128K | 519.19 → 506.71 | +2.46% |
| 64 | 64K | 1012.14 → 1010.54 | +0.16% |
| 64 | 128K | 2071.23 → 2067.67 | +0.17% |

The following table lists H12 Q4 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 14.97 → 15.01 | -0.27% |
| 1 | 128K | 19.55 → 19.60 | -0.23% |
| 4 | 64K | 27.13 → 27.04 | +0.32% |
| 4 | 128K | 45.29 → 45.46 | -0.37% |
| 16 | 64K | 74.84 → 75.13 | -0.40% |
| 16 | 128K | 133.97 → 134.18 | -0.16% |
| 64 | 64K | 274.75 → 274.98 | -0.08% |
| 64 | 128K | 537.29 → 537.02 | +0.05% |

The extra splits increased FP32 workspace for seven H96 cases. B4 Q4
at 128K and B4 Q8 at both lengths went from 24.05 to 30.06 MiB. At
both lengths, B16 Q4 went from 24.05 to 36.07 MiB and B64 Q4 from
zero to 32.06 MiB. All fit the existing public workspace estimate.

One 204-SM device ran causal decode with equal sequence lengths,
randomized 64-token pages, FP8 E4M3 inputs and output, FP32 softmax,
partial outputs and reduction. CUDA Graph timing included decode and
reduction with LSE enabled and PDL disabled. Across all 24 cases, the
updated kernel's maximum relative RMSE against FP32 was 2.918% and
its maximum absolute log2 LSE error was 3.815e-6 in eager and graph runs.

Each pass warmed up for five rounds, then timed 15 rounds of 20 calls
per version, alternating which version ran first. The second pass
reversed the case order and which version started each round. The H96
speedups were 3.14% and 3.00% in the two passes. The tables pool all
30 timings per version and case before computing medians and ratios.

#### Previous comparison

This section compares `d59d75f90` with `583b7de73`.

Against `583b7de73`, the geometric mean speedup over 16 H96 cases was
**3.06%** (Q4 **4.43%**, Q8 **1.71%**). The largest gain was **20.56%**
at B1 Q4 with 128K KV. Three H96 cases at B64 slowed down by up to
0.57%. The eight H12 cases averaged a 1.19% speedup separately.

The following table lists H96 Q4 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 19.52 → 18.31 | +6.62% |
| 1 | 128K | 33.46 → 27.75 | +20.56% |
| 4 | 64K | 49.99 → 48.32 | +3.45% |
| 4 | 128K | 98.24 → 93.96 | +4.55% |
| 16 | 64K | 184.54 → 182.19 | +1.29% |
| 16 | 128K | 338.29 → 336.29 | +0.59% |
| 64 | 64K | 658.38 → 657.47 | +0.14% |
| 64 | 128K | 1351.04 → 1355.48 | -0.33% |

The following table lists H96 Q8 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 28.33 → 26.68 | +6.18% |
| 1 | 128K | 46.73 → 46.51 | +0.48% |
| 4 | 64K | 84.20 → 82.45 | +2.13% |
| 4 | 128K | 154.49 → 150.07 | +2.95% |
| 16 | 64K | 271.73 → 266.60 | +1.92% |
| 16 | 128K | 518.36 → 513.05 | +1.04% |
| 64 | 64K | 1012.10 → 1017.89 | -0.57% |
| 64 | 128K | 2068.18 → 2073.98 | -0.28% |

The following table lists H12 Q4 decode latencies:

| B | KV | Baseline → updated (µs) | Change |
| ---: | ---: | ---: | ---: |
| 1 | 64K | 15.48 → 15.11 | +2.42% |
| 1 | 128K | 19.80 → 19.19 | +3.19% |
| 4 | 64K | 27.43 → 26.55 | +3.33% |
| 4 | 128K | 43.92 → 44.31 | -0.90% |
| 16 | 64K | 75.46 → 74.62 | +1.12% |
| 16 | 128K | 134.69 → 134.01 | +0.51% |
| 64 | 64K | 274.74 → 274.77 | -0.01% |
| 64 | 128K | 537.14 → 537.63 | -0.09% |

This comparison used the same timing protocol in a separate run. Both
versions used the same split counts and workspace sizes. The two H96
passes improved by 3.02% and 2.89%.

### MLA 2 decode benchmarks

The [MLA 2 benchmark article](https://lightseek.org/blog/tokenspeed-mla-2.html)
compares the M256, four-CTA MLA 2 implementation for NVIDIA Vera Rubin with
MLA 1, the Blackwell M128 implementation. The 16 workloads use 96 query heads
(H96), 4 or 8 query tokens (Q4 or Q8), batch sizes 1, 4, 16, and 64, and KV
context lengths of 65,536 or 131,072 tokens (KV64K or KV128K).
Speedup is baseline latency divided by MLA 2 latency for the same workload;
summary values are geometric means, while peaks are individual results.[^mla2-benchmark]

#### Same-GPU comparisons

Both comparisons below run on the same NVIDIA Vera Rubin GPU with FP8 inputs
and outputs; they do not measure the default BF16-output path.

| Baseline | Overall speedup | Q4 speedup | Q8 speedup |
| --- | --- | --- | --- |
| MLA 1 recompiled for NVIDIA Vera Rubin | 1.142× | 1.027× | 1.271× |
| Adapted FlashInfer | 1.327× | 1.227× | 1.434× |

MLA 2 has lower median latency than recompiled MLA 1 in 13 of 16 workloads,
including all eight Q8 workloads. Three Q4 workloads are slower. Native Q8
packing fills three M256 tiles, while Q4 fills only 75% of two tiles.

![MLA 2 versus recompiled MLA 1 on the same GPU across 16 H96 FP8 workloads](https://lightseek.org/blog/images/202610/tokenspeed-mla-2-recompiled-mla-1.png)

The FlashInfer comparison uses the benchmarked
[PR #6177](https://github.com/flashinfer-ai/flashinfer/pull/6177) implementation
with an H96-to-H128 adapter that splits Q8 into two Q4 requests. Timing includes
query packing and output unpacking. It compares native H96 support and tuning
against that adapted baseline, not native H128 performance or current
FlashInfer releases.

![MLA 2 versus adapted FlashInfer on the same GPU across 16 H96 FP8 workloads](https://lightseek.org/blog/images/202610/tokenspeed-mla-2-adapted-flashinfer.png)

#### Cross-hardware comparison

Across the same 16 workloads, MLA 2 on NVIDIA Vera Rubin achieves:

| Baseline | Geometric mean speedup | Peak speedup |
| --- | --- | --- |
| MLA 1 on NVIDIA B200 | 2.62× | 3.44× |
| MLA 1 on NVIDIA GB200 | 2.05× | 2.84× |

Both peaks occur at batch size 16, Q8, and KV64K. Each run uses one GPU.
Hardware, power, clocks, and implementations differ, so these ratios include
both hardware and software changes and do not isolate architectural gains.
These are kernel-latency results, not end-to-end serving results.

![TokenSpeed MLA across B200, B300, GB200, GB300, and NVIDIA Vera Rubin, normalized to B200](https://lightseek.org/blog/images/202610/tokenspeed-mla-2-cross-gpu-speedup.png)

The chart normalizes every series to B200 at 1×. For a comparison with GB200,
divide the NVIDIA Vera Rubin ratio by the GB200 ratio for the same workload.
Cross-hardware ratios are separate comparisons, not additional factors to
multiply by the same-GPU speedups.

## Kernel capabilities

### Prefill wrapper

The `tokenspeed_mla_prefill` wrapper provides the following capabilities:

- Ragged varlen prefill without padding:
  - `Q: [sum(q_lens), h_q, d_qk]`
  - `K: [sum(kv_lens), h_k, d_qk]`
  - `V: [sum(kv_lens), h_k, d_v]`
- Different Q/KV sequence packs (`cum_seq_lens_q` and `cum_seq_lens_kv` can differ)
- V can be read directly from the interleaved BF16 K/V projection, avoiding
  a separate copy into packed storage. Direct reads require contiguous
  channels, a 16-byte-aligned pointer, and token/head strides that
  are multiples of 64 elements. Other V layouts
  are packed automatically. Q and K are packed. The kernel accepts V
  strides at runtime, so changing those strides reuses the compiled kernel.
- Causal and non-causal execution
- Optional LSE return (`return_lse=True`)
- PDL enable/disable (`enable_pdl`)
- Kernel compile cache keyed by static config (such as `dtype`, `d_qk`, `d_v`,
  causal, LSE, and PDL)
- The wrapped FMHA path enables skip-correction.
- ex2-emulation (disabled by default on B200, and not supported on B300)
- CuTe DSL JIT backend

Input/output dtype behavior:

- The CuTe DSL backend accepts these input dtypes:
  - `torch.float16`, `torch.bfloat16`, `torch.float8_e4m3fn`, `torch.float8_e5m2`
  - MLA prefill supports only `torch.float8_e4m3fn`
- Prefill output tensor is BF16 (`torch.bfloat16`)
- Optional LSE output is FP32

### Decode wrapper

The `tokenspeed_mla_decode` wrapper provides the following capabilities:

- Query shape: `[B, q_len, H, kv_lora_rank + qk_rope_head_dim]`
- KV cache shape:
  - 3D: `[num_pages, page_size, D_total]`
  - 4D accepted and normalized internally
- Auto `split_kv` + workspace sizing and caching
- Supports FP16/BF16/FP8; FP8 path writes BF16 output, or FP8 output on
  SM107 when `out` is FP8 (see [SM107 decode](#sm107-decode)).
- Supports `H <= 128` and `1 <= q_len <= 4`; for example,
  `H=64, q_len=4` is supported.
- The wrapper computes and caches `split_kv` and `workspace_size` from
  runtime shape and device information.
- `is_var_seq`, `is_persistent`, and `enable_pdl` affect scheduling/compile variants.
- `causal_mask` supports causal and non-causal execution on FP16/BF16/FP8 paths.
- `window_left` bounds each block row's history: row `i` sees keys
  `[max(0, K - q_len - window_left + i), k_bound)`, the whole `q_len` block plus
  `window_left` tokens of context. The kernel starts its KV walk at the window
  rather than at key 0, so cost tracks the window, not the cache. `-1` (the
  default) is full history and compiles the same kernel it always did.
- Optional `out` tensor reuse
- `is_var_seq` and `enable_pdl` controls

## Configure FP8 split-KV partial storage

FP8 decode keeps normalized split-KV partial outputs in FP32 by default,
including on SM107. Setting `TOKENSPEED_MLA_FP16_PARTIALS=1` before import
opts into FP16 storage and adds a rounding step. On SM107 with FP8 output,
this opt-in applies only to dedicated M128 grids with multiple tiles per
request and more than eight splits. Other SM107 FP8-output grids retain FP32.

Accumulation and log-sum-exp remain FP32. With FP16 storage the reducer
applies `output_scale` after combining partials. Direct FP8 kernel callers
must explicitly specify `partial_fp16` and a `reducer_max_splits` capacity
that covers every split in their launches.

## Use the Python API

The following examples show the decode and prefill wrappers.

### Decode

```python
import torch
from tokenspeed_mla import tokenspeed_mla_decode

# query: [B, q_len, H, D_qk]
# kv_cache: [num_pages, page_size, D_total]
out = tokenspeed_mla_decode(
    query=query,
    kv_cache=kv_cache,
    workspace_buffer=workspace_buffer,  # torch.int8, 1D
    kv_lora_rank=kv_lora_rank,
    qk_rope_head_dim=qk_rope_head_dim,
    block_tables=block_tables,          # [B, max_pages]
    seq_lens=seq_lens,                  # [B]
    max_seq_len=max_seq_len,
    softmax_scale=softmax_scale,
    enable_pdl=False,
)
```

### Prefill

```python
import torch
from tokenspeed_mla import tokenspeed_mla_prefill

# query: [sum(q_lens), h_q, d_qk]
# key:   [sum(kv_lens), h_k, d_qk]
# value: [sum(kv_lens), h_k, d_v]
out, lse = tokenspeed_mla_prefill(
    query=query,
    key=key,
    value=value,
    seq_lens=seq_lens,
    cum_seq_lens=cum_seq_lens_kv,
    max_seq_len=max_kv_len,
    batch_size=batch_size,
    softmax_scale=softmax_scale,
    is_causal=True,
    return_lse=True,
    cum_seq_lens_q=cum_seq_lens_q,  # optional, when Q/KV lengths differ
    max_seq_len_q=max_q_len,        # optional
    enable_pdl=False,
)
```

## Release the package

The
[release-tokenspeed-mla workflow](https://github.com/lightseekorg/tokenspeed/actions/workflows/release-tokenspeed-mla.yml)
builds a source-only `py3-none-any` wheel from this repository and publishes it
to PyPI. Packaging does not require a GPU or CUDA compiler; the kernels compile
with CuTe DSL and Triton at runtime.

Before the first release through this workflow, configure a
[PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for the existing `tokenspeed-mla` project:

- Owner: `lightseekorg`
- Repository: `tokenspeed`
- Workflow filename: `release-tokenspeed-mla.yml`
- Environment: `pypi`

To release a new version, follow these steps:

1. Merge kernel changes, then update `[project].version` in
   `tokenspeed-mla/pyproject.toml` when a release is needed. Prefer a separate
   version-bump PR; multiple code changes can share one release.
2. After merging the version bump, dispatch the workflow from `main`:

   ```bash
   gh workflow run release-tokenspeed-mla.yml \
     -R lightseekorg/tokenspeed --ref main
   ```

   The workflow refuses versions already present on PyPI and checks the wheel's
   metadata, JIT sources, and license notices before publishing.
3. Wait for PyPI publication, then use `update-tokenspeed-kernel-mla.yml` with
   `mla_version=<version>` to open the dependency-update PR.

For local packaging checks, use Python 3.12 and install `build`, `packaging`,
`pytest`, and `twine` in a virtual environment. From the repository root:

```bash
(cd tokenspeed-mla && python -m pytest tests/test_release.py -q)
python -m build tokenspeed-mla --wheel --outdir dist
python -m twine check --strict dist/*
python tokenspeed-mla/scripts/check_release.py \
  --package-dir tokenspeed-mla --dist-dir dist
```

[^mla2-benchmark]: The same-GPU tests use FP8 queries, KV data, and outputs;
    64-token pages; a cold L2 cache through KV rotation; and disabled programmatic
    dependent launch (PDL). Latency is the median of 15 repeats of 20 CUDA graph
    iterations, including split-KV reduction and, for adapted FlashInfer, query
    packing and output unpacking. MLA 1 is recompiled with four key and four value
    stages. Overall geometric means weight all 16 workloads equally; Q4 and Q8
    means each cover eight workloads. See the linked article for the full
    benchmark context.
