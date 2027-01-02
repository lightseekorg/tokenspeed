# AMD LLM kernels

This document describes the contracts, algorithms, numerical behavior, and
performance tradeoffs of TokenSpeed's AMD kernels. For package installation
and an overview of the supported architectures, see the
[package README](../../../README.md).

## Kernel conventions

### Names

Profilers use the name of the function decorated by `@gluon.jit`. Give the JIT
kernel the same name used for `tokenspeed-kernel` registration, such as
`gluon_mm_mxfp8_gfx950`, and name its Python launcher `launch_<name>`, such as
`launch_gluon_mm_mxfp8_gfx950`. A companion kernel launched only by that op
inserts its role before the architecture suffix, as in
`gluon_dsv41_selected_attention_reduce_gfx950` or
`gluon_mha_prefill_sliding_gfx950`. Kernels shared by several registered ops
keep descriptive names.

A `repr=` argument on the JIT decorator replaces the compiled symbol shown by
profilers. Its base string must also match the kernel's `def` name; the
appended constexpr suffix is allowed.

### Barriers

Do not add `gl.barrier()` for shared-memory (LDS) hazards that the compiler
can see. The Gluon compiler's membar analysis tracks every LDS read, write,
atomic, async copy, and scratch-backed op, including layout conversions,
reductions, and atomic result broadcasts. It inserts a CTA barrier immediately
before the first conflicting access, including across loop back-edges.

The compiler also emits a barrier immediately after every
`async_copy.wait_group` or `tdm.async_wait`. A `load_shared_relaxed` skips only
the barrier against the copy covered by that wait, not the write-after-read
hazard against a later copy that refills its slot. Lowering a `release` or
`acq_rel` atomic emits a barrier before it; an `acquire` atomic emits one after
it. A manual barrier next to any of these operations duplicates the `s_barrier`.
If placed earlier than the compiler's minimal placement, it can also constrain
the instruction schedule.

Keep an explicit `gl.barrier()` only where the compiler cannot see the hazard:

- Ordering global-memory traffic across threads of one workgroup. Examples
  include initialization stores followed by an overlapping scatter, stores or
  atomics that all threads must issue before one thread increments a `relaxed`
  counter, and rereading a global buffer that other threads just wrote. Add a
  comment that explains what the barrier orders.

Iris push collectives also retain explicit workgroup barriers around their
cross-rank publication protocol. The VMEM drain and system-scope atomics order
one subgroup's traffic, but the barriers synchronize all producer subgroups
before they publish a generation and all consumer subgroups before they read
the peer inbox. Removing either rendezvous can increase cross-rank skew and
regress performance even when the generated kernel remains correct.

### Inline assembly

Prefer Gluon ops, followed by LLVM intrinsics through an extern `.ll` library
(see `_extern.py`), over inline assembly. The compiler inserts wait states
between dependent instructions and protects live registers only for
instructions it can see; it does not inspect an assembly block. Use inline
assembly only when neither alternative provides the required operation, and
follow these rules:

- Explain why it is necessary in an `# asm:` comment at the call site.
- Declare every register that the template writes, including outputs and
  `~{...}` clobbers such as SCC and VCC.
- Do not read a value inside its producer's hazard window, such as an MFMA or
  transcendental result, or an SGPR that a VALU instruction just wrote. Pass
  the value through a compiler-visible op first.
- Do not pad with `s_nop`.
- Call `_extern.convergent_marker()` right before a block that waits for a word
  that another lane of the same wave may store. LLVM may otherwise copy the
  block into both sides of a branch, where one side waits for the other.

`tokenspeed-kernel/test/amd/gfx950/ops/test_inline_asm_gfx950.py` lists the
allowed helpers and checks these rules on the compiled kernels.

### Cache hints (gfx950)

A load's non-temporal (`nt`) bit affects large-stream throughput and whether
the stream evicts smaller data that other programs reread. Both
`cdna4.CachePolicy(nontemporal=True)` and the legacy `cache=".cg"` or
`cache_modifier=".cg"` set it. The `.cg` form adds `sc0`; measured performance
is the same.

Measurements on MI350X used a cold 1 GB BF16 stream across the whole GPU.
Without the hint, register loads, direct-to-LDS copies, and loads in an MFMA
operand layout all plateau near 4.2 TB/s. With the hint, register and
direct-to-LDS loads reach 5.8–5.9 TB/s, and operand-layout loads reach
5.0 TB/s, once a CU keeps 24–32 KB in flight.

- Use `nt` for data that a launch reads once, such as weights, recurrent
  states, scale words streamed with a weight, and single-use logits or values.
  Without the hint, the stream can also evict activations that every column
  tile rereads. In measured workloads, omitting it made GDN verify 2x slower
  at 64 requests, MoE decode stages 1.15–1.2x slower, and decode GEMM up to
  1.6x slower.
- Keep the default policy for data that several programs reread, such as
  activations or a small weight that several row tiles read from L2. Applying
  `nt` to a 0.3–1 MB shared-expert weight read by 4–8 row tiles was 5–20%
  slower.
- Stores gain nothing from `nt` in a streaming copy: 4.6 TB/s with the hint
  versus 4.8 TB/s without it. The `scope=` coherence bits (`sc1` and
  `sc0 sc1`) do not make loads faster.

## GEMM

### gfx1151 small BF16 projections

`gluon_mm_bf16_decode_gfx1151` reads the original contiguous BF16
`[N, 2048]` weights for `N = 12352` or `248320`. It accepts one or two
activation rows and a contiguous BF16 result. The operands and result need
32-byte alignment. Tuned hipBLASLt replays keep the library path.

One wave produces 16 output channels. It prefetches the next 128 columns
while the current tile accumulates in FP32 with WMMA. Each wave starts
one tile later than its predecessor and wraps around K, matching the block
order of the tested default library solution. It stores only the valid
columns of the transposed result and needs no second copy of the weights.

### gfx950 BF16 projections with FP32 output

`gfx950/gemm/fp16/fp32_output.py` returns FP32 output for the measured `[N,K]`
pairs `[8,4608]`, `[384,4608]`, `[3792,4608]`, `[3808,4608]`, and
`[4608,1536]`. It also covers the half-width Inkling2 projections
`[2152,2304]`, `[2168,2304]`, `[128,2304]`, and `[2304,768]`; these K-slice
variants use the same design but have not been benchmarked. QKV support covers
the rows that a looped layer projects from a separate K or V source:
`[256,2304]`, plus `[264,2304]` with a full layer's taps on the QKV split.
The narrow path widens BF16 products exactly and uses a fixed row-local tree.
The wide path reuses the existing MFMA/LDS kernel with fixed 16x64x64 tiles.
The QKV shapes (a local layer's, and a full layer's with its projected
convolution taps) use twelve fixed K partitions with FP32 partials folded in
split order, not arrival order. Neither reduction depends on the batch size.
The caller supplies zeroed arrival counters, which each launch resets.
Past a measured row count per shape (decode sizes keep the split programs),
one program walks all of K for its 64x64 or 128x128 tile instead: it runs
each split as its own MFMA chain from zero, with the split kernel's
instruction and operand layouts, and adds the splits' sums in split order.
That gives every output the split kernel's bits without FP32 partials in
memory. At prefill sizes this is several times faster than a program a split
and close to hipBLASLt.
Each view must span at most 4 GiB from its base pointer, and split-K
partial-tile element offsets must fit signed int32; larger inputs raise
before launch rather than wrap a raw-buffer offset. The wide path copies
operands with odd row strides or unaligned bases into aligned storage for its
direct-to-LDS loads.

### gfx950 dense BF16 projections

The gfx950 package provides dense BF16 projection kernels: an eight-wave
warp-pipeline prefill kernel, and a split-K tiled MFMA kernel for Kimi K3 and
Qwen3.8-Flash-Next decode batches.

#### Contract

- The operation computes `A @ B.T` from K-contiguous BF16 matrices shaped
  `[M, K]` and `[N, K]`, producing BF16 output.
- The kernels support padded row strides and caller-owned outputs when their
  inner stride is one. Quantization scales and block sizes are not supported.
- The prefill kernel takes any `M` and `N`; `K` must be a multiple of 128 and
  at least 256.
- Automatic selection uses the prefill kernel when its workgroups, one
  256x256 output block per CU, keep most CU time busy over all rounds: 70%
  for the Kimi K3 projection shapes in `_K3_PREFILL_SHAPES` (MI355X: at least
  even with hipBLASLt above it, up to 1.28x, at any reduction length), and
  77% for the Qwen4-35B-A3B TP1 GDN in_proj, attention QKV and attention
  o_proj in `_QWEN4_PREFILL_SHAPES`, whose long reductions past two rounds
  also need nearly every CU busy (MI350X; o_proj: 6145-8192 and 12545-16384
  rows).
- On MI350X the prefill kernel issues MFMAs in 96-97% of its loop's cycles
  (in-kernel timestamps), so its 1.0-1.1 PFLOP/s is not a schedule limit: the
  shader clock under this load is 1.2-1.45 GHz (power management), and per
  tile the prologue and the store add 16% to the loop, and partial rounds
  of workgroups the rest. hipBLASLt sits at the same place (0.97-1.03x at
  4096-16384 rows of in_proj, QKV, PLE KV and MTP fc).
- `launch_gluon_mm_a16w16_prefill_wait_rows_gfx950` runs the prefill tile
  over activation rows that land while it runs (a gather's rows, for
  instance). The rows split into equal source ranges, each tiled by 256 rows
  from its first row; a tile is read only once its int32 ready counter
  reaches the call's target (wrapping counts). Persistent programs, a
  multiple of eight that the caller sizes to leave the producer CUs (each
  program holds a whole CU), take tile `c` of every source before tile
  `c + 1`, `GROUP_SIZE_M` row tiles at a time over all column tiles, each
  round's consecutive work on one XCD. Every tile reduces K as the full
  GEMM's does, so the bits match it.
- The decode kernel takes contiguous inputs with `2 <= M <= 512` and writes BF16
  or FP32 (the MoE router). It runs only `(N, K)` and M buckets
  (`4, 8, 16, 32, 64, 128, 256, 512`) with a config: a measured one in
  `_DECODE_CONFIGS`, or, for the buckets `_DERIVED_DECODE_BUCKETS` lists, one
  `_derived_decode_config` computes from the bucket, the weight shape and the
  CU count. A measured shape may also list finer bounds inside a bucket
  (`48, 96, 144, 160, 192, 288, 384`), each serving the rows from the bucket below
  up to it, so a few rows past a power of two do not take the next bucket's
  tiles. Each measured entry beat `torch.mm` (hipBLASLt) by at least 4%, at
  the row counts its model sends, in cold-cache sweeps at Kimi K3 TP8, Muse
  Spark TP4/TP8, Qwen3.8-Flash-Next TP1/TP2, Qwen4-35B-A3B TP1 and
  GLM-5.3-Flash TP4 shapes; table comments note the exceptions. Each derived
  bucket beat `torch.mm` at every row count timed inside it (the
  Qwen4-35B-A3B TP1 MoE router; the GLM-5.3-Flash MoE router and DSA
  indexer projections at 17-64 rows), in cold-cache graph replay on MI350X.
- `launch_gluon_mm_a16w16_decode_add3_gfx950` computes `A @ B.T + X + Y` in
  one launch, adding both BF16 addends to the FP32 accumulator before the
  single rounding. It reuses the decode tile for `M` and accepts only buckets
  without split-K (Kimi K3 latent up-projection, `2 <= M <= 32`), replacing a
  separate add kernel.
- `launch_gluon_mm_a16w16_column_shard_gfx950` runs the decode kernel over a
  column shard `[shard_n, K]` of a replicated weight with full-K 16x16 tiles
  (512-deep K, three buffers). Every output issues its 16x16x32 MFMAs over K
  in order on one FP32 accumulator, whatever the tile shape. When the full
  GEMM's measured config has no split-K
  (`supports_gluon_mm_a16w16_column_shard_gfx950`), each column therefore
  equals the replicated GEMM's bitwise.
- `launch_gluon_grouped_mm_a16w16_decode_gfx950` runs the decode kernel over
  `G` independent `[N, K]` weights in one launch (MLA absorption and value
  projection, DeepSeek V4.1 `wo_a`), with an optional sigmoid gate or
  group-32 E4M3 output in the epilogue, for the `(G, N, K)` and M buckets of
  `_GROUPED_DECODE_CONFIGS`. `compile_gluon_grouped_mm_a16w16_decode_gfx950`
  compiles every bucket's binary for one operand layout without launching;
  the registered grouped `bmm` and MLA value projection call it during
  startup warmup, so a row count the startup forward did not run (a short
  prefill chunk, a mixed batch's extend rows) compiles nothing while serving.
- Other shapes retain the default PyTorch path. The small- and medium-M
  kernels remain available for direct use, but the package does not register
  them for automatic selection.

#### Algorithm

One workgroup computes a `256 x 256` output tile in 64-wide K steps with eight
wave64s. Four `128 x 128` accumulator quadrants use native BF16 MFMA. The waves
divide both the global-to-LDS loads and the output quadrants.

Vectorized asynchronous copies stage A and B into padded, double-buffered LDS.
MFMA work on one buffer overlaps loading the next K tile into the other buffer.
The epilogue converts each accumulator quadrant to BF16 and stores it with
vectorized buffer operations. Partial tiles clamp out-of-range rows and
columns onto the last valid one and mask them out of the stores. XCD-aware
grouped tile ordering distributes adjacent output tiles across the eight XCDs.

Decode GEMMs are weight-bandwidth bound, so the decode kernel uses 16- to
128-row tiles over one- to three-buffer LDS pipelines and splits K when the
output alone has too few tiles to fill the GPU. Tiles whose operands fill
`4096 / BLOCK_K` rows can run on eight waves. The weight copies are
non-temporal (`WEIGHT_NT`, the `nt` cache bit; only the decode launcher sets
it) in the M buckets whose rows fit one row tile, which read each weight
byte once: without the hint the weight stream evicts the activation every
column tile re-reads, and those launches ran 2-45% slower on MI350X (Kimi K3
LM head and KDA projections, Muse post-expert, Qwen3.8 MTP fc, Qwen4
router). A bucket with more rows than a tile reads the weight once per row
tile and keeps cached copies: non-temporal ones ran 5-26% slower there
(Kimi K3 shared gate/up at 48-96 rows of 32-row tiles, Qwen3.8 MTP fc at
64 rows, Qwen4 router at 128-256 rows), unless it measured faster
non-temporal and is listed in `_DECODE_NT_ROW_TILE_BUCKETS` (Kimi K3 shared
down at 72-96 rows of 64-row tiles: 11.2 against 12.3-12.7 us). The hint
follows the bucket, not the row count, so a bucket keeps one binary.
A derived config applies the bandwidth model
of the gfx950 Gluon tutorials (a CU needs about 24-32 KB of non-temporal
loads in flight to stream at the whole-GPU ceiling, so the rate grows with
the busy CUs, and each program pays one memory round trip before its first
MFMA): 32-row tiles for
up to 32 rows and 64-row tiles above, 32-wide column tiles (16-wide for
weights of at most 1024 rows under 64-row tiles), `SPLIT_K` doubled while
the programs still fit one per CU and each split keeps at least 256 of K,
and each split's range issued as at most eight K tiles up front (one LDS
buffer each, within three quarters of the LDS) or streamed through three
buffers when deeper. Both operand tiles sit in LDS in the row order of
`compute_efficient_padded_shared_layout` (rows in order where it has no
layout for the tile), and the direct-to-LDS copies follow that order so each
wave still writes one contiguous 1 KiB run. With rows in order, the 16 rows
that one `ds_read_b128` of an operand serves together share banks, 2- to
4-way for these tile shapes. When a program's K range has at
most eight tiles, it can instead give each tile its own LDS buffer and issue
every copy up front, waiting on one memory round trip rather than one per
refilled buffer; longer ranges run those buffers as a ring that keeps all but
one K tile in flight. A row tail (`TAIL_M`, the ninth config element) gives each
program a second accumulator of `TAIL_M` rows that reuses every weight tile
the main one reads, so a row count such as 144 or 288 streams the weight once;
it runs only in the ring. Each split writes an FP32 partial through to memory,
each 16x16 MFMA block stored as 1 KiB in lane order so every store and uncached
reload covers whole cache lines, waits for its stores, and bumps a per-tile
counter with a relaxed atomic; the last split to arrive sums all partials in
split order with cache-bypassing loads, writes C, and resets the counter, so
one launch does both phases without an acquire-release fence and results are
deterministic. The caller passes the counters zeroed and gets them back zeroed
(`gemm/splitk.py`);
`gluon_mm_a16w16_decode_num_counters_gfx950` sizes them. The counters sit 64
bytes apart (`SPLITK_COUNTER_STRIDE`): packed counters serialize the tiles'
atomics on one cache line. The router gate GEMM (256 x 2048) went from 5.10 /
5.43 / 5.63 / 5.74 us to 4.78 / 4.44 / 4.66 / 4.98 us at 32 / 64 / 128 / 256
rows. Tiles with at least
eight outputs per lane store C through a row-contiguous layout, 16 bytes per
lane. An optional XCD remap keeps the M tiles that share a weight tile on one
XCD's L2.

### gfx950 skinny BF16 GEMM

`gluon_mm_a16w16_skinny_gfx950` (`gemm/fp16/skinny.py`) computes `A @ B.T` for
a few BF16 rows against a cold `[N, K]` weight whose read dominates.

#### Contract

- `A` is a contiguous `[M, K]` BF16 activation, `B` a contiguous `[N, K]` BF16
  weight, the output a contiguous `[M, N]` BF16 tensor, all on one GPU and
  each at a 16-byte aligned address. The launcher refuses strided and
  unaligned tensors (the direct-to-LDS loads have no lowering without the
  alignment).
- It runs only the `(N, K)` shapes and row counts in `_SKINNY_CONFIGS`, each
  measured faster than the other `gemm.mm` solutions with cold weights;
  `supports_gluon_mm_a16w16_skinny_gfx950` answers for a problem.
- M is a runtime argument, up to `SKINNY_MAX_M` (256). A launch runs the
  smaller of two row tiles, 64 or 128 rows, that covers M; past 128 rows it
  runs ceil(M / 128) tiles of 128 rows, each reading the weight again (the
  128-row binary has the row-tile arithmetic, `ROW_TILED`; the 64-row one
  does not). The binaries (one per row tile, and the reduce)
  depend only on the weight's shape: the kernels specialize no pointer, so
  neither a tensor's alignment class nor whether its storage fits in 2 GB
  keys a binary, and they state the 16-byte alignment instead.
  `compile_gluon_mm_a16w16_skinny_gfx950(B)` compiles them without a launch,
  whatever row count startup runs and wherever the served activation and
  output live.
- Nothing here compiles at import. A caller compiles at startup with
  `compile_gluon_mm_a16w16_skinny_gfx950`; one that does not compiles each
  row tile at its first launch.
- A row's bits depend only on that row and the weight: not on M, on the row
  tile, or on the other rows of the launch.
- The first launch writes FP32 partials to scratch laid out
  `[SPLIT_K, 256, N]` row-major (256 = `SKINNY_MAX_M`): split `s`, row `m`,
  column `n` is element `(s * 256 + m) * N + n`. Split `s` covers
  `K[s * K / SPLIT_K : (s + 1) * K / SPLIT_K]`; rows at and past M are not
  written. `_SKINNY_CONFIGS[(N, K)]` gives `SPLIT_K`.
  `launch_gluon_mm_a16w16_skinny_parts_gfx950` runs only that first launch and
  returns `(partials, split_k)` so a fused consumer (such as TP4 `moetail`)
  can sum the partials in split order without a separate reduce launch. Its
  shapes are in `_SKINNY_PARTS_CONFIGS`; `gemm.mm` does not take them.

#### Algorithm

- Each program owns one 64-column weight slab of one K slice for one row tile
  and reads it from HBM once. Up to 128 rows, all M rows form one row tile
  (`N / 64 * SPLIT_K` programs), so the weight traffic does not grow with M.
  Past 128 rows each 128-row tile has its own `N / 64 * SPLIT_K` programs,
  which read the weight again: ceil(M / 128) weight passes in all.
- A and B tiles go straight to LDS two K tiles ahead of the MFMA
  (`32x32x16`) that reads them, through a ring of three LDS buffers. The K
  loop is a real loop: unrolling it keeps every tile's offsets live, and the
  VGPR count that follows costs the wave occupancy that hides HBM latency.
  The K tile is 128 for the 64-row tile and 64 for the 128-row tile, so three
  tiles fit LDS; it does not change the result.
- B tiles sit in LDS as `[K, N]` with K contiguous, the weight's own order
  and the MFMA operand's. One wave's direct-to-LDS load writes a contiguous
  span of 512 elements (64 lanes of 16 bytes), so the layout pads between
  spans; a shorter padding interval has no direct-to-LDS lowering.
- `gluon_mm_a16w16_skinny_reduce_gfx950` then sums the partials in split order
  (`((p0 + p1) + p2) + ...` in FP32) and rounds once to BF16. One program is
  four waves of 16-byte loads: 16 rows of 64 columns. The alignment is
  stated for the first split's base only; the other splits sit at constant
  offsets from it, and a test asserts that every buffer load of the compiled
  reduce is `buffer_load_dwordx4`, 16 bytes a lane.
- The K split, the MFMA order inside a split, and the split summation order
  depend only on `K` and `SPLIT_K`, which gives the row invariance above.

### gfx950 pipelined BF16 GEMM

`gluon_mm_a16w16_pipelined_gfx950` (`gemm/fp16/pipelined.py`) computes
`A @ B.T` in one launch of whole-K output tiles: no split-K, no partials,
counters or reduce kernel.

#### Contract

- `A` is a contiguous `[M, K]` BF16 activation, `B` a contiguous `[N, K]` BF16
  weight, the output a contiguous `[M, N]` BF16 tensor, all on one GPU and
  each at a 16-byte aligned address; the launcher refuses others.
- It runs only the `(N, K)` shapes and row ranges in `_PIPELINED_CONFIGS`,
  each measured faster than the other `gemm.mv` and `gemm.mm` solutions
  inside a captured decode-like graph (cold weight, hot activation);
  `supports_gluon_mm_a16w16_pipelined_gfx950` answers for a problem.
- M is a runtime argument and no pointer is specialized, so one binary per
  row range of a weight shape serves every row count of the range and every
  tensor location; `compile_gluon_mm_a16w16_pipelined_gfx950(B)` compiles
  them without a launch.
- A row's bits depend only on that row and the weight, whichever row range
  (and config) the launch takes.

#### Algorithm

- Program `pid` (after an XCD remap that keeps the row tiles of one column
  tile on one XCD's L2) computes row tile `pid % cdiv(M, BLOCK_M)` of column
  tile `pid // cdiv(M, BLOCK_M)` over all of K.
- A and B tiles go straight to LDS `NUM_STAGES - 1` K tiles ahead of the
  `16x16x32` MFMA that reads them. Both use
  `compute_efficient_padded_shared_layout`; the load layout is derived from it
  so each wave's 16-byte-a-lane load fills one 512-element padding interval.
  Rows past M and columns past N clamp onto the last valid one; the store
  masks them. The last `NUM_STAGES - 1` iterations reload the last K tile
  into a buffer no MFMA reads, keeping the wait counts uniform.
- It is selected where it beat hipBLASLt on MI350X: the Qwen3.8 MoE router
  (512 x 2560) at 65-320 rows, where hipBLASLt splits K, the Qwen3.8 LM
  head (248320 x 2560) at 49-64 rows, and the GLM-5.3-Flash TP4 KDA o_proj
  (4096 x 2048) at 17-64 rows. A weight may list several row ranges, each
  with its own config (the o_proj: 16-wide column tiles to 32 rows, 32-wide
  ones in two row tiles above); every config sums an output's K values in
  the same order, so a row's bits do not change at a range boundary.
- Large-M tiles of this form (full-M rows, 64-wide columns) do not beat
  hipBLASLt on the GDN in_proj or attention QKV at 64-320 rows: with 40 KB of
  direct-to-LDS loads per 64-wide K step, the loads' cost adds to the MFMA
  time instead of overlapping it whatever the pipeline depth (3-7 stages), and
  the texture data unit is busy about 68% of the kernel.

### gfx950 per-head BF16 GEMM (MLA absorption and value projection)

`gluon_bmm_a16w16_heads_gfx950` (`gemm/fp16/heads.py`) computes
`C[m, h] = A[m, h] @ W[h]` for every head in one launch: the MLA query
absorption (`w_kc`) and value projection (`w_vc`) of a prefill chunk. The
absorbing MLA prologue's gfx950 solution (`gluon_mla_absorb_prologue_gfx950`
of `attention.mla_absorb_prologue`, past 8192 token-heads) and
`attention.mla_project_value_fp8` call it.

#### Contract

- `A` is `[M, H, K]` BF16 with unit inner stride and any token and head
  strides (the absorption reads `q_nope` inside `q_b_proj`'s rows); `W` is
  `[H, K, N]` BF16 with K contiguous (the absorbed weights' gfx950 layout);
  `C` is `[M, H, N]` with unit inner stride. Every row, head and weight
  column starts 16-byte aligned; the launcher refuses others.
- Only the `(N, K)` of `_HEADS_CONFIGS` run: GLM-5.3's absorption (512, 192)
  and value projection (256, 512).
- The FP32 accumulator is rounded to BF16 once; a BF16 `C` stores it, an
  E4M3 `C` converts that BF16 value (exactly what an FP8 store of a BF16
  result writes, as the MLA prologue's store conversion does).
- `quant_group=128` instead writes E4M3 codes and FP32 scales
  `[M, H * N / 128]` in the token-group quantizer's reciprocal form on the
  BF16 result (`scale = max(amax, 1e-10) / 448`, `code = e4m3(clamp(y * (1 /
  scale)))`), bit for bit as `fp8_group_quantize_into` writes them: the input
  of the block-FP8 output projection, so the BF16 projection is never
  materialized.
- With the plain epilogue the absorption may also make the NoPE MLA write
  of its rows (`MLAWriteFold`): the query's RoPE channels and the latent
  rows into their cache slots (paged or flat, optional write mask), bytes
  as `apply_rope_mla_set_kv_buffer_triton` writes them without rotation,
  including its `sanitize` clamp.
- M is a runtime argument (no recompiles across row counts); tile offsets
  are int32 from per-program int64 bases, and the launcher bounds a tile's
  row span below 2^31 bytes; latent rows and cache slots address in int64.
- A row's bits depend only on that row and the weight; every output sums its
  K tiles in order, so it may differ from a library `bmm` by one BF16 step.

#### Algorithm

- Program `pid` (after an XCD remap that keeps one head's programs on one
  XCD, so its weight stays in that L2) computes head `pid // (row tiles *
  column tiles)`, then a row tile, then a column tile, over all of K.
- A and W tiles go straight to LDS `NUM_STAGES - 1` K tiles ahead of the
  `16x16x32` MFMA that reads them, as in the pipelined GEMM; the short K walk
  (6-16 tiles) is unrolled and issues no loads past the last tile.
- 128x256 tiles with 32-deep K tiles in three stages hold 72 KB of LDS, so
  two programs share a CU and one's epilogue overlaps the other's loads.
- The E4M3 query and the quantized value projection leave from the
  epilogue, so no BF16 intermediate is written and read back, as a library
  BF16 `bmm` followed by the prologue or the quantizer would.

### gfx950 single- and few-row BF16 GEMV

`gluon_rowcta_bf16_gemv_gfx950` (`gemm/fp16/decode_gemv.py`) computes
`x @ w.T` for one or a few BF16 input rows with cold weights.

#### Contract

- `x` is a contiguous `[M, K]` matrix, `w` a contiguous `[N, K]` matrix and
  `out` a contiguous `[M, N]` destination, all BF16. `K` is a compile-time
  constant.
- `gemm.mv` takes any single row with `N, K >= 128`. `gemm.mm` hands a single
  row to this GEMV only for the `(N, K)` shapes in `_PREFERRED_SHAPES`.
  The dense decode GEMV routes its own measured single-row shapes to `mv`.
- Multiple input rows require an `(N, K)` bucket in `_ROWS_CONFIGS`. Each row
  is bitwise the single-row GEMV of that row; `M` is a runtime argument and
  each power-of-two bucket uses one binary.
- `gluon_gated_rowcta_bf16_gemv_gfx950` fuses per-head weightless RMSNorm and
  sigmoid gating into a single-row projection. It matches the separate
  Triton gated norm and GEMV bitwise. `gemm.mv_weightless_rmsnorm_gated_sigmoid`
  takes it for measured `_GATED_SHAPES` when the separate gated-norm and GEMV
  providers match.

#### Algorithm

A single-row program streams one weight row in `BLOCK_K` chunks and reduces
its FP32 partial sums once. `BLOCK_K` and the subgroup count follow `K`,
except for the measured `(N, K)` entries in `_CONFIGS`.

A few-row program streams a tile of weight rows, reusing each load across
its input rows. Each (input row, output) keeps the single-row reduction;
FMA throughput limits this path to a few rows. All of a lane's weight chunks
are issued up front and the input rows one chunk ahead, so a wave waits for
one memory round trip instead of one per chunk. The gated projection
recomputes its normalized, gated input in every program.

### gfx950 FP32 router GEMV

`gluon_fp32_router_gemv_gfx950` (`gemm/fp32/router_gemv.py`) computes
`(x @ w.T) * multiplier` in FP32 for router batches, with a GEMV (one program
per output, `1 <= M <= 16`) or the split-K MFMA GEMM
`gluon_fp32_router_gemv_splitk_gfx950`. `gemm.fp32_router_gemv_plan` selects
it on gfx950 and transposes the router weight once to `[N, K]`.

#### Contract

- `x` is a contiguous FP32 `[M, K]` matrix and `w` a contiguous FP32 `[N, K]`
  matrix.
- The split-K GEMM runs only the `(N, K)` shapes and M buckets in
  `_PREFERRED_SPLITK_CONFIGS`, where it beat the GEMV or hipBLASLt by at
  least 4% in cold-weight graph sweeps (Muse Spark's 8192 x 256 router at
  9-96 rows). Other batches with `M <= 16` and `K <= 16384` run the GEMV; the
  rest take `torch.addmm` with `multiplier` as alpha.
- GEMV: a row's logits are bitwise the same at every `M` it serves. Split-K: a
  row's logits depend only on the M bucket, and repeat calls are bitwise
  stable.
- One binary per (shape, multiplier, M bucket): power-of-two buckets up to 16,
  then one per split-K config. `M` is a runtime argument. With
  `warm_variants` (the registered op passes it during kernel warmup), the
  launcher compiles every bucket's binary for its shape without launching,
  so a batch in a bucket startup never ran does not compile while serving.

#### Algorithm

GEMV: a program stages its weight row in LDS with asynchronous `.cg` copies and
keeps one FP32 FMA partial per row of `x`; one reduction across lanes and
waves finishes the output. Every weight element is read once for all rows,
and the summation order depends only on `K`.

Split-K: `SPLIT_K` programs share each `BLOCK_M x BLOCK_N` output tile, and
each wave of a program owns one contiguous K slice. A wave loads its slice of
both operands along K into registers, issues every load before the first
`V_MFMA_F32_16X16X4_F32`, and the waves' tiles are summed. Each program stores
its partial and bumps the tile's arrival counter; the last to arrive sums the
partials in split order, scales, writes the tile and resets the counter. A
tile's programs can run on different XCDs, so partials are stored and loaded
at system scope, which bypasses the per-XCD L2. Weight loads are
non-temporal.

For the 8192-wide router over 256 experts, the split-K plan with a
256-element K chunk loads in groups of 16 lanes. Each lane reads four
adjacent FP32 values. A wave reads four rows of each operand per load.
This layout also applies when the router shares a launch with the BF16
projection. It leaves the K splits and the order of the MFMA operations
unchanged.

### gfx950 FP32 router with a decode GEMM

`gluon_fp32_router_gemv_mm_a16w16_gfx950` (`gemm/fp32/router_gemv.py`) runs
the router's split-K GEMM and an independent BF16 decode GEMM
(`gluon_mm_a16w16_medium_gfx950`) in one launch.
`gemm.fp32_router_gemv_execute_with_mm` selects it.

#### Contract

- Router operands as for the router GEMV; `mm_a` `[M, K']` and `mm_b`
  `[N', K']` contiguous BF16, `mm_out` an `[M, N']` BF16 destination.
- `N` is a multiple of 16 and `K` is a multiple of 512. The decode GEMM needs
  a measured four-wave config for `(M, N', K')`. Either `1 <= M <= 16`, or a
  larger `M` at which the router's standalone plan takes the shared launch's
  router tile.
- `mm_out` is bitwise `gemm.mm(mm_a, mm_b)`. The router always runs the
  16 x 16 split-K-by-8 tile, so its logits equal the standalone router's
  wherever that plan takes the same tile, and differ from it in the last bits
  elsewhere.
- One binary per decode GEMM M bucket; `warm_variants` compiles each of them
  at startup, as for the router GEMV.

#### Algorithm

Programs `[0, P)` are the router's split-K programs and the rest the decode
GEMM's, with its program ids offset by `P`. Neither half waits on the other.
The split-K router reads 32 KB of activations per program, where a GEMV
program reads all of them, so both weight streams finish together.

### gfx950 dense BF16 decode GEMV

`gluon_gemv_a16w16_gfx950` (`gemm/fp16/gemv.py`) computes `x @ w.T` for
decode batches, `1 <= M <= 64`, with one program per CU.

#### Contract

- `x` is `[M, K]` with unit inner stride, `w` a contiguous `[N, K]` matrix
  of `x`'s dtype (BF16 or FP16), `out` an `[M, N]` destination with unit
  inner stride; `K` is a multiple of 16 and at least 64.
- Automatic selection (`gemm.mv`, which `gemm.mm` takes for BF16 decode rows)
  uses it only for the `(N, K)` shapes and M buckets (1, 2-4, 5-16, 17-32,
  33-64) listed in `_PREFERRED_BUCKETS`, where it beat the default (Torch's
  skinny GEMM at one row, the decode GEMM or hipBLASLt above) in cold-cache
  standalone sweeps (Qwen4-35B-A3B TP1: the MTP draft layer's shared expert,
  gate|up 1024 x 2048 and down 2048 x 512, at 1-16 rows, 0.64-0.85x of
  hipBLASLt; the down's 1-4 rows tie it at the 3.7 us launch floor). Past 16
  rows only the GLM-5.3-Flash KDA output-gate up projection (2048 x 128,
  whose row-strided input no other kernel takes) lists buckets. Direct calls
  take any supported shape.
- Two rows of a shape with a measured row-CTA tile (`_ROWS_CONFIGS`) keep
  that tile.
- One binary per (shape, M bucket): M = 1, M = 2-16 (M = 2-4 and 5-16
  for other outputs wider than 32 columns a CU), M = 17-32 and M = 33-64.
  Shapes in `_ROWS_PER_PROGRAM` may take a tile height of their own for the
  row buckets 1, 2-4, 5-8 and 9-16, and then one binary per such bucket. `M`
  and `N` are runtime arguments.

#### Algorithm

A program computes `rows = cdiv(N, CUs)` consecutive outputs over full K for
every row of `x`, padded to a power-of-2 block of `BLOCK_N` rows, and for one
row at most 64 (`_MAX_ROWS_PER_PROGRAM`): a wider weight, such as a 248320-wide
LM head, launches several 64-row programs per CU, as one 970-row program per CU
spilled its weight registers and ran ten times slower. For the shapes and row
buckets in `_ROWS_PER_PROGRAM`, a measured tile height replaces it: shorter
tiles launch several programs per CU, which keeps more weight bytes in flight
on each CU and trims the power-of-2 padding (a 16480-wide projection on 256 CUs
takes 65 rows a CU, a half-masked 128-row block). Other outputs wider than 32
columns a CU at M >= 2 split into several programs a CU: 16 columns over eight
waves at M = 2-4, 32 columns above; one 64-256 column tile a CU ran up to 5x
slower than hipBLASLt there. From M = 2 results do not depend on `rows`: each
output's MFMA chain is fixed by the constexprs alone.

- M = 1 (FMA tile): waves split the rows; a lane loads 16 bytes of every
  512-element K chunk, so one load instruction reads 1 KB of a row. Lanes keep
  FP32 partial sums per chunk position and reduce once at the end. With up to
  four rows per wave, the share streams its 512-wide chunks through a ring of
  four to eight LDS buffers (at most 64 KB) filled by direct-to-LDS copies,
  one refill in flight per consumed chunk; masked lanes rely on the
  hardware's out-of-bounds zero fill. The activation row sits in LDS too, so
  the ring shrinks at long K. The register tile (two chunks in flight, up to
  128 bytes per lane each) takes the rest: more rows per wave, where it
  measured 1-8% faster, and shares that leave fewer than four ring chunks.
- M = 2-16 (MFMA tile): a 16-row batched MFMA whose batch dimension is the
  wave, so the waves split every K iteration and reduce through LDS once;
  weights load K-contiguous and reach the operand layout through LDS. K >= 8192
  uses eight waves instead of four.
- M = 17-64 (tall MFMA tile): the same tile over 32 or 64 rows. Every
  program reads all M activation rows, so a program takes 16 to 32 columns
  (never a half-empty 16-column block), and the per-wave K step shrinks to
  keep the activation tile within 128 bytes a lane (as in the FP8-weight
  GEMV) and to K over the waves for a short K (32 a wave at K = 128, where
  the 16-row tile's 64 idles two waves).
  On weight-bound shapes such as the 6416 x 4096 KDA projection, the
  activation re-reads make it slower than the decode and pipelined GEMMs on
  MI350X, so selection lists only short-K shapes.
- Weight loads are streaming (`.cg`). K loops are unrolled: a loop-carried
  register copy of a pending load waits for the load and serializes the chunks.

### gfx950 gate projection with the gated norm

`gluon_gate_gemv_gated_norm_gfx950` (`gemm/fp16/gemv.py`) computes
`rmsnorm_gated_sigmoid(x, a @ w.T, norm_w)`: a KDA output gate's
up-projection and the per-head gated RMSNorm in one launch.

#### Contract

- `x` and `out` are `[M, N]` BF16 rows with unit inner stride (`N / 128`
  heads of 128), `a` the `[M, K]` gate input with unit inner stride (a
  strided column view of the fused projection), `w` its contiguous `[N, K]`
  weight, `norm_w` the `[128]` norm weight; `2 <= M <= 16`.
- `out` is bitwise `launch_gluon_gemv_a16w16_gfx950(a, w)` followed by
  `rmsnorm_gated_sigmoid`. `gemm.mv_gate_rmsnorm_gated_sigmoid` takes it only
  where `gemm.mm` selects that GEMV for `a`: one row takes the GEMV's FMA
  tile, and past 16 rows `mm` keeps its own GEMM, so those rows keep the two
  calls.
- One binary per shape and `_config` tiling: `M` and the row strides are
  runtime arguments.

#### Algorithm

Programs take the decode GEMV's tiling (`rows = cdiv(N, CUs)` columns, which
must lie in one head) and its MFMA tile for the gate (`_mfma_tile_sums`, the
same K step and waves), rounded to BF16 as the GEMV stores it. Each program
also loads its head's rows of `x` (a few KB, shared through L2 by the head's
programs) and sums their squares in the Triton gated norm's lane order (8
values a lane, 16 lanes a head row), then scales its own columns with that
kernel's products. On MI350X, 16 cold layers of GLM-5.3-Flash's TP4 shape
(N = 2048, K = 128) in a graph take 3.1 us a layer at 6 rows and 3.3 us at
12, against 4.6-4.7 us for the GEMV and the gated norm.

### gfx950 weight-only FP8 decode GEMV

`gluon_gemv_a16w8_gfx950` (`gemm/fp16/gemv.py`) computes
`(x @ w.T) * s` with E4M3 weights and one FP32 scale per weight row.

#### Contract

- `x` is `[M, K]` BF16 or FP16 with unit inner stride and `1 <= M <= 128`;
  `w` a contiguous `[N, K]` `float8_e4m3fn` matrix with `K` a multiple of 16
  and at least 64; `s` a contiguous FP32 `[N]`; `out` `[M, N]` in `x`'s dtype
  with unit inner stride.
- Each E4M3 value upcasts exactly to `x`'s dtype, products sum in FP32, the
  row scale multiplies the sum once, and the output rounds once.
- `gemm.mv_fp8_weight` selects it up to 32 rows, where it measured faster
  than the BF16 GEMVs on 8192-hidden MLP, output-projection and LM-head
  shards (MI355X, cold weights); larger calls run as 32-row chunks, except
  that the shapes in `_A16W8_WIDE_TILES` take one launch through 128 rows
  (kernel warmup compiles each of their row buckets).
- A row tile's input and output must each span less than 2 GiB from the
  program's base for the raw-buffer instructions. If a row stride takes
  even one tile past that limit, the launcher splits the rows across
  launches with fresh base pointers and keeps the same MFMA tile.
- `gemm.mm` also selects it, as `gluon_mm_fp8_channel_gemv_gfx950`, for the
  16-bit rows of an online-quantized per-channel FP8 call
  (`mm(x, w.t(), B_scales=s, quant="fp8")`, a W8A8 linear's decode rows) at
  the weight shapes and rows of `_A16W8_PREFERRED_MAX_M`, where it measured
  faster than the token quantizer plus the FP8 GEMM it stands in for. It has
  the `a16_activations` feature: `mm` hands it the rows unquantized, so the
  result is the weight-only product above (no activation rounding) and the
  quantizer launch is skipped. Kernel warmup compiles every row bucket it
  takes (`warm_gluon_gemv_a16w8_gfx950`).
- One binary per (shape, row bucket 16 / 32 / 64 / 128; with measured tiles
  1 / 2-4 / 5-8 / 9-16 / 17-32, and 33-64 / 65-128 with wide tiles); `M` is
  a runtime argument, and a row's bits do not depend on the other rows of
  its bucket.

#### Algorithm

The dense GEMV's MFMA tile with 16-byte weight loads of 16 E4M3 values. By
default `BLOCK_M` covers every row, so each weight byte is read once; the K
step shrinks with `BLOCK_M` to keep the activation tile within 32 VGPRs a
buffer. At most 32 outputs per program, so wide outputs (a vocabulary shard)
launch several programs per CU; from 256 outputs per CU (a whole-vocabulary
head) 64 per program, which halves the activation rows every program
re-reads from L2 (2-17% faster at 1-32 rows on the 248320 x 2560 Qwen3.8
head, MI350X; 1-8 rows stream the E4M3 weight at about 5 TB/s). Weights
pass through LDS in E4M3 and upcast (`v_cvt_scalef32_pk_bf16_fp8`) in the
MFMA operand layout.

Weight shapes with measured tiles (`_A16W8_TILES`: the Qwen3.8-Flash-Next
TP1 FP8 projections on MI355X, the Qwen3.8-27B DFlash2 draft's on MI350X)
take a 128-wide K step (256 at 1-4 rows of the 6144-deep output projection)
and 16-64 columns a program, 1-4 programs a CU; at decode rows these tiles
beat the generic rule and the BF16 GEMVs of the same shapes.

For the Qwen3.8-27B DFlash2 TP1 projections, the gate/up tile covers
every row through 128. For down and attention output at 65-128 rows,
only 160 column tiles of 32 outputs would be available. Instead, adjacent
programs take 32-row slices of the same columns in one grid, giving the
device more workgroups while keeping weight reuse local. At 128 rows,
cold-weight BF16-activation graph replay on MI350X took 64/67/45 us for
gate/up, down and output, versus 123/93/67 us with four 32-row launches
each. A BF16 GEMM of the same shapes took 51/36/26 us: past 32 rows these
FP8 weights save memory, not time.

### gfx950 skinny FP8 projection

`gluon_mm_fp8_skinny_gfx950` (`gfx950/gemm/fp8/skinny.py`) multiplies a few
FP8 rows by an FP8 weight whose read dominates the launch: `gemm.mm` selects
it for an FP8 call with row and channel scales at the measured weight
shape and 17-128 rows. It quantizes nothing; callers decide which rows are
FP8.

#### Contract

- `A`: `[M, K]` FP8 E4M3 codes with unit inner stride; `A_scales`: FP32, one
  per row. `B`: contiguous `[N, K]` FP8 E4M3 codes; `B_scales`: FP32, one per
  output channel. Returns BF16 `(A * A_scales) @ (B * B_scales).T`.
- Codes and scales follow one per-row definition
  (`tokenspeed_kernel/ops/quantization/_triton_fp8_rows.py`): scale
  `max(amax / 448, 1e-12)` and codes `x / scale` rounded once to nearest even,
  both by IEEE FP32 division. The token quantizer, the weight conversion
  (`prepare_fp8_channel_weight`) and the layer boundary's FP8 copy share it.
- Configs exist for `[4608, 8192]`, `[2560, 6144]` and `[640, 2560]` at
  17-128 rows; they are the problem filter. Within its measured rows an
  online-quantized call takes the FP8-weight GEMV instead (it ranks above).
  It offers the `weight_streaming` feature. Offset, strided or unaligned
  operands decline it through the traits. One split count per
  weight shape, so a row's bits do not depend on `M` or on the other rows;
  results are deterministic.

#### Algorithm

- A program owns one 64-column weight slab of one K slice (`SPLIT_K` 2 for
  `[4608, 8192]` and `[640, 2560]`, 6 for `[2560, 6144]`, whose 40 column
  tiles would otherwise fill a sixth of the CUs) and streams it once from
  HBM through
  a three-buffer LDS ring of direct-to-LDS loads, two 256-byte K tiles ahead.
  It multiplies all rows of its row tile by the unscaled
  `v_mfma_f32_32x32x64_f8f6f4` (zero scale operands to the scaled MFMA
  intrinsic select it; a test checks the ISA).
- Row tiles: 64 rows on 4 waves (a 2 x 2 grid of 32 x 32 MFMA tiles) and 128
  rows on 8 waves (4 x 2), one output tile a wave. Three K tiles of A and B
  take 144 KB of LDS at 128 rows, 96 KB at 64 (checked at import). With
  128-144 programs on 256 CUs the launch is bound by the loads in flight: at
  128 rows each iteration issues tile t + 2 before it reads tile t and waits
  for tile t + 1 at its end; at 64 rows the wait comes first, the faster
  order at that tile.
- Each split stores an FP32 partial; a second launch sums them in split order
  and only then applies `A_scales[row] * B_scales[column]`.
- The A tile's load layout lists its row lane bases in the order of the
  padded LDS layout's row bases, so each wave writes contiguous padded runs.
  Direct-to-LDS loads refuse other orders. B tiles are swizzled `[N, K]`, so
  the transposed reads spread over the LDS banks while each row's 16-byte
  runs stay whole for the direct-to-LDS loads.

### gfx950 MXFP8 projection

The gfx950 package provides a prefill-oriented MXFP8 GEMM for DeepSeek V4.1
dense projections. Automatic selection uses it above 256 rows, and from 64
rows for weights of at least 2**26 elements (V4.1 25600x6144 and 5120x15360),
where streaming the weight once per row tile no longer pays off; other row
counts belong to the weight-bandwidth-bound decode kernel below.

#### Contract

- The operation computes `A @ B.T` from K-contiguous E4M3 matrices shaped
  `[M, K]` and `[N, K]`; padded row strides are accepted.
- Scales are strided uint8 E8M0 matrices shaped `[M, K/32]` and `[N, K/32]`
  with an explicit `[1, 32]` scale block.
- Output is BF16 or FP16. A caller-owned output may have a padded row stride,
  but its inner stride must be one.
- `M` is arbitrary and a runtime argument. `N` must be divisible by 16, and
  `K > 256` divisible by 32.

#### Algorithm

One workgroup computes a `256 x 256 x 128` tile with eight wave64s. Four
`128 x 128` accumulator quadrants use native `32 x 32 x 64` E4M3 scaled MFMA.
Two K tiles are software-pipelined at a time, and phase-shifted MFMA and memory
stages implement the eight-wave warp-pipeline schedule. XCD-aware grouped tile
ordering spreads adjacent output tiles across the eight XCDs.

E4M3 values use vectorized asynchronous global-to-LDS copies into separate,
padded double buffers for A and B. Canonical row-major A scales use dword
asynchronous copies. Each B-scale copy combines both N quadrants and two K
steps in one LDS tile, then splits the four MFMA fragments in registers. Two
waves per EU avoid spills from the longer-lived fragments. Output uses
vectorized buffer stores.

Ragged shapes keep the hot loop free of masks:

- The last M or N tile is shifted back to end at the last row or column. It
  overlaps its neighbor, and both write identical values. Only `M` or `N`
  below one tile (a two-valued compile-time class) clamps load rows and
  masks the store.
- A K that is not a multiple of 256 starts the K walk below zero, so only the
  two prologue tiles are masked; their values zero-fill. Scale rows of such a
  K are not dword aligned. When the rounded walk is at most eight K tiles, the
  kernel stages all of its scales in LDS once (2^0 outside K). Longer walks and
  other unaligned scale strides load scale fragments directly.

Launches that leave most CUs idle with a long K walk (medium `M` with small
`N`) split K across workgroups. Each split writes FP32 partials, and
`gluon_mm_mxfp8_reduce_gfx950` sums them in split order. A measured cost model
picks the count and splits only within one wave of workgroups. The count is a
runtime argument.

#### FP32 block scales

Canonical block-scaled E4M3 GEMM computes `A @ B.T` from values shaped
`[M, K]` and `[N, K]`. With explicit block size `[128, 128]`, FP32 activation
scales have shape `[M, ceil(K/128)]`: one scale per activation row and
128-element reduction block. FP32 weight scales have shape
`[ceil(N/128), ceil(K/128)]`: one scale shared by each 128-by-128 weight block.
The values retain their canonical matrix layout; the scales are separate
FP32 tensors and need not be powers of two.

gfx950's scaled matrix instructions (MFMA) accept E8M0 scale operands, not
arbitrary FP32 scales. FP32 block scales therefore require separate scaling
of the unscaled block products; this is distinct from FP32 accumulation,
which MFMA supports. Rounding the scales to E8M0 would change the numerical
contract. Each block product receives its activation scale and then its
weight scale before accumulation. This order avoids requiring a product of
scales that could overflow or underflow even when the scaled block result
is representable. Two paths are exceptions: the moderate-M block-scale
kernel below, and this kernel's 256x256 tiles when each 128-column half of
the tile shares one weight scale (`N` a multiple of 128). They multiply each
block product by the precomputed product of the two scales, which measured
faster. The results differ only when `a_scale * b_scale` leaves the FP32
normal range, which needs an activation group maximum times a weight block
maximum above ~10^43 or below ~10^-33 (the token-group quantizer floors
activation scales at 1e-10/448), and by at most one FP32 rounding per term
otherwise. Smaller tiles keep the order above.

#### FP32 block scales at large M

The FP32 configuration (tile, waves, K splits) comes from a shape-derived
policy with measured overrides for the GLM-5.3 attention projections
(`_FP32_TUNED_CONFIGS`, inclusive row ranges per `(N, K)`). With `N` a
multiple of 128, every 128- and 256-column tile, including the shifted last
one, starts on a weight-scale block, so each column half uses one scalar
weight scale per K group from a table staged in LDS once (K up to 8192)
instead of per-column scale loads, which measured faster for 128x128 tiles
(the 64x64 four-wave pipeline has no such path).

A 256x256 launch whose last wave of workgroups is mostly idle still costs
about one full tile time for that wave. When the rows past the last whole
wave need at most half a wave of tiles and the single launch would need that
extra wave, the launcher runs the whole-wave rows as one 256x256 launch and
dispatches the remaining rows separately through the same selection (often a
moderate-M or split-K launch); see `_fp32_full_wave_rows`.

With 16-byte aligned value rows, the 256x256 tile warp-pipelines its K loop:
while one wave of a SIMD runs a quadrant's MFMAs and scale FMAs, the other
reads its next operand from LDS and issues the next copy. Both waves must fit
in 256 VGPRs, so each K tile visits its quadrants in the snake order tl, tr,
br, bl, where consecutive quadrants share an operand, and reads B-left from
LDS a second time for bl instead of keeping it through tr and br. That leaves
48 operand VGPRs live between stages instead of 64. In the plain tl, tr, bl,
br order the loop spills; without warp pipelining every stage waits on its
own LDS reads. Smaller tiles, and unaligned rows (copied through registers,
which spill either way), keep the plain order without warp pipelining, which
measured faster for them. The 128x128 tile fences instruction scheduling
between stages, which keeps each stage's MFMAs between its own barriers; the
64x64 tile measured fastest without the fences.

At full waves the 256x256 tiles are bound by the eight-wave schedule rather
than by one unit: the MFMA pipe is far from saturated, LDS bank conflicts
stall the waves, and the waves spend much of their lifetime waiting on
dependencies.

### gfx950 per-token x per-channel FP8 projection

`gluon_mm_fp8_channel_gfx950` (`launch_gluon_mm_fp8_channel_gfx950` in
`gemm/mxfp8/mm.py`) is the prefill GEMM of a W8A8 linear with per-channel FP8
weights: `(A * a_s) @ (B * b_s).T` with E4M3 codes, one FP32 scale per
activation row (the token quantizer's) and per weight output channel.

#### Contract

- `A`: K-contiguous `[M, K]` E4M3 codes and `M` contiguous FP32 scales; `B`:
  K-contiguous `[N, K]` E4M3 codes and `N` contiguous FP32 scales. Output
  BF16 or FP16 with a unit inner stride.
- `M >= 256` (a runtime argument), `N` divisible by 16, `K > 256` divisible
  by 32, as for the MXFP8 GEMM.
- Both scales multiply the FP32 accumulator once, the token scale first,
  then the output rounds once; split-K partials are scaled before the reduce
  adds them. Small integer codes with power-of-two scales are bit exact.
- `gemm.mm` selects it for an FP8 call with row and channel scales (the
  online-quantized calls of `mm(quant="fp8")` included) at the weight shapes
  and row counts of `FP8_CHANNEL_PREFERRED_MIN_M`, where it measured faster
  than the Triton row-wise GEMM.

#### Algorithm

It is the MXFP8 GEMM's native-scale walk (below) with `CHANNEL_SCALES`: the K
loop passes constant zero scale operands, so the compiler emits the unscaled
`v_mfma_f32_32x32x64_f8f6f4` and no scale is loaded or staged, and the
epilogue loads the 256 row and 256 column scales of its tile once.

### gfx950 MXFP8 decode projection

The gfx950 package provides the weight-bandwidth-bound MXFP8 projection used
for DeepSeek V4.1 decode (up to 256 rows, or 512 for shapes with a measured
512-row configuration); larger row counts, and 64 or more rows on weights of
at least 2**26 elements, use the prefill kernel above. The
prefill kernel needs `K > 256`. For `128 <= K <= 256`, decode covers every
supported row count. At more than 64 rows, `K = 32, 64, 96` falls below the
decode kernel's K bound. This case selects portable Triton with contiguous
A and B values. Non-contiguous values select the Torch reference.

#### Contract

- The operation computes `A @ B.T` from E4M3 matrices shaped `[M, K]` and
  `[N, K]` with `N >= 16` and `K >= 128` divisible by 32. A short reduction
  with `N < 16` and more than 64 rows selects portable Triton with contiguous
  A and B values. Non-contiguous values select the Torch reference. The row
  limit is 256 for `K > 256`, or 512 for shapes with a 512-row configuration.
  Each tile uses a 64-bit base and 32-bit byte offsets within the tile.
  Values require unit inner stride and 16-byte alignment of pointers and row
  strides.
- Scales are uint8 UE8M0 matrices shaped `[M, K/32]` and `[N, K/32]` with
  unit inner stride and an explicit `[1, 32]` scale block.
- Output is BF16 or FP16. A caller-owned output may have a padded row stride,
  but its inner stride must be one.
- The launcher requires a split-K partials allocator. Serving uses cached
  per-stream scratch. Weight-load MXFP8 warmup uses temporary scratch.
- The scaled FP8 MFMA forms the products and applies the scales; results
  accumulate in FP32, with the MFMA's internal summation precision (the
  prefill kernel above uses the same instruction).
- `M` is a runtime argument and is not specialized. The tile configuration
  comes from the smallest M bucket (16, 32, 64, 128, 256, 512) covering `M`,
  and the 512 bucket past it: measured per bucket for the V4.1 TP4 projection
  shapes, a heuristic otherwise. `K` is a compile-time model constant.

The same decode machinery also accepts the canonical FP32 block-scale
contract described above, including partial final K128 groups. This form
requires BF16 output and applies each activation scale before its weight
scale to an unscaled FP8 K128 matrix partial; it does not convert coefficients
to E8M0 or apply them inside the MFMA as the native path does. FP32 scales
accept strided layouts within the tile offset limit. Values require unit
inner stride. Unaligned rows use
ordinary loads into the same shared-memory ring instead of direct-to-LDS
copies. Neither form rearranges weights or creates a persistent weight copy.
Public FP32 selection prefers the block-scale decode projection below where
it is measured faster; otherwise it uses this decode kernel for short and
moderate reductions, and longer reductions retain the existing GEMM selection.
This selection policy does not restrict the raw decoder's supported shapes
or change native E8M0 selection.

#### Algorithm

Each program owns a `BLOCK_M x BLOCK_N` output tile and one K slice, so the
weight is streamed from HBM once while the small activation stays in L2.
Small N tiles and an optional split-K fill the 256 CUs. The K loop keeps a
`NUM_BUFFERS`-deep LDS ring in flight with direct-to-LDS 16-byte copies. Only
the ring's fill and drain are unrolled; the steady state is a runtime loop,
so code size and compile time do not grow with `K`. Each stage advances the
scalar base pointers, leaving the per-lane copy offsets loop invariant. The
copies' distributed layout follows the conflict-free padded LDS layout so
each warp writes one contiguous KiB. Each K tile's scales are loaded into
registers just before its values, as one `[rows, BLOCK_K / 32]` tile per
operand in the scaled MFMA's scale layout, so the in-order wait for the
values also covers the scales. With a K tail, scale loads past `K` are
masked to code 127 (1.0) against the zero-filled values, so bytes past a
scale row are never read.

The math runs one `16 x 16 x 128` scaled FP8 MFMA
(`v_mfma_scale_f32_16x16x128_f8f6f4`) per 128 values of K, reading the E4M3
operands from LDS and applying the four row and column E8M0 scales of the
128 values in hardware. The operand layout uses `k_width` 16, so each lane's
K values stay inside the 32-value groups its scale bytes cover.

Activation rows past `M` are masked (no traffic), weight rows past `N` are
clamped, a K tail is zero-filled, and stores are masked. Split-K uses the
dense BF16 decode protocol above: write-through FP32 partials, a relaxed
arrival counter, and a reduction in split order by the last arrival, so
results are deterministic and the launch is HIP-graph safe. An XCD remap
keeps the M tiles that share a weight tile on one XCD's L2.

### gfx950 FP8 block-scale decode projection

`gluon_mm_fp8_blockscale_decode_gfx950` serves the canonical FP32 block-scale
contract (DeepSeek block FP8: E4M3 weights with one FP32 scale per 128x128
block, activations with one FP32 scale per row and 128-column group) for
decode batches, such as the GLM-5.3 attention projections; it supports up to
512 rows, but the moderate-M kernel below is selected from 32 or 64 rows on
the measured shapes. It can take the activations as BF16 and quantize them
itself, which removes the standalone quantization launch ahead of every such
projection.

#### Contract

- The operation computes BF16 `A @ B.T` for an E4M3 weight `[N, K]` with FP32
  scales `[ceil(N/128), K/128]` and `1 <= M <= 512` activation rows, `K` a
  multiple of 128, `N * K < 2**31`, and one row tile's activation rows over
  one K slice fitting the 144 KiB LDS staging budget.
- `A` is E4M3 `[M, K]` with FP32 scales `[M, K/128]`, or BF16 `[M, K]`
  without scales. BF16 rows are quantized per 128-column group exactly as the
  standalone token-group quantizer's reciprocal form does (scale
  `max(amax, 1e-10) / 448`, codes `clamp(x * (1 / scale))`); the quantizer's
  division form, which it uses below 8192 groups, can differ by one code step
  in rare elements.
- Values need unit inner stride and 16-byte aligned rows; scale strides are
  unrestricted. Output is BF16 with unit inner stride and any row stride.
- `M` is a runtime argument and is not specialized. The configuration comes
  from the smallest M bucket (4, 8, ..., 512) covering `M`: measured per
  bucket for the GLM-5.3 projection shapes, a heuristic up to 64 rows
  otherwise; the measured table also records which buckets quantize BF16 rows
  in the kernel and which ones are faster on the other FP32 kernels. `K` is a
  compile-time model constant; the split-K count is a per-bucket constant.
- Split-K launches need zeroed int32 arrival counters
  (`gluon_mm_fp8_blockscale_decode_num_counters_gfx950`) and leave them
  zeroed (`splitk.py` protocol), so they are HIP-graph safe.
- One binary per M bucket and activation form. Short extends, mixed batches
  and draft steps reach buckets startup does not, so under kernel warmup the
  block-scale dispatch compiles every bucket a weight takes
  (`warm_gluon_mm_fp8_blockscale_decode_gfx950`).
- Through `mm(quant="mxfp8", block_size=[128, 128])`, the registered
  `gluon_mm_fp8_blockscale_gfx950` declares the `a16_activations` feature
  (as the per-channel FP8 GEMV does): `mm` passes BF16 activations through
  unquantized, and the kernel wrapper quantizes them first only for shapes
  where that measured faster.
  `mm_activation_scale_layout` reports `"online"` for it, so block-FP8 linear
  layers pass their BF16 input straight through. A producer that already
  wrote E4M3 rows with K-major FP32 group scales (the GLM attention's input
  norm, q-latent norm and value projection, see the runtime's
  `takes_group_fp8_rows`) hands those instead; measured no slower than the
  in-kernel quantization at any row count.
- A third form takes BF16 `[gate | up]` rows `[M, 2K]` and applies SwiGLU
  before quantizing them: FP32 `gate * sigmoid(gate) * up` (gate at most the
  limit and up within it when a limit is given) rounded to BF16, the bits of
  the Triton `silu_and_mul`, then the BF16 form's quantization. It serves
  where the kernel quantizes `M` BF16 rows of `K` columns
  (`supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950`), through
  `swiglu_mm_fp8_blockscale` (registered
  `gluon_swiglu_mm_fp8_blockscale_decode_gfx950`), which block-FP8 linear
  layers behind a `SiluAndMul` use to drop the activation launch. The limit
  is a compile-time constant of the binary; under kernel warmup the
  registered op compiles every bucket the weight takes
  (`warm_gluon_swiglu_mm_fp8_blockscale_decode_gfx950`).
- Split-K FP32 partials are per-stream scratch cached across launches
  (`tokenspeed_kernel_amd._scratch.stream_scratch`), allocated inside the
  region the runtime registers with `tokenspeed_kernel.workspace`
  (`set_zeroed_state_region`, forwarded by `add_state_region_setter`), so a
  memory release leaves no ordinary allocator segment behind; captured
  launches take theirs from the graph's pool. The general FP32-scale path's
  `[splits, M, N]` partials, whose size follows M, use one per-stream buffer
  that grows to the largest launch (`growing_stream_scratch`).

#### Algorithm

A workgroup owns 16 to 128 output columns of one row tile and one K slice
(all of K unless split). Its waves split the slice and the columns: in step
`i` the waves of K slice `w` take the 128-column K tile `i * WAVES + w`, each
for its own 16-32 columns, so a workgroup reads several adjacent tiles of
each weight row per step and its column waves share the staged activations.
Weight tiles load from global memory straight into the scaled MFMA operand
registers (32 bytes of one row a lane), a configurable number of steps ahead
of their use, so no LDS round trip or barrier sits on the weight
path; decode projections are weight-latency bound and the 16-column tiles put
a workgroup on (nearly) every CU.

A prologue stages the activation rows in LDS once per workgroup. Their loads
are issued before the first weight steps, so the in-order load counter lets
the prologue run while the weight is in flight. BF16 rows are quantized on
the way: each lane holds 8 values of one row (and for SwiGLU rows the 8 up
values `K` columns later, combined first), a 16-lane reduction gives the
group maximum, and only the row bucket's rows are processed. E4M3 rows and
their scales are copied with 16-byte loads.

Each K tile is one `v_mfma_scale_f32_16x16x128_f8f6f4` (unit scales) per
16x16 output tile. Its FP32 partial is multiplied by the row's activation
scale and then by the weight block scale before joining the wave's
accumulator, in the same order as the other FP32 kernels. A batched MFMA
layout with the waves on the batch axis keeps the waves' partial sums apart,
and one cross-wave sum in a fixed order produces the output: results are
deterministic and do not depend on the other rows of the launch. Larger
batches split K across workgroups so the staged rows fit LDS and every CU has
work: each split writes its FP32 partial through to memory and bumps the
tile's counter, and the last arrival sums the partials in split order and
writes BF16 (no second launch).

### gfx950 FP8 block-scale moderate-M projection

`gluon_mm_fp8_blockscale_midm_gfx950` serves the same FP32 block-scale
contract with E4M3 activations from 32 up to 1024, 1536 or 2048 rows
(speculative verify and chunked-prefill batches of the GLM-5.3 attention
projections), where the decode kernel's direct weight loads and once-staged
activation rows stop paying off and the large-M kernel's 128- and 256-row
tiles leave too few workgroups. (Fused q_a/kv_a stops at 1536 rows, the last
row count whose 128x128 tiles fit one wave of workgroups.)

#### Contract

- The operation computes BF16 `A @ B.T` for E4M3 `A [M, K]` with FP32 scales
  `[M, K/128]` and an E4M3 weight `[N, K]` with FP32 scales
  `[ceil(N/128), K/128]`, `1 <= M <= 2048`, `K >= 256` a multiple of 128.
- Values need unit inner stride and 16-byte aligned rows, and A and B must
  each span less than 2 GiB from their base pointers (load offsets are
  32-bit, checked on the host); scale strides are unrestricted. Output is
  BF16 with unit inner stride and any row stride.
- `M` is a runtime argument and is not specialized. The configuration comes
  from the smallest M bucket (32, 64, ..., 1024, 1536, 2048) covering `M`:
  measured
  per bucket for the GLM-5.3 projection shapes (only those are selected by
  `mm`), a 64- or 128-row default otherwise. `K` is a compile-time model
  constant; the split-K count is a per-bucket constant.
- Split-K launches need zeroed int32 arrival counters
  (`gluon_mm_fp8_blockscale_midm_num_counters_gfx950`) and leave them zeroed
  (`splitk.py` protocol), so they are HIP-graph safe.

#### Algorithm

A workgroup owns one `BLOCK_M x BLOCK_N` output tile (32-128 rows, 32-128
columns inside one 128-row weight-scale block) and one K slice; its waves
split the tile. Both operands of each 128-deep K step go through a ring of
LDS slots with direct-to-LDS loads, `STAGES - 1` steps ahead. The copy layout
puts eight lanes on one 128-byte row: the vector L1 does one tag lookup per
64 bytes, so these loads cost 16 lookups per KiB, whereas a load straight
into the MFMA operand layout (one row per lane, as the decode kernel does
for weights) costs 64, which limits a CU's load rate; FP32 per-row scale loads
cost one lookup per lane as well. The combined scale factors of the whole
K slice are therefore computed once from row-contiguous loads into an LDS
table that each step reads, while the next step's operands are read from
LDS into registers during the current step's MFMAs. One barrier per step
publishes the step's copy and frees the slot the next copy overwrites.

Each step is one `v_mfma_scale_f32_16x16x128_f8f6f4` (unit scales) per 16x16
output tile; its FP32 partial is multiplied by the row's combined factor
`a_scale * b_scale` and added to the accumulator, one FMA per output (see
"FP32 block scales" above for how this differs from scaling twice). Rows past
`M` are not copied (an output row depends only on its own A row; the store
drops those rows), weight rows past `N` are clamped, and
stores are masked. Split-K writes FP32 partials through to memory and the
last arrival sums them in split order, keeping its own partial in registers
(deterministic, no second launch). Program ids are renumbered so the row
tiles that read one weight tile run on one XCD and share its L2.

At these sizes the kernel is bound by the memory pipeline rather than the
FP32 scaling: replacing the per-group scaling with chained accumulation
(as per-channel or E8M0 scales would allow) measured only slightly faster
with the selected tiles; at 1024 rows it would speed up 256-row tiles enough
for them to pay off.

### gfx950 dense MXFP4 linear (dynamic MXFP4 activations)

`gluon_mxfp4_linear_gfx950` and `gluon_mxfp4_swiglu_linear_gfx950` run the
dense layers (for example MoE shared experts) of MXFP4 checkpoints whose
activations are quantized to MXFP4 at runtime, from decode to prefill batch
sizes.

#### Contract

- `mxfp4_linear` computes `mxfp4(x) @ W.T` from a BF16 `x [M, K]` with unit
  inner stride and a packed E2M1 weight `[N, K/2]` (low nibble first) with
  uint8 UE8M0 scales `[N, K/32]` (unit inner stride). `N % 16 == 0`,
  `K % 64 == 0`, `N * K < 2**31`. Output is BF16 `[M, N]`; a caller-owned
  output may have a padded row stride.
- `mxfp4_swiglu_linear` takes a weight that stacks the gate rows `[0, N/2)`
  over the up rows `[N/2, N)` (`N % 32 == 0`) and returns BF16 `[M, N/2]`
  `silu(gate) * up`.
- The weight is stored in 16x16 MFMA-tile order (`preshuffle_mxfp4_weight`,
  the same order as the MoE `(16, 16)` tiles), prepared once at load by
  `prepare_mxfp4_linear`; the registry trait `weight_layout` keeps the
  prepared layout and the selected kernel consistent.
- Numerics match quantize-then-GEMM bit for bit up to FP32 summation order:
  each 32-value group of `x` gets the `mxfp4_quantize` scale (amax rounded up
  at the third mantissa bit, minus two exponents, clamped to `[0, 254]`) and
  round-to-nearest-even E2M1 values. The SwiGLU epilogue rounds gate and up
  to BF16, computes `gate * (1 / (1 + exp(-gate))) * up` in FP32 (the
  `silu_and_mul` order) and rounds to BF16; the down projection quantizes
  that output on load, as the unfused path did.
- `M` is a runtime argument and is not specialized. The tile configuration
  comes from the smallest M bucket covering `M`: measured per bucket for
  tuned `(N, K)` shapes, a heuristic otherwise. `N`, `K` and the weight-scale
  row stride are compile-time model constants.

#### Algorithm

Each program owns a `BLOCK_M x BLOCK_N` output tile and one K slice. A SwiGLU
tile holds `BLOCK_N / 2` gate columns and the matching up columns, so the
epilogue pairs them in registers; a ragged last tile clamps its weight rows
and masks its stores. Program ids put the N tile fastest, so the programs
that read the same activation rows are adjacent and share an XCD's L2 after
the XCD remap.

The K loop double-buffers in registers: the next tile's loads are issued
before the current tile is consumed, and the loop body handles two tiles so
the buffers swap roles instead of being copied. Activations load coalesced,
eight BF16 values per lane with consecutive lanes on consecutive 16-byte
runs and rows spread over all warps, so no warp repeats another's
quantization work. A group's amax is a packed 16-bit integer max of the
sign-cleared BF16 bits across the four lanes holding it (`v_pk_max_u16`,
two DPP steps), and `v_cvt_scalef32_pk_fp4_bf16` divides by the scale,
rounds and packs. The packed tile and its scales then move through LDS into
the scaled-MFMA operand layouts. The preshuffled weight feeds the B operand
directly from global memory, one contiguous KiB per warp load.
`v_mfma_scale_f32_16x16x128_f8f6f4` accumulates in FP32.

Activation rows past `M` are clamped to the last row instead of masked (the
epilogue drops them), and a K tail zero-fills both operands. Small batches
split K with the MXFP8 decode protocol (write-through FP32 partials, a
relaxed arrival counter, reduction in split order by the last arrival), so
results are deterministic and the launch is HIP-graph safe.

### gfx1250 MXFP8 decode projection

The gfx1250 package provides decode-oriented MXFP8 projections for DeepSeek V4
and V4.1, with portable fallback outside the tuned domain.

#### Contract

- The operation computes `A @ B.T` from K-contiguous E4M3 matrices shaped
  `[M, K]` and `[N, K]`, with `N` divisible by 16.
- DeepSeek V4.1 uses row-major uint8 UE8M0 scales shaped `[M, K/32]` and
  `[N, K/32]`, with `1 <= M <= 16` and `K >= 256` divisible by 32.
- DeepSeek V4 uses row-major FP32 activation scales `[M, K/128]` and canonical
  weight scales `[N/128, K/128]`, with `1 <= M <= 64` and `N` and `K`
  divisible by 128. The row count is a runtime argument; a full 16- or
  64-row tile compiles without row masks, so all batch sizes share two
  binaries per projection shape and route.
- Output is BF16. A caller-owned output may have a padded row stride, but all
  input, scale, and output inner strides must be one.

#### Algorithm

The direct path assigns one wave32 to an output tile of up to `16 x 16`.
Native TDM stages values, and for V4.1 scales, into padded triple-buffered LDS.
V4.1 uses scaled WMMA directly; V4 applies one FP32 scale pair to each
128-wide raw-WMMA partial before accumulation. V4 batches of 17 to 64 rows
run as one 64-row tile of four waves, so each weight tile streams once for
the whole batch.

Measured long-K shapes use the same producers in split-K mode and a separate
FP32-to-BF16 reduction. One V4 Pro route combines adjacent output tiles in a
two-wave workgroup and uses fused A/B TDM loads. Other shapes remain on the
one-wave direct path when extra partitions or fusion do not pay for their
overhead. The kernel docstrings record the exact tiling, pipeline, and routing
decisions.

### gfx1250 dense BF16 decode projection

The gfx1250 package provides a small-M dense BF16 WMMA projection for K3
decode and EAGLE3 verify, including the KDA QKVFAB, MLA QKV+gate, and latent
up-projection add3 shapes.

#### Contract

- The operation computes `A @ B.T` from contiguous BF16 matrices shaped
  `[M, K]` and `[N, K]`, with `1 <= M <= 64`, `K` divisible by 128, and `N`
  divisible by 16; from 17 rows `N` must be at most 8192. A and B must be on
  the same GPU.
- Output is BF16. A caller-owned output must be on that device, with a unit
  inner stride and a row stride of at least `N`.
- The fixed K3 shapes accept any `M` from 1 to 64 with `K = 7168`: KDA QKVFAB
  has `N = 6288` and MLA QKV+gate has `N = 3648`.
- The add3 variant computes `bf16(A @ B.T) + X + Y` for `K = 3584` and
  `N = 7168`. `X` and `Y` are BF16 `[M, 7168]` with a unit inner stride. The
  projection rounds to BF16 before each BF16 addition, matching `torch.mm`
  followed by two adds, and always runs without split-K.
- Callers must supply `split_k`; `None` selects the largest of 8, 4, or 2
  that divides the K tiles, leaves each split at least eight K tiles and one
  full TDM pipeline, and keeps `N`-tile count times the split within 256 CUs.
  Otherwise the launch is direct. An explicit `split_k` must be one of 1, 2,
  4, or 8 and divide the K tiles. A split greater than 1 must also leave each
  split at least one full TDM pipeline.

The K3 shared-down facade preserves a caller-owned row-strided output. Its
`auto` selector uses this kernel only for eligible GPU BF16 contiguous inputs;
otherwise Torch writes the same destination. Forced `torch` never dispatches
WMMA. Selectors requiring contiguous output reject a row-strided destination,
and unknown selectors always raise.

#### Algorithm

Every accepted `M` fits one row tile, so B streams once. From 17 rows, a
four-warp `64 x 32` tile covers all of M; rows past M load as zero and are not
stored. Through 8192 columns that tile gives each of the 256 CUs one
32-column block; wider outputs would need a second round, so they stay on
rocBLAS. QKVFAB's 6288 columns leave a masked 16-column tail in the last tile.
QKVFAB, QKV+gate, and add3 run the 64-row tile without split-K.

Up to 16 rows, general dense projections with more than 128 128-column tiles
(vocabulary shards such as LM heads) use an eight-warp `16 x 128` tile with
128-wide K tiles. Others use a two-warp `16 x 32` tile when `N` is divisible
by 32 and has at least 192 such tiles; other accepted `N` uses one warp and a
`16 x 16` tile. KDA QKVFAB and MLA QKV+gate use the
one-warp tile, and add3 uses the two-warp tile. All use 256-wide K tiles when
K is divisible by 256, falling back to 128-wide tiles otherwise. The add3
epilogue loads `X` and `Y` for the stored tile.

The weight stream is latency bound per program: the TDM buffers ahead of the
WMMAs set the bytes in flight. K3 projections request eight buffers and the
BF16 GEMM below requests its per-tile counts. Every launch, the BF16 GEMM's
included, caps the request by the K tiles per split and by LDS: a grid past
256 CUs keeps two programs resident on a CU, and they share its 320 KB.

One K loop serves every tile and K length. It keeps up to `buffers - 1` A/B
TDM pairs in flight, waits only for the next tile, and reads that tile from
LDS while the current tile's WMMAs run. Each tile's two K halves accumulate
separately and are summed after the loop, so the WMMAs do not form one long
dependent chain.

Both paths accumulate in FP32 and round to BF16 once. Direct launches store
that conversion from the producer. Split-K launches write one FP32 partial
matrix per K partition, then a separate reduction sums those partials in FP32
and stores BF16. The live row count and split-buffer stride are runtime
arguments that do not specialize the producer or reduction, so warming a
projection covers other batch sizes with the same model dimensions.

### gfx1250 BF16 GEMM

`gluon_mm_a16w16_gfx1250` is a general BF16 GEMM with FP32 or BF16 output. It
backs the DeepSeek V4.1 FP32 projection (`gluon_dsv4_linear_fp32_gfx1250`),
including the DSpark drafter's base logits over the LM head's vocabulary shard.
`gluon_grouped_mm_a16w16_gfx1250` runs the one- or two-group `wo_a`
projections up to 2048 rows (`gluon_grouped_bf16_projection_gfx1250`) and can
quantize the result for `wo_b` (`gluon_grouped_bf16_projection_fp8_gfx1250`).

#### Contract

- The operation computes `A @ B.T` from BF16 `A` `[M, K]` with a unit column
  stride and contiguous BF16 `B` `[N, K]`, with `M >= 1`, `N` divisible by 16,
  and `K` divisible by 128.
- Output is FP32 or BF16, chosen explicitly. A caller-owned output needs a unit
  column stride.
- The grouped form takes `A` `[M, G, K]` with a unit inner stride and
  contiguous `B` `[G, N, K]`, and returns contiguous BF16 `[M, G, N]`. With
  quantization (`N` divisible by 32) it returns E4M3 codes `[M, G * N]` and
  uint8 UE8M0 scales `[M, G * N / 32]`, bit-identical to quantizing the BF16
  result of the same K split with `gluon_quantize_fp8_group32_ue8m0_gfx1250`.
  Up to 32 rows that split differs from the unquantized form's, so a sum can
  round to an adjacent BF16 value before it is quantized.

#### Algorithm

Batches that the dense WMMA kernel can tile within one wave of the 256 CUs run
there. Up to 128 rows, an output with more than 128 128-column tiles (and at
most 256 of them for a 128-row tile) uses unsplit 128-column tiles, so each
program reads its activation rows once per 128 weight rows; fewer tiles leave
CUs idle, and past one wave two resident 128-row programs keep only two TDM
buffers each. The grouped form keeps the choice below. Otherwise,
up to 32 rows use one 16- or 32-row tile without split-K. From 33 to 128
rows, a 64- or 128-row tile splits K by the first of 5, 4, or 2 that divides the
K tiles, leaves at least two per split, and keeps the grid within the CUs. It
keeps 16-column tiles when they fit a split of 5 and otherwise repeats the
choice with 32-column tiles, where a split of 5 may then fit. Larger
batches use `128 x 64` tiles, split K in two when the grid still fits, and move
to the large-M kernel once those tiles alone exceed the CUs. Split partials are
FP32 and the shared reduction sums them in split order, so results are
deterministic.

The groups of a grouped call share one grid: the column-tile axis enumerates
every group's tiles, and the tile choice above sees `G * N` columns. Batches
beyond the dense tiles run each group on the large-M kernel. With
quantization, the split-K reduction rounds each sum to BF16 and stores codes
and scales instead of the BF16 result, so the activation never reaches
memory. Up to 32 rows, which otherwise do not split, use 32-column tiles with
K split in two; other batches whose tiles do not split K project, then
quantize.

### gfx1250 dense BF16 large-M projection

`gluon_mm_a16w16_largem_gfx1250` is a compute-bound BF16 GEMM for prefill
projections with many rows.

#### Contract

- The operation computes `A @ B.T` from contiguous BF16 `[M, K]` and `[N, K]`
  with `M >= 512` and K a multiple of 128, producing a contiguous BF16
  `[M, N]`. The registered op accepts the weight shapes listed in
  `use_gluon_largem_gfx1250`.
- Ragged M and N are handled in-kernel. The row count is a runtime argument,
  so any number of rows reuses one compiled kernel.

#### Algorithm

Wide problems (at least 4096 rows and 1536 columns) run
`_wmma_tdm_dense_largem_warp_pipeline_kernel`:

- Each CTA computes a `256 x 256` tile on eight waves, two per SIMD, through a
  double-buffered TDM pipeline. `warp_pipeline_stage` alternates the two waves
  on a SIMD between TDM issue plus LDS reads and WMMA, so one wave's memory
  work overlaps the other's matrix work. Partitioned padded LDS layouts let
  the paired waves read different LDS partitions.
- CTAs run as `2 x 2` clusters. Each TDM load multicasts an A or B panel to
  the two CTAs that share it, halving operand reads from L2, and a cluster
  arrive/wait per K tile keeps the CTAs in step.
- TDM descriptors are bounded at the real M and N, so loads past the edge read
  zeros and the output, staged in the freed operand LDS, is written by one
  clipped TDM store. Edge clusters run whole, so ragged shapes need no special
  path and every cluster barrier completes.
- Clusters are assigned contiguous runs per XCD so clusters sharing operands
  share an L2.

Narrower or shorter problems keep `_wmma_tdm_dense_largem_kernel` and its
own tile choice. The general BF16 GEMM's large-M route
(`_launch_largem`) uses the same selection for FP32 or BF16 output; a
row-strided output also takes the older kernel, whose masked stores accept
it.

When the tile count is not a multiple of the CU count, the last partial wave
of tiles leaves CUs idle; this tail is the main remaining gap to the WMMA
peak.

### gfx1250 MXFP8 large-M projection

`gluon_mm_mxfp8_ue8m0_largem_gfx1250` covers DeepSeek V4.1 MXFP8 projections
from 17 rows, above the decode projection's range.

#### Contract

- The operation computes `A @ B.T` from row-major E4M3 matrices shaped `[M, K]`
  and `[N, K]` with raw UE8M0 scales shaped `[M, K/32]` and `[N, K/32]` and
  an explicit `[1, 32]` scale block. All inner strides must be one.
- `N` must be divisible by 16 and `K` by 32. Output is BF16; `alpha` is not
  supported. Automatic selection requires `M >= 17`.

#### Algorithm

Every shape runs one of two clustered eight-wave warp-pipeline kernels adapted
from the MXFP8 variants of Triton's CDNA5 warp-pipeline GEMM example. Each
program is a cluster of CTAs that share A and B panels and their raw scale
planes through TDM multicast, so no scale repacking precedes it. Descriptors are
bounded at the real M, N, and K. Ragged edges zero-fill on load and clip on
store, and K advances shrink the bounds so tiles past K zero-fill.

- `gluon_mm_mxfp8_ue8m0_largem_bk256_gfx1250` computes `256 x 256` tiles in
  2 x 2 clusters and 256-wide K steps, rounding K up to an even count of at
  least four steps. It takes batches from 512 rows when N is divisible by 256
  and its tiles exceed half the CUs.
- `gluon_mm_mxfp8_ue8m0_largem_bk512_gfx1250` takes the rest in 512-wide K
  steps: one when K fits a single step, otherwise at least two. It uses
  `64 x 64` tiles while those fit one wave of CUs, then `128 x 128` tiles,
  in 2 x 2 clusters. Both run unclustered up to 128 rows, and the 128-row
  tiles also for two K steps.
- Up to 64 rows, a call with at least eight K steps splits K into the most
  partitions of two or more steps that still fit one wave of CUs. Each
  partition stores FP32, and `_mxfp8_split_reduce_gfx1250` sums them into
  the BF16 output in a second launch.

### gfx1250 FP32 block-scale large-M projection

`gluon_mm_fp8_blockscale_largem_gfx1250` covers the canonical FP32
block-scale contract (see the gfx950 FP32 block scales section) from 65 rows,
above the decode projection's range. GLM-5.3 uses it for its FP8 dense,
shared-expert, and attention projections.

#### Contract

- The operation computes `A @ B.T` from row-major E4M3 matrices shaped `[M, K]`
  and `[N, K]`, with `N` divisible by 128 and `K` by 512.
- Scales are FP32 `[M, K/128]` and `[N/128, K/128]` with unit inner stride
  and an explicit `[128, 128]` block. Output is BF16; `alpha` is not
  supported.
- Automatic selection requires `M >= 65`.

#### Algorithm

The projection runs the FP32 mode of
`gluon_mm_mxfp8_ue8m0_largem_bk512_gfx1250`, with the MXFP8 large-M
projection's BK512 tile, cluster, and split-K choice; the BK256 kernel has no
FP32 mode. TDM stages both scale planes in LDS beside A and B: the activation
scales of each 512-wide step, and one weight-scale row per 128 output
columns, which each CTA widens in registers to its columns. Each 128-wide
slice runs raw FP8 WMMA into a zeroed partial, which receives its activation
scale and then its weight scale before accumulation. An empty inline asm with
side effects consumes the sum in each compute stage. Without it LLVM sinks
the scale math past the branches of the warp pipeline's closing barrier and
of the cluster arrive, which keeps every partial live and spills. The row
count is a runtime argument.

### RDNA4 dense MXFP4 linear (dynamic MXFP4 activations)

`gluon_mxfp4_linear_gfx120x` and `gluon_mxfp4_swiglu_linear_gfx120x` run the dense
MXFP4 projections on gfx1201 from decode to prefill batch sizes.

#### Contract

- Same operands and outputs as the portable `triton_mxfp4_linear`: BF16
  `x [M, K]`, a packed E2M1 weight `[N, K/2]` in checkpoint order with UE8M0
  scales `[N, K/32]`, `K % 32 == 0`. The SwiGLU variant takes stacked
  `[gate; up]` rows and returns `silu(gate) * up` after rounding the
  projection to BF16, as the unfused path does.
- `x` is quantized exactly as `mxfp4_quantize` does, so the products are
  those of the portable path; only FP32 summation order differs.
- `M` is a runtime argument: one binary serves 1-3 rows, and no row count
  recompiles while serving.

#### Algorithm

One to three rows run two kernels. `gluon_mm_mxfp4_decode_quantize_gfx120x`
quantizes the BF16 rows to MXFP4 and writes E2M1 already expanded exactly to
twice its value as int8, so no GEMM program unpacks activations. Then
`gluon_mm_mxfp4_decode_gfx120x` streams four weight rows per program, expanding
the weight through two `v_perm_b32` lookups; `v_dot4_i32_iu8` reduces each
32-value group in integers, and `v_ldexp_f32` applies both E8M0 exponents
(minus the doubling) to the group sum in FP32. The row count picks a
specialization outside the K loop.

Larger M expands the quantized activations exactly to BF16 once (every MXFP4
value is a BF16 value) and runs the portable scaled-dot Triton GEMM with
128x128x64 tiles, so each tile upcasts only the weight.

### RDNA4 BF16 decode GEMM

`gluon_mm_bf16_decode_gfx120x` serves `mm` for 1-4 BF16 rows on gfx1201 (the
decode LM head) with contiguous `A [M, K]`, `B [N, K]` and `K % 256 == 0`,
returning BF16. Each program sums 16 output columns of every row in FP32
over 256-wide K steps, issuing the next step's weight loads before the
current step's math, so the weight streams once near peak read bandwidth.
`M` is a runtime argument; one row and two to four rows are two binaries.

## Attention

### gfx1250 standard-cache DSA and KPool scoring

`standard_cache_logits.py` scores index queries against FP8 index keys with
WMMA for standard-cache DSA prefill and decode and for GLM KPool prefill. The
DSA launchers then select top-k candidates with the radix top-k kernel; the
KPool launchers return the scores for the caller's selection.

#### Contract

- Each score is `softmax_scale * sum_h w[h] * relu(q[h] . k)` over the index
  heads, with `q` and `k` dequantized and NaN propagated. Heads are added in
  FP32, in logical order for DSA and for KPool with `ordered_head_fold`, and
  in a fixed balanced order otherwise, so scores are deterministic.
- Each cache page holds `page_size` rows of 128 FP8 E4M3 key bytes followed by
  their `page_size` FP32 scales. Page strides and the storage offset are
  4-byte aligned; pages may be padded.
- Standard-cache DSA: queries are `[tokens, 32 | 64, 128]`, BF16 or FP8 E4M3
  with FP32 per-head `q_scales`; weights are BF16 or FP32 `[tokens, heads]`;
  `page_size` is 64; `topk` is 512, 1024, or 2048. Prefill scores the
  workspace rows `[row_starts, row_ends)` of `kv_workspace_slots` and returns
  positions relative to `row_starts`. Decode scores each request's block table
  up to its sequence length, minus the later tokens of a `q_len_per_req` group
  (1 to 6), and returns global slots. Both pad with -1 and return the valid count.
- KPool: queries are BF16 `[tokens, 32, 128]`, weights BF16 or FP32,
  `pool_size` 4 and `page_size` 16. The page-table form sees
  `causal_lens // pool_size` pools of each token's request; the planned form
  sees the physical slots `[row_starts, row_ends)` of `pool_workspace_slots`.
  Output column `c` holds visible pool `pool_offset + c` for `window_cols`
  columns, `row_ends_out` holds each row's valid column count, and later
  columns are not written.

#### Algorithm

A program owns one query row and a span of its candidate columns. A planned
KPool program owns two adjacent rows when they share a workspace start, so
both rows score each key tile it loads; otherwise it scores the rows one
after the other. A program loads each row's queries once, per 32-head group,
in the WMMA A-operand layout, with the weights already multiplied by the
query scales. It then walks the span in column tiles: 256 columns on eight
waves for DSA prefill, 128 on four waves for KPool, and two 32-column tiles
on one wave per 64-column decode program. DSA prefill waves split the 32
heads before the columns; KPool waves split only the columns, so each wave
holds all heads of its columns.

For each tile, the program looks up the candidates' cache slots, from the
workspace or plan slots or through the block table, and loads their keys.
Columns past the span read slot 0 and are not stored, so storages above
2 GiB, which need 64-bit global loads, load without masks. DSA prefill loads
eight adjacent key bytes per lane and KPool sixteen, then converts the tile
through LDS to the WMMA B-operand layout; decode loads the operand layout
directly. FP8 queries use FP8 WMMA; BF16 queries upcast the keys to BF16.
Each head group's WMMA result goes through ReLU and the head weights. For the
logical order, one layout conversion gives each lane all 32 heads of one
column, and the lane adds them in head order with register adds; a second
head group continues the same sum. The balanced KPool fold keeps eight heads
of a column per lane and reduces them in the WMMA layout without LDS. The
column's key scale and `softmax_scale` apply last.

Prefill and KPool launches split each row's columns over a second grid
dimension so that the grid has about four programs per compute unit; with
enough rows, each row stays in one program; paired KPool programs count as
one row. The span is a multiple of the tile and a runtime argument, so
batch-size changes do not recompile the scorer. Only the first program of a
KPool row writes its `row_ends_out`.

### gfx950 standard-cache DSA decode scoring

`gluon_dsa_decode_topk_standard_gfx950` scores decode rows against the
standard fp8_scaled pages, then hands the logits to the radix top-k, or runs
the [one-launch top-k](#gfx950-dsa-decode-top-k-in-one-launch) where that fits.
It outranks the multi-row `fp8_rows` decode leaf for E4M3 queries: faster at
every measured shape (32 or 64 heads, 1-8 rows a request, 1-64 requests)
except 64 heads with 4-8 rows a request at one or two requests. Prefill E4M3
queries keep the multi-row leaf, which is faster there.

#### Contract

- Queries are BF16 or FP8 E4M3 (with FP32 per-head `q_scales`)
  `[tokens, 32 | 64, 128]`, `tokens = requests * q_len_per_req` with
  `q_len_per_req` 1 to 8; weights are BF16 or FP32 with a contiguous head
  axis; pages hold 64 rows of 128 FP8 key bytes then their 64 FP32 scales,
  packed or page-planar with a padded page stride, at any plane size.
- Row `j` of request `r` writes `logits[r * q_len_per_req + j, s]` for its
  first `seq_lens[r] - (q_len_per_req - 1) + j` positions and nothing else,
  each `softmax_scale * key_scale * sum_h w[h] * relu(q[h] . k)` with the
  heads added in FP32 as in the multi-row scorers.

#### Algorithm

The grid is a fixed number of programs per compute unit, never the block
table's width (which follows `max_model_len`). Every program reads all the
requests' lengths, splits the batch's pages, request after request, into one
equal run per program, and scores its run; a run that ends inside a request
continues in the next one, so a long request takes more programs rather than
longer ones. Per request part, the program loads the part's page ids into
LDS (a VMEM page-id load would wait behind the in-flight key copies on the
in-order vector-memory counter), copies each 8 KiB page and its scales into
LDS once with a four-stage async-copy pipeline, and multiplies it against
all the request's rows: MFMA row `m` is query row `m // 32`, head `m % 32`.
Up to four rows, four waves split two rows by two 32-key halves, two
programs per CU; eight BF16 rows take eight waves and one program per CU,
eight E4M3 rows four waves of two rows each. BF16 queries widen each key once
per wave that reads it; FP8 queries take the FP8 MFMA. The page base is a
64-bit scalar and in-page offsets are 32-bit, so planes past 2 GiB keep the
buffer copies. The query loads behind the first page copies, off the page-id
-> key chain. Row, request and table sizes are runtime arguments; the request
count is bucketed to a power of two of at least 64 lanes and `q_len_per_req`
to a power of two.

BF16 decode is bound by issue, not HBM: per 64-key page a wave runs 16
`32x32x16` MFMAs and about 120 VALU instructions (32 FP8-to-BF16 converts,
the ReLU and head-weight sums); without them the copy pipeline streams close
to the HBM rate. A request's lengths, page ids and keys are three dependent
global round trips before the first page is scored.

### gfx950 standard-cache DSA scoring over a BF16 index-K plane

`gluon_dsa_decode_topk_bf16_gfx950` and `gluon_dsa_prefill_topk_bf16_gfx950`
in `standard_cache_logits.py` share one multi-row scorer body, then the same
radix top-k as the FP8 standard-cache scorers.

#### Contract

- The plane is a contiguous BF16 `[slots, 128]` matrix with no scales; slot
  `page * 64 + row` is its row. Queries are BF16 `[tokens, 32 | 64, 128]`
  without `q_scales`; weights are BF16 or FP32 with a contiguous head axis.
- The score, request-relative positions (prefill) and global slots (decode), the
  `q_len_per_req` bounds, and the `topk` and `page_size` limits are those of
  the FP8 standard-cache scorers. Each row writes only its own candidate
  span of the logits.

#### Algorithm

Scoring is a GEMM of `[rows x heads, 128]` queries against gathered
`[128, keys]` key tiles with a ReLU, head-weight, head-sum epilogue. A
program owns a block of query rows and one chunk of candidates: prefill
blocks are 8 consecutive rows (4 with 64 heads) against 4096-row workspace
chunks; decode blocks are one request's `q_len_per_req` rows (bucketed to a
power of two) against 256-position chunks. Every 64-key tile is gathered once
into LDS and shared by all rows of the block, and the four waves split the
rows, so each wave reads the whole tile as its MFMA B operand. The program
scans the union of its rows' spans and masks each row's stores to its own
span and to the chunk.

- The chunk's slots (workspace indirection or page-table lookups) are loaded
  into LDS once, so per-tile slot reads do not wait behind in-flight key
  copies on the vector-memory counter.
- Key rows are copied to LDS 16 bytes per lane with the 16-byte chunks of a
  row XOR-swizzled by the key index; operand reads of 16 consecutive keys
  then hit distinct banks. A three-stage copy pipeline issues one (possibly
  masked) copy group per tile.
- MFMA row `m` is query row `m // 32`, head `m % 32`: each row owns one
  `32x32x16` MFMA block and reduces its heads in the same order as a one-row
  tile, so the scores are bitwise independent of the block size and match
  the single-row scorer they replaced.

Block size, tile, and chunk are compile-time constants; row counts, spans,
and `q_len_per_req` are runtime arguments (the decode row bucket takes at
most four values).

### gfx950 KPool prefill scoring

`gluon_dsa_kpool_prefill_plan_logits_gfx950` launches
`gluon_kpool_prefill_topk_fp8_plan_gfx950` to score one window of GLM KPool
prefill logits through the physical-slot plan; `kpool/gluon.py` then selects
each row's pools.

#### Contract

- Queries are BF16 `[tokens, 32, 128]` and weights BF16 or FP32, each with a
  contiguous last axis. Keys are scaled-FP8 index pages: 16 rows of 128 FP8
  bytes, then their FP32 scales, pages any 4-byte-aligned stride apart.
- Row `t` sees workspace rows `[row_starts[t], row_ends[t])` of
  `pool_workspace_slots` (int64 physical slots, request-major logical order).
  Its window is its own pools `[pool_offset, pool_offset + window_cols)`,
  stored at `logits[t, 0:count]` with `row_ends_out[t] = count`; columns past
  `count` are not written. `logits` rows take any stride of contiguous
  columns.
- A score is `(sum_h w[t, h] * relu(q[t, h] . k) * key_scale) *
  softmax_scale` in FP32. The head sum follows the MFMA layout's tree, or
  with `ordered_head_fold` adds heads 0 through 31 in order; both are bitwise
  equal to the one-row scorer this kernel replaced.

#### Algorithm

The same GEMM-with-epilogue as the bf16-plane scorer above: a program owns 8
query rows (256 MFMA rows, `32x32x16` BF16 with the FP8 keys widened in
registers) and shares every gathered 64-key tile across them, the chunk's
key-row offsets and scales resolved once and staged in LDS, the key tiles on
a three-stage async-copy pipeline. Rows of different requests in one block
are scored in one pass per request, ascending, each over its own pools.
Scores stay in the head reduction's layout through the store, so the
epilogue needs no LDS layout change.

The second grid axis splits each row block's window over programs by column
chunks, program `j` taking chunks `j, j + splits, ...`: all resident
programs sweep neighboring chunks together and find their keys in L2, while
a long prefix's keys (10 MB at 300K tokens) exceed it. A chunk is a
power-of-two number of 64-key tiles up to the 1024 staged key rows, chosen
per launch with the split count from a cost model fit to MI355X timings:
each CU runs `cdiv(programs, CUs)` programs, a program costs a start-up of
12 tile scans plus its chunks, a chunk its tiles plus one tile of set-up, and
a CU holding two programs at once finishes them in 85% of their serial time.
A launch takes the cheapest layout, the widest chunks and then the fewest
splits on ties. Long windows and many rows keep 1024-column chunks (a
memory-capped row tile of a long prefix, about 1600 rows at 300K under a
512 MB cap, fills the GPU in whole rounds instead of leaving a mostly idle
last one), while a few row blocks over a short window take narrower chunks
to occupy every CU: 64 rows over 2048 pools scan one 64-key tile per program
on 256 programs, about 40% faster than two 1024-column chunks per row block.
The ordered fold converts each tile's contributions to one thread per
(row, key) and takes the last prefix of an in-thread inclusive scan, which
adds the heads in order.

The loop issues about as many vector instructions (widening, ReLU, head
weights and sum, masks) as MFMA cycles and runs near a third of BF16 peak on
gfx950; E4M3 queries on the FP8 MFMA measured no faster, so the queries stay
BF16 and the scores exact.

#### Compile keys and offsets

The row count, window offset and width, chunk width, logits stride and the
alignment of the row-metadata slices are runtime values, so serving batches
compile one variant per head fold. Buffer loads and stores take 32-bit byte
offsets from the first page of the cache view and of the logits; a view or
logits extent of 2**31 bytes or more takes global loads and stores with
64-bit offsets.

### gfx950 KPool decode selection

`launch_gluon_kpool_decode_topk_gfx950` in `dsa/kpool_decode.py` selects the
GLM-5.3-Flash pooled-index (KPool) decode history in three steps: one scorer
launch (`gluon_kpool_decode_topk_gfx950`), the DSA decode top-k over its
scores, and one expansion launch (`gluon_kpool_decode_topk_expand_gfx950`).

#### Contract

- Queries are BF16 `[requests * q_len_per_req, 32, 128]` with `q_len_per_req`
  1 to 8; weights are BF16 or FP32 with contiguous heads. Each index page
  holds `page_size` (a divisor of 64) rows of 128 FP8 key bytes, then their
  FP32 scales; pages may be padded and may lie past 2 GiB.
- Row `j` of request `r` sees the `(seq_lens[r] - (q_len_per_req - 1) + j) //
  pool_size` complete pools (bounded by `max_pools`). Each pool's score is
  `softmax_scale * key_scale * sum_h w[h] * relu(q[h] . k)`, the heads
  added in FP32 in the multi-row scorers' order; the scale applies after the
  head sum since it is positive.
- The output matches the portable path: a row of at most `topk_pools` pools
  takes them all in order, a longer row the `topk_pools` best (ties at the
  k-th score in the top-k's order), each pool expanded to its `pool_size`
  FlatKV slots, then the row's incomplete-pool tokens, padded with -1, with
  the valid count per row.
- `launch_gluon_kpool_decode_logits_gfx950` is the scorer alone. Part `i` of
  `n` scores each request's index pages `i, i + n, ...`, so the parts
  partition a request's pools (for splitting a selection over ranks): column
  `c` of a row is pool `c % page_size` of index page `i + (c // page_size) *
  n`, a row's visible pools are a prefix of its part's columns, and
  `row_pools` counts them. A pool's score does not depend on the part or on
  its place in a tile, so the parts' scores are bitwise the whole row's.
  `launch_gluon_kpool_decode_candidates_gfx950` (the gfx950 leaf of
  `kpool_decode_select_candidates`) selects a part's best pools from those
  scores with the same top-k and maps them to request-local pool ids with
  their scores (`gluon_kpool_decode_topk_candidates_gfx950`).

#### Algorithm

The scorer runs a grid sized to the GPU. Every program reads all the
requests' lengths and cuts each request's index pages into runs of one
batch-wide length in whole 64-key tiles, the shortest whose runs fit the
grid (a few halvings between the batch's tiles over the programs and over
the programs less the nonempty requests). A long request takes more programs
rather than longer ones, and no run crosses a request: a program that went
on to a second request paid a second query load and pipeline fill, which
made it the slowest of a verify batch. A batch of more nonempty requests
than programs takes one run a request, and programs stride over the runs. Up
to four rows a request, four warps take two rows by two 32-key halves, two
programs a CU; eight rows (K5 verify pads six to eight) take eight warps of
two rows each, one program a CU (four warps of four rows spill registers and
ran about twice as long). A run first issues the loads of its request's
query rows and head weights. Every program of a request reads the same rows,
so the loads keep the default cache policy (with streaming loads each program
re-read them from memory), and padding rows read the request's last row
rather than being masked (the select after a masked load waits on it); their
scores are never stored. It then stages the page ids in LDS and copies four
16-row pages (64 keys) per stage into LDS with 64-bit per-lane addresses, on
a four-stage pipeline, and multiplies each tile against all the request's
rows: MFMA row `m` is query row `m // 32`, head `m % 32`, the keys widen to
BF16, and each row's 32 heads reduce in registers. Copies past a run's last
page re-read that page instead of being masked (a masked global copy
branches, so an empty group would break the in-order wait counts), and the
scores of those columns are not stored. Program 0 writes each row's visible
pool count for the top-k. A pool's score does not depend on the run that
scores it. On MI350X, verify batches of one, two and eight 100K-token
requests (six rows each) score in 9.0, 11.4 and 22.3 us, against 11.6, 17.8
and 29.6 us with equal runs across requests and streaming query loads.

The scores are FP32 `[tokens, max_pools]` rows written up to each row's
pools. The top-k takes each row's pool count as its length and emits
positions (pool ids): up to 32 rows the two-kernel split over workgroups,
otherwise one workgroup a row (on verify rows of 37K-75K pools the sampled
split was slower than the two kernels at every row count). The expansion runs
a workgroup a row. Row counts, lengths, table widths and `q_len_per_req` are
runtime values; `q_len_per_req` buckets to a power of two (four scorer
variants, all compiled at warmup), and the request count to a power of two of
at least 64.

### gfx950 selected-slot sparse attention

For dense BF16, E4M3, and E5M2 query and KV rows with 512 latent values,
the Gluon kernel computes score and value products in four 128-column
phases. Matching dtypes retain their native matrix format; mixed inputs
convert to BF16. Inside the key loop, it reuses selected indices staged in
shared memory for the KV gather. The first tile loads gather indices directly,
so one-tile rows avoid an initial shared-index handoff. The configured width fixes
the launch and compile shape; device-resident selected lengths skip unused
tiles and mask live rows across graph replays. Optional 64-value RoPE inputs
add a separate score product. Rank-128 and packed KV layouts retain their
existing implementations.

For BF16 queries and KV, a single-split prefill with 64 heads and 64 RoPE
values assigns one workgroup to each row, so each 32-key KV gather serves
all heads. Each of the four waves owns 16 heads and all keys of a tile. The
16-head tile splits the keys across its waves instead, and two of them repeat
the score products. A row sums each 16-key half and then the two halves, the
order of the 16-head tile, so each head's output and LSE are bit-identical
to it.

Separate helpers contain the four-phase score/value products and normalized
output stores. Matching dtypes use two shared buffers and asynchronous
direct-to-shared transfers. Mixed inputs require conversion and refill their
shared buffer after each tile. Tile partitioning, selection masks, online
softmax, and split reduction are shared across these inputs. Ordinary
shared-memory stores and loads use compiler-inferred synchronization, including
the selected-index and single-buffer KV handoffs.

The shared layouts avoid bank conflicts in the 16x16 MFMA operand reads.
Each probability row carries a 16-byte pad. Native FP8 copies pair query heads
`h` and `h + 8`, and keys `c` and `c + 16` (the 128-key tile's order), in one
1 KB copy chunk with a 32-byte pad after it, so a score read of 16 bytes of
16 heads or keys hits distinct banks. The value product's transposed key
reads stay two-way conflicted: a 16-byte pad would clear them but conflict
the score reads. An XOR swizzle clears both but measured no faster, and its
copies need either lane shuffles or a linear layout that the 64-bit-pointer
copies of pools past 4 GB cannot take.

### gfx950 union-tile sparse MLA prefill

`gluon_dsa_prefill_union_gfx950` (`dsa/union_prefill.py`) serves
`dsa_prefill` for native FP8 (query and latent cache of one FP8 dtype) with
512 latent and 64 RoPE dims, under `--dsa-slot-order selection`. It is
GLM-5.3's long-context prefill core. Its staging layouts, gather and
per-tile products live in `dsa/tile128.py`, which the 128-key-tile decode
core below shares.

#### Contract

- `q` is `[tokens, heads, 576]` (or `[batch, q_len, heads, 576]`), the
  cache dense `[slots, 576]` (or paged), `topk_slots` int32 `[tokens, topk]`
  with -1 holes, `topk_lens` int32 `[tokens]`. A row's live slots (its first
  `topk_lens` columns, not -1) must be distinct, as a top-k's are. Output is
  BF16 `[tokens, heads, 512]`; with `return_lse` also the natural-log LSE of
  the scaled scores. A row without live keys gets zeros and an LSE of -inf.
- A row's result depends on its neighbours' selections at FP8-probability
  rounding level (the tiles, and so the online-softmax steps, hold their
  keys too), so the core declares `slot_order` `selection` only and no
  `batch_invariant` feature. It is deterministic: equal inputs give equal
  bits.
- Numerics: FP8 score and value MFMAs, FP32 softmax, probabilities scaled by
  2^8 (`FP8_PROBABILITY_LOG2_SCALE`) before their FP8 conversion; the row
  sums are FP32. The one-row-a-program core scales them by 448 instead.
- The pool must hold under 2^27 slots (a slot and four membership bits pack
  into a positive int32); query, selection, union and output offsets are
  32-bit (the launcher checks each stays under 2 GiB). Pools under 2^32
  bytes gather with unsigned 32-bit buffer offsets, larger ones with 64-bit
  global copies.

#### Algorithm

Adjacent prefill rows select mostly the same keys (GLM-5.3's layer-0
indexer: the union of two consecutive rows' top-2048 is 1.09 times one row,
of four 1.18 times). A program takes
`ROWS` consecutive rows, as many as fill the 32 rows of a 32x32 MFMA block
(two rows of 16 heads, four of 8; more than 32 heads take head groups of one
row), and walks the union of their selections in 128-key tiles:

1. `gluon_dsa_prefill_union_build_gfx950` builds each group's union once per
   launch. First the entries at every eighth slot of a KV block, the sample,
   set their slot's hashed bit in an 8 KB LDS sketch; those that find it set
   count the group's repeated slots (false repeats stay under 1/32), and one
   reduction chooses:
   - More than one sampled entry in 16 repeats a slot, or the sample holds
     more than 2,048 entries: every live entry joins an LDS hash table
     (`slot << 4 | bits` words, at most a quarter full where 64 KB allows),
     claiming an empty word by compare-and-swap or ORing its bit into its
     slot's word, through the extern library's masked LDS atomics (three
     probes unconditionally, then a loop until none is pending); then each
     entry whose slot no lower row selected writes `slot << ROWS | bits` in
     row-major entry order (first selection order), positions from one scan.
   - Otherwise the union is the rows' live entries in row order, one row
     bit each, at their own positions when every entry is live (one
     coalesced store) or compacted by a scan. A slot two rows share
     appears twice, one gather more in the core (about 80 ps an entry);
     deduplicating costs the build 3-8 ps an entry, so below about 1/16
     repeated entries it costs more than it saves.

   The count does not depend on the order of the atomic updates, and the order
   of either list not on the slot values or the build's timing. The sample holds
   the same keys in any blocks of the pool, so a prompt's sums round the same
   way wherever its blocks lie, with one exception: two slots may share a bit of
   the sketch, and which do follows the blocks. In a group whose repeats are
   just below the limit, about 4% of the sampled entries or more, these false
   repeats can take the count over it in some blocks and not in others.
   Neighbouring rows of one prompt repeat far more: with the unions above, 45%
   of a pair's entries and 70% of a group of four's. A group with rows of two
   requests can fall in that range, for example when they share a cached
   prefix that makes up about 4% to 6% of the group's keys.

   An entry's first probe is its slot's Fibonacci hash, which spreads a run of
   consecutive slots evenly over the table; each later probe is a fresh word,
   murmur3's finalizer of the slot plus the probe number in golden-ratio steps.
   Double hashing (a fixed odd stride on from the first word) took hundreds of
   probes on strided slot sets (arithmetic progressions, every 64th slot): their
   first words fall on a lattice that the strides keep landing on. Sixteen waves
   of a program at 8 waves a SIMD (`waves_per_eu`) let two programs share a CU;
   the 4-row build otherwise took registers for one.
2. The attention gathers each tile's 128 rows from the pool into LDS once
   for all `ROWS` rows (asynchronous buffer copies; the tile's entries reach
   the gather and mask layouts through LDS, prefetched a tile ahead). The
   four waves split the keys for the score product (one 32x32x64 FP8 MFMA
   chain of nine steps a wave) and the value columns for the value product
   (32 of each 128-column phase), so each staged byte is read once per
   product; row `m` masks the keys without its row's membership bit.
3. Bank-conflict-free LDS: latent rows of 512 bytes with a 16-byte pad
   after every two, keys `c` and `c + 16` of each 32 paired in one 1 KB
   gather chunk, so the score product's 16-byte reads of 16 consecutive keys
   and the value product's transposed 8-byte reads fall in distinct banks;
   the RoPE rows (64 bytes, gathered 16 bytes a lane) and the probabilities
   (8-byte pad a row) likewise.
4. Each wave's row maxima meet through LDS behind one barrier; the row sums
   stay per wave until the end; operands load a step ahead of their MFMA
   (scheduling barriers pin the interleave). Two programs share a CU (about
   78 KB of LDS and 236 VGPRs each); groups map to XCDs in contiguous ranges
   so neighbouring groups' shared keys hit in L2.

At GLM-5.3's prefill shape (8192 rows, top-2048, union of two rows 1.09
times one row) the core with its build is faster than the one-row core at 16
and at 8 heads over every prefix length measured. Rows that share almost no
keys (the kernel benchmark's strided extends over a 131K-token prefix,
whose adjacent rows share 1-2% of their slots by chance) gain nothing from
the union: there the build keeps the rows' entries (about 24 us at 16 heads,
39 at 8, for 8192 rows) and the pair runs 2.4% and 4.0% slower than the
one-row core (1459 against 1424 us, 1465 against 1408). The core has one
program per group and no split of the keys, so launches of a few hundred
rows leave most CUs idle: at drift-model selections (unions of 1.09 and
1.27 times one row) 64 rows take 52 against 30 us at 16 heads and 64
against 22 at 8, and the union core catches up near 256 rows at 16 heads
and between 256 and 512 at 8. The build depends only on the selection,
which GLM-5.3 shares across about 3.6 layers: building it once per
selection would save most of its cost.

### gfx950 128-key-tile sparse MLA decode

`_dsa_sparse_decode_fp8_kernel` (`dsa/attention.py`) is the core the gfx950
`dsa_decode` and `dsa_decode_projected_value` leaves run for native-FP8
decodes with 64 RoPE dims: GLM-5.3's MTP verify batches. The plain decode
takes it from 32 rows (`_DECODE_CORE_MIN_ROWS`), where it replaced the
64-key-tile core; below that it keeps the 32-key-tile dense core, whose
split schedule Kimi-K3.1's projected decode repeats bit for bit. The
projected decode of any other value shape takes it from 8 rows
(`_PROJECTED_DECODE_CORE_MIN_ROWS`). Token-major decodes that return an LSE
(KVP partials) keep the dense core. The KVP records launcher takes it from
32 rows (`_RECORDS_DECODE_CORE_MIN_ROWS`) where the row kernel does not:
over the rank-major query gather (`Q_LOCAL_HEADS`), every split writes a DCP
record, a row splits only as far as its live tiles fill
`_records_decode_core_split_tiles` each (so a one-split row's record is
final), and the records reduction merges the rest. On MI355X with a rank's
share of a 2048-key selection live it takes 30 us against the dense core's
36 at 32 rows of 64 heads (GLM-5.3 KVP4) and 30 against 48 at 96 rows;
below 32 rows its few 32-head programs lose to the dense core.

#### Contract

- The leaves' decode contract: `q` `[tokens, heads, 576]`, a dense
  `[slots, 576]` cache of the same FP8 dtype, int32 `topk_slots`
  `[tokens, topk]` with -1 holes and `topk_lens`. Each split writes its
  normalized partial and natural-log LSE (zeros and -inf where it has no
  live key) for the plain or the projected reduction; one split writes the
  row.
- A program walks one row's selection in the order the top-k leaf emitted
  it, over a contiguous range of 128-key tiles, so the core keeps the
  leaves' traits (`slot_order` `selection` and `sorted`, no
  `batch_invariant`: the split count follows the batch). A row's bits do not
  depend on the other rows at a given split count; equal inputs give equal
  bits.
- Numerics are the union-tile core's: FP8 MFMAs, probabilities scaled by
  2^8 before FP8. Against FP32 the error is the 32- and 64-key cores' (max
  2.3-2.7e-3, mean 2.3e-4 on outputs of mean magnitude 1e-2).
- Rows, splits and pool size are runtime values; two KV stage counts are
  compile-time variants, both warmed with the split variants. Pool offsets
  follow the union core (unsigned 32-bit buffer copies under 2^32 bytes,
  64-bit global copies above); query, selection and partial offsets are
  32-bit under the launcher's 2 GiB checks.

#### Algorithm

A program holds 32 query-head rows of one row (heads padded to 32; more
heads take 32-head groups) and runs `tile128._attend_tile` on each staged
tile: full-rate 32x32x64 FP8 MFMAs over 128 keys with four barriers, against
the 64-key core's half-rate 16x16x32 MFMAs over 64 keys with about ten. A
decode has only a few tiles a program, so the schedule
(`_decode_core_plan`) takes the most power-of-two splits whose programs fit
one a CU and gives each program two KV stages (about 150 KB of LDS): the
next tile's gather runs under the current tile's products. Past one program
a CU it takes one stage and two programs a CU. The projected decode keeps at
least two splits.

The union-tile core does not serve decode. A request's verify rows share
most of their keys, but at 32-64 rows the decode is bound by each program's
few dependent tile steps and the split partials, not by key bytes: L2 already
serves the shared keys, so identical, drifting and unrelated rows of a request
take the same time. Even with a free, prebuilt union of each request's four
rows (two 8-head groups, two KV stages), the union core only matches this
core, and building the unions, with the prefill build or with a hash build
inside the core, costs more than either core.

### DeepSeek V4.1 dense prefill

The gfx950 and gfx1250 packages provide `dsv41_dense_prefill` for DeepSeek
V4.1 dense-workspace prefill.

#### Contract

- The prefill kernels accept contiguous BF16 queries shaped
  `(tokens, heads, 512)`, a dense BF16 KV workspace, contiguous int32 selected
  indices and lengths, and a contiguous BF16 or FP32 sink. Registered selected
  widths are 128, 133, 384, 512, 640, 768, 1024, and 1152; 133 is the DSpark
  draft window of 128 rows plus the 5-row block. gfx950 runs a ragged width
  in its generic kernel, whose final 32-slot tile reads out-of-range slots as
  holes. On gfx950, the workspace has no size bound: from 2 GiB on, its rows
  are gathered through 64-bit row addresses. `q` and the output have no such
  bound either: each workgroup addresses them from a 64-bit base at its
  token's row, with 32-bit offsets inside the row.
- Negative indices are holes, in every kernel. Invalid indices, empty
  selections, partial tiles, and lengths outside the selected capacity do not
  read invalid rows.
  Unsupported traits use the portable implementation.

#### Algorithm

On gfx950, selected prefill gives each (token, 16-head group) one four-wave
workgroup; the 16 heads are the MFMA M dimension, so every gathered 1 KiB KV
row feeds all of them. Selected rows are sanitized once per token (invalid,
padded, and out-of-length slots become -1) and 32-row tiles are
double-buffered with asynchronous copies to LDS. A workspace under 2 GiB takes
buffer copies with 32-bit offsets, whose -1 slots read zeros; a larger one
forms each row's address once in 64 bits and adds the channel offset to it,
and a -1 slot then copies the token's first query row instead (finite, its
probability exactly zero), so every lane issues its copy and the asynchronous
wait counts stay exact. The choice is a compile-time parameter taken from the
size of the workspace's allocation rather than a batch's slice of it, so every
batch runs the same compiled kernel. Wave w computes the
QK^T partial over channels `[128w, 128w + 128)`, the partials are summed
through LDS, wave w runs the online softmax for heads `[4w, 4w + 4)`, and P
and the rescale factors return through LDS for the PV MFMA, whose output
channels the waves split. Full-rate 16x16x32 MFMAs serve both products; the
transposed score layout already is the PV A operand. The kernel stays under 80
KiB of LDS so two workgroups share a CU, and each XCD processes a contiguous
token range so neighboring tokens' overlapping rows hit in its L2. The prefill
gathers `tokens x width` KV rows into LDS once per 16 heads; that on-CU
traffic (LDS writes plus K and V reads), not HBM or MFMA, bounds it. 64- and
128-head cases with widths above 128 use a 64-head sparse kernel with a
shape-selected 32- or 64-row tile; it gathers rows the same way and masks
holes and out-of-range indices from the scores.

gfx1250 selected prefill also gives each (token, 16-head group) one four-wave
workgroup, but each wave owns 32 rows of every 128-row step and runs its own
online softmax in the transposed form `S^T = K Q^T`, `O^T += V^T P^T`, so the
softmax and P stay inside the wave. Rows arrive by TDM gather, with each
step's indices loaded a step ahead and clamped to a zero-filled row past the
end. The four partial softmaxes merge once, behind a single barrier, through
the dead KV tile. Q^T stays in LDS so two workgroups fit on a CU.

### gfx950 DCP decode query gather

The KVP8 group's decode query: every rank projects its normalized rows through
Q_B, pushes the projected blocks and absorbs every rank's heads through W_UK
in one launch. The sparse decode over each rank's KV shard then reads every
head's gathered query. Where this launch declines, the existing query rides
the score gather.

Contract:

- 12 local heads of 128 NoPE and 64 rope columns, `kv_lora_rank` 512, and the
  group's BF16 W_UK replicated as `[ranks * 12, 512, 128]`, K-major.
- `launch_gluon_dsa_query_gather_gfx950` takes the normalized BF16 `q_a`
  `[rows, 1536]` and this rank's `q_b_proj` in its producers' operand order
  (`pack_q_b`) and projects the rows itself, over eight ranks, rows 1 to 480.
- It writes the FP8 E4M3 query rank-major, `[ranks, rows, 12, 576]`:
  `[e4m3(bf16(q_nope @ W_UK)) | e4m3(q_pe)]`, the bytes the absorption `bmm`
  and the NoPE MLA prologue's FP8 query store make for each rank's own heads.
- Optionally the same launch writes the rows' latent cache entries into the
  FP8 paged cache at their slots as that prologue does: masked rows skipped,
  NaN zeroed and values clamped where it sanitizes.
- The buffers are built collectively before graph capture. Every rank makes
  the same calls with the same row count, in the same order on one stream; the
  call count lives on the device, so a replayed graph advances it.
- The runtime takes it for every nonempty row count it supports; the documented
  K3.1 AMD recipe's six-row verify graph ladder ends at 480 rows.

Algorithm:

- Each rank's buffer is uncached device memory that every rank maps: two data
  areas, used by call parity, then a `ready` word per pushed block of every
  rank, then a `free` word per rank. Call `e` first stores `e + 1` into its
  word of every rank's `free`; a producer pushes into area `e % 2` of a rank
  once that rank's word reaches `e`, so the rank's call `e - 2`, the last
  reader of the area, has finished.
- Producers store their blocks to every rank (starting at a different rank per
  block), wait for the stores to be acknowledged, then store `e + 1` into the
  block's `ready` word of every rank. No read-modify-write atomics.
- Consumers hold one head's slice of W_UK in registers, wait for that head's
  `ready` words and absorb the rows with MFMA. Consumers come last in the
  grid, so every producer has dispatched before a consumer waits.
- A producer projects 16-row tiles of `q_a` through a 16- to 64-column
  block of `q_b_proj` held in registers (the next tile's rows in flight) and
  pushes each `[16, columns]` block with its own `ready` word as one run of
  16-byte stores. A consumer copies arrived tiles into shared memory (up to
  eight slots) and absorbs them as they land. Row tiers pick the block
  width, row splits and waves; between 97 and 192 rows the producers stagger
  their first push. Every program advances its own epoch word and those of
  the programs a smaller grid does not launch, so whichever tier runs next
  finds the words equal and no program waits for another to finish.

### gfx950 DCP decode value tail

`GluonDcpValueTail` (`launch_gluon_mla_dcp_value_gfx950`) merges an
eight-rank KVP group's decode attention partials and projects them through
W_UV in one launch, projecting before it merges, so the exchange carries
128-wide values instead of 512-wide latents.

Contract:

- Every rank holds BF16 latent partials and natural-log LSEs of all
  `8 * heads` gathered heads (head `d * heads + j` is local head `j` of rank
  `d`) over its own KV pages: token-major `[rows, 8 * heads, 512]` with FP32
  LSEs (`project_partials`), or the records core's int32
  `[8, rows, heads, 257]` records (`project_records`).
- It takes every rank's `w_vc` heads, `[8 * heads, 128, 512]` BF16
  contiguous, and an optional BF16 gate; rank `d` writes its heads' combined,
  projected values `[rows, heads * 128]` BF16.
- Rows up to the `max_rows` the group prepared, with the head and row counts
  bounded by the control block's program flags. Construction is collective
  over the group's gloo group before graph capture; every rank then makes the
  same calls in the same order on one stream.
- The two linear steps run in the other order than the merge-then-project
  path, so outputs are not bit-identical to it: they agree to cosine above
  0.9999 and a maximum error within 2^-7 of the output's maximum.

Algorithm:

- Each rank owns one uncached peer buffer that the peers map: a control block,
  then two slots of `8 * heads * max_rows` projected rows. A call takes
  `seq = counter + 1` from its control block and slot `seq & 1`.
- Projection programs (`2 * 8 * heads`, one per owner, local head and value
  half): four waves split the head's latent and hold their quarter of W_UV in
  registers, project one 16-row tile at a time (`v = bf16(x @ W_UV)`, FP32
  accumulation) with the next two tiles in flight, and store the values and
  LSEs straight into the owner's slot. After its last tile a program waits for
  its stores and writes `seq` into its flag in the owner's control block.
- Combine programs (16 output rows each) wait for all the flags of their
  control block, then weigh the eight sources as
  `combine_dcp_attention_partials` does (an infinite LSE drops its source, a
  NaN LSE makes the row NaN), sum them in rank order in FP32, round once and
  apply the gate as `mla_project_value` does.
- Every program writes `seq` into its start word after reading the counter;
  the last program waits for every start word, then advances the counter, so
  graphs replay with no host state and the row count may change between
  calls. A slot is rewritten two calls later, after every peer's flags of the
  call in between. No read-modify-write atomics.

### gfx950 DCP partials merge

`GluonDcpPartialsMerge` (`gluon_mla_dcp_merge_gfx950`) exchanges and merges an
eight-rank KVP group's 512-wide BF16 attention partials in one launch, for
models whose values project after the merge. It replaces the records dispatch,
the all-to-all and `combine_dcp_attention_partials`, bit for bit.

- A call may add a ninth partial of the rank's own heads, over keys that no
  shard holds. It is merged last and not exchanged.
- Rows up to the prepared `max_rows`, at any row and head stride of whole
  16-byte runs. Construction is collective over the group's gloo group before
  graph capture and compiles the rank's two binaries (eight or nine sources)
  without a launch; every rank then makes the same calls in the same order on
  one stream.
- Each rank owns one uncached peer buffer: a control block, then two slots of
  `8 * heads * max_rows` records, 16.9 MB for 8 heads and 128 rows. Like every
  peer buffer it lives until the process exits.
- A program serves four records, one a wave. It stores its records of every
  peer's heads into that peer's slot, waits for its stores, and writes the call
  number into its flag on every rank. It then waits for the same program of the
  seven peers only, and merges from its own slot.
- Its flag on its own rank gives the next call's number, whose parity picks the
  slot, so graphs replay with no host state and the row count may change.
- A peer rewrites a slot two calls later, after its call in between ended. That
  call waited for this rank's flag, written only after this rank's previous
  call ended, so nobody reads the slot any more.
- A program that waits longer than `timeout_ns` stores to the null page: the
  rank's next runtime call raises an illegal memory access instead of hanging.
  It reads the clock at every 64th poll only.

### gfx950 DSA decode top-k across workgroups

`_dsa_topk_indices` in `dsa/sparse_mla.py` selects the decode top-k that the
[one-launch top-k](#gfx950-dsa-decode-top-k-in-one-launch) does not take, of up
to 32 query rows (72 for a top-2048, as MTP verify batches reach), with
workgroups that spread each row; larger batches, prefill and decode logits of
at most 16384 columns keep one workgroup per row. Below 12 rows it runs two
kernels (`_dsa_multi_cta_histogram_kernel`, `_dsa_multi_cta_select_kernel`,
below); from 12 rows one (`_dsa_sampled_multi_cta_topk_kernel`, next
section), which reads the logits once. The row count is a measured
crossover: at 4-8 rows the two kernels are faster, since the single kernel's
fixed latency outweighs a read of the logits; at 12 rows the two tie on real
GLM-5.3 logits and the single kernel wins on logits crowded like the decode
traces'; from 16 rows the single kernel is faster.

#### Contract

- Inputs and outputs are the one-workgroup top-k's: FP32 logits
  `[rows, pages * page_size]` whose rows start 16-byte aligned (otherwise the
  one-workgroup kernel runs), and each row's global KV slots in any order,
  padded with -1 past its length. Exact ties at the k-th value take tied keys
  in the two-kernel version's listing order (below); where it lists past a
  tile's chunk, in atomic arrival order.
- Batch rows and row lengths are runtime values. Rows 1-8 use 2048-column
  workgroups and rows 9-72 4096-column ones, each one compiled variant. From
  36 to 72 rows a top-2048 over 100K-250K keys runs faster split than one
  workgroup a row; at 96 rows the split loses at 100K and wins at 250K, and
  from 128 it is slower.
- A per-stream workspace holds each row's histogram and counters and is back
  to zero after every call, so graph replays reuse it. Eager launches
  allocate it inside the region the runtime registers with
  `tokenspeed_kernel.workspace` (`set_topk_workspace_region`, forwarded by
  `add_state_region_setter`), so a memory release leaves no ordinary
  allocator segment behind; a graph keeps the workspaces it captured, and a
  capture that finds none zeroes its own inside the graph.

#### Two kernels (1-11 rows)

A row's workgroup `t` of `n` takes every `n`-th run of 64 columns, so keys
crowded into a few runs spread evenly. The histogram kernel counts the
12-bit key prefixes of its runs in LDS and adds the nonzero bins, and the sums
of each 64-bin run, to the row's global histogram with device atomics. Its
grid holds about two workgroups per CU over the batch, each taking several
of the row's tiles when the row has more: every workgroup past that only adds
another flush of device atomics.

The select kernel's workgroups find the threshold bin from the run sums and
then the bins of one run, each wave on its own copy with a DPP wave scan.
They rank their keys below the bin (winners) and in it (listed) with one
block scan, write the listed keys and KV slots write-through to the
workgroup's slots (spilling past 128 or 256 to a per-row overflow list), and
arrive on the row's counter with their winner count; the count returned
places their winners in the output. The last workgroup to arrive gathers the
listed keys with system-scope loads, counts their next 12 bits in LDS, and
either ranks the few keys sharing the resulting 24-bit prefix in LDS or
counts their last 8 bits, then emits the rest of the row's top-k and zeroes
the row's histogram and counters.

#### One sampled kernel (12-72 rows)

`_dsa_sampled_multi_cta_topk_kernel` reads the logits once and takes no
per-key atomics. Its per-call scratch is a list of 8192 keys and slots a row
(64 KiB), against ~10 bytes a row per logits column for the two kernels.

1. **Sizing.** Each of `CUs` CTAs (one a CU) reads the batch's row lengths,
   sets tiles per CTA to the batch's 4096-key tiles over the CTAs (at least
   2), and gives a row CTAs in proportion to its tiles, so the CTAs of 100K
   and 280K rows end together. Each XCD takes an equal, contiguous range of
   the batch's CTAs, so a row's CTAs share an L2 and every XCD works however
   few CTAs the batch needs.
2. **Sampled bound.** Each CTA of a row longer than the list (8192 keys)
   reads the same sample, 8-key runs every 128 keys, and takes the largest
   key sharing the 24-bit prefix of its rank-256 smallest key with two
   12-bit LDS histograms. Past 131K keys the stride doubles to 256 and the
   rank halves to 128, so the first 8192 sampled keys stay in registers;
   past 262K keys the rest of the sample streams through each histogram in
   batches of 8192. About 4096 of the row's keys lie at or below the bound:
   2826-5270 on 8992 real GLM-5.3 decode rows of 186K-910K keys from every
   indexer layer (natural text and random-word prompts). The rank must stay
   large because a row's top keys cluster in position (recent tokens,
   repeated passages): doubling the stride without a cap, so a fixed-size
   sample takes ever fewer runs, kept fewer than topk keys on 0.4-1.8% of
   186K-246K-key rows with 4096 keys in 16-key runs, and on 5.6% of
   524K-910K-key rows with 8192 keys in 8-key runs. Each such row costs
   whole-row radix passes, which outweighed the kernel's gain end to end. Its
   first tile loads meanwhile.
3. **Listing.** A CTA streams its tiles (one prefetched), ranks the keys at
   or below the bound with one block scan and lists them with their
   positions in LDS (past 4095, directly to the row's list). No tile waits on
   a gather: once the tiles are done, one atomic reserves the CTA's places in
   the row's list and one block-table gather maps its positions to slots.
   The arrival atomic also sums the listed counts.
4. **Selection.** The last CTA to arrive loads the row's list (system-scope
   loads past the caches) and finds the k-th smallest key with 12-bit radix
   passes whose digits start at the highest bit where the least listed key
   and the bound differ, so the crowded candidates spread over the histogram
   (every listed key shares the bits above it); once at most 64 keys share
   the bits found so far they rank themselves in LDS. It emits the keys below
   the threshold and the tied ones that fit, and re-zeroes the counters.

Recovery, each in its own function:

- **Bound off the row** (fewer than `topk` keys listed, or more than the
  list holds): the last CTA runs 12/12/8-bit radix passes over the whole row
  (`_select_multi_cta_row`).
- **Excess ties** (`_emit_ties_in_listing_order`): the tied keys the two
  kernels pick, so a row selects alike on both sides of the 12-row
  threshold. They list a row's keys in the threshold's top-12-bit bucket by
  tiles of 64-key runs (a tile every n-th run), each tile its first chunk at
  its slots and the rest in an overflow list (taken here in tile order), and
  visit them in one compacted list or in groups of 16 tiles' chunks, then the
  overflow lists, each list in the rank order of its 4-key vectors. One read
  over those tiles records both orders for the tied keys and picks the
  first; rows with 4096 or more ties pick by three more radix reads. Real
  GLM-5.3 decode rows tie across the k-th place at 0.14% (8 of 5600 rows), so
  the extra read is rare.

### gfx950 DSA decode top-k in one launch

`gluon_glm5_index_topk_gfx950` (`monokernel/glm5/index_topk.py`) scores and
selects GLM-5.3's decode top-2048 in one launch, for one or two requests of 1-6
rows. `launch_dsa_decode_topk_gfx950` takes it when the shapes and formats fit
(`fits_index_topk`) and the slot order is `selection`, and the scorer with its
selection launches otherwise. The stages are written so that a layer launch can
host them.

#### Contract

- Inputs and scores are those of `gluon_dsa_decode_topk_standard_gfx950` with
  E4M3 queries, BF16 weights and 32 heads. A score that is not finite counts
  as the greatest finite one or, if it is not a number, as the lowest, so any
  input ends with distinct slots of the row's own keys.
- **Ties**: a higher score wins, and of equal scores the lower position in the
  request. A row's set depends neither on the other requests nor on where its
  pages lie. Two requests may share pages, as after a cached prefix. The scorer
  with its selection launches keeps the same keys except among those whose score
  equals the 2048th, where it takes them in its own listing order.
- The slots of a row come in an order that only the inputs decide, -1 after
  the last. Consumers must not expect an order of positions.
- Key counts, table widths and pool sizes are runtime values. The numbers of
  requests and of a request's rows each compile a variant. During warm-up the
  decode leaf compiles those of one and of two requests, at its batch's rows a
  request and at one (`warm_variants`): fewer requests may decode later, and a
  draft selects for one row a request after a prompt.
- The hand-off words persist by stream in the region of the other selections'
  workspaces. A launch leaves them zero.

Against the scorer with its selection launches it is faster for one request at
every measured length (1K to 1M random keys, at 1, 4 and 6 rows), and for two
requests of up to 250K keys each. From there to 450K keys each the two take
about the same time. At 1M keys each this one takes up to 12% longer: its tasks
compute the place of every key, where the scorer walks whole pages. The host
does not know the key counts, so no gate follows them. Three requests take the
scorer: with them only four rows a request gain, and only below 200K keys each.

#### Algorithm

A request of at most 2048 keys keeps them all: no task scores it, and its
selectors list its slots. Other requests take these steps.

1. **Deal.** 256 tasks, one a CU, score every request in turn. A task takes
   one key of each 256 consecutive positions, at a place that a hash turns
   from block to block. A row's best keys thus spread over the tasks like a
   random sample, about 8 a task, although they cluster by position and recur
   where the text repeats. A hash that is linear in the block, such as a
   multiplication, would send the best keys of some periods to few tasks.
2. **Score.** Page ids run four steps of 128 keys ahead, keys and their
   scales three, all as copies into LDS that wait for no query. The heads add
   up in FP32 with the scorer's bits.
3. **Cut.** Wave `r` cuts row `r` to its best 26-32 keys with one 64-bin
   histogram, alone and without a barrier, every four steps and at the end.
   The task sends the keys as `(score, position)` words, and with them the
   best key that it dropped.
4. **Select.** One task a row counts the listed keys in 512 bins over the
   range in which its own task's keys place the 2048th. The keys of better
   bins are in; those of the last bin, normally a dozen, rank against each
   other.

Recovery, each in its own function of `topk_select.py`:

- **A crowded last bin** (`_narrow`): it is split again by score and, once all
  of its keys have one score, by position. All keys equal take two passes.
- **A list that was too short** (`_complete`): a task's best dropped key
  belongs to the selection. The selector scores that task's keys for the row
  again. A row stays exact, but each such task takes about 20 us more, longer
  than the whole launch otherwise. With independent keys about 1 task in 10^7
  comes up short, and best keys that recur with a period come up short about as
  rarely (simulated for every period up to 20,000 positions, at 90K and 300K
  keys). Keys chosen against the deal can
  make a launch take 1 ms.

### gfx950 GLM-5.3 indexer layer front

`gluon_glm5_index_front_gfx950` (`monokernel/glm5/index_front.py`) is the first
launch of a GLM-5.3 decode layer that selects its own keys: from the layer
input to all that the selection and the sparse core read. The one-launch top-k
above and the core follow as launches of their own.

#### Contract

- **Input**: complete BF16 rows before the input norm, at most 12. Lengths,
  slots, positions and pool sizes are runtime values. The work depends on the
  number of rows alone, so two requests may have any two lengths.
- **Outputs for the selection**: the index queries, E4M3 with an FP32 scale a
  head, and the BF16 head weights, contiguous.
- **Output for the core**: the absorbed query, E4M3 `[rows, heads, 576]`.
- **Caches**: each row's key in the KV cache, and its index key with the scale
  in the index plane. A row whose slot is outside a cache writes nothing
  there, and a position outside the rotary table takes the nearest one.
- A row's results do not depend on the other rows. A row that is not finite
  leaves them as they are.
- The caller keeps the local words and the launch counters from one launch to
  the next, zero when made. Their contents belong together: a release must
  bring back both.

Every output is as near to FP64 math as the regular kernels' one, but the bits
differ, for the cached keys as well. Both paths write the same planes, so a
prefix that one stored serves the other.

#### Stages

The attention's stages up to the absorbed query (`attn_proj.py`) run beside
the index half (`index_proj.py`):

1. `ikw` projects the key and the head weights, 30 tasks, from the input times
   the norm's weight. The reciprocal RMS is not known yet and follows in `ik`.
   The partial sums are BF16 for the key, and FP32 for the head weights, which
   multiply every score.
2. `ik`, a task a row, writes the head weights and the index key: LayerNorm,
   rotation, codes and scale.
3. `iqb` is the attention's `qb` stage with the indexer's `wq_b`. It waits for
   the same q latents.
4. `iq` sums its slices, rotates them and writes the index query.

`qb` and `iqb` wait longest for the latents and have CTAs of their own. The
others share the rest: a CTA runs a stage of the key first and one of the
queries after it.

At TP4 a rank has twice the columns of `q_b`, and the two fill the grid. `qb`
then shares its CTAs with `abs` alone, which waits for it and ends last; the
other weights load on `iqb`'s CTAs. With the selection in the launch it is the
other way round: the score tasks wait for `iqb`, so the key's stages move to
`qb`'s CTAs.

### gfx950 GLM-5.3 indexer layer front with its selection

`gluon_glm5_index_select_gfx950` (`monokernel/glm5/index_select.py`) is the
front above and the one-launch top-k in a single launch, for the shapes that
the top-k serves: one or two requests of 1-6 rows. The sparse core follows as a
launch of its own. More requests, and the slot order `sorted`, take the front
and the regular selection.

#### Contract

- **Outputs**: every output of both launches, bit for bit, the index queries
  and head weights among them.
- **Rows**: the rows of a request are its last tokens. Row `t` of `chain` holds
  position `length - chain + t`, and its slot is that position's in the block
  table, or one outside the plane, which stores no key. The launch then scores
  what the plane holds there, as two launches would.
- **State**: the local words and launch counters of the front, and the hand-off
  words of the top-k, which every launch leaves zero. All three persist from
  one launch to the next and across a release.

#### What the merge changes

- **Early loads.** A CTA loads its first page ids at its start and its first
  three steps of keys after its last projection, before any query is there.
  Keys that come earlier compete with the weights and delay the query.
- **Words instead of memory.** `ik` and `iq` hand the head weights, codes and
  scales to all score tasks as words. A cache line of them has one writer: each
  store takes the line from every CTA that polls it.
- **New keys.** The bytes that a task loads for the launch's own keys can be
  those from before. `ik` sends the new keys as words, too. The task that the
  deal gives a new key waits for it with the queries and puts it over the
  loaded bytes. A selector that scores a task's keys again does the same,
  because it need not see memory that another CTA wrote in the same launch.
- **Order.** The absorption runs after the scoring: only the next launch reads
  the absorbed query. A launch whose requests all keep every key scores
  nothing, and its absorption does not wait for the index queries.

### gfx950 DSA prefill top-k

`launch_gluon_dsa_prefill_topk_fp8_rows_gfx950` scores FP8 or MXFP4 index-K
rows into FP32 logits, then selects request-relative top-k positions with
`_dsa_topk_indices`. The MXFP4-query scorer takes the first tile, most work
per program first, whose grid still gives every CU two programs: 16 query
rows against 2048-key chunks on four stages, then 1024-key chunks, then 8 rows
against 1024-key chunks; scores do not depend on the tile. When the logits
budget splits the query rows over several launches, the launches are even, so
none is a remainder too small to fill the GPU.

Prefill batches of 65536 to 4M columns and top-k up to 3072 that take the
one-workgroup plan run `_dsa_sampled_topk_kernel`, which reads each row about
once instead of the radix's three histogram passes plus the selection pass:

1. A threshold estimated from a sample of the row (the exact first 1024 and
   last 4096 keys and a 16-key line from each of 512 middle strides) passes
   about 3072 keys.
2. One pass appends the passing keys and their offsets to a 4096-entry LDS
   list, and an exact radix select of the list picks the top-k. A scan over
   the packed under/at-cutoff flags ranks the keys, so the selection follows
   the list, which follows the row tile by tile: neighbouring rows, which
   select mostly the same keys, list them in about the same order, which keeps
   the slot conversion's reads local.
3. A row whose list holds fewer than `topk` or more than 4096 keys takes the
   exact radix over the whole row, as do rows too short to sample, so the
   selection is exact. Which of the keys tied at the cutoff are chosen, and
   their order, is unspecified, as in the one-workgroup kernel.

The persistent radix kernel for long homogeneous rows takes its group count
per row and its row-metadata alignment at run time. Startup warmup
(`warm_variants`) compiles the scorer tiles, the sampled kernel when the top-k
allows it and every one-workgroup prefill plan at both residencies, and the
persistent kernel, so serving batches compile none of them. The logical top-k
(`gluon_dsa_logical_topk_gfx950`) takes the same `warm_variants`; KPool
prefill selection passes it under kernel warmup.

### gfx950 DCP candidate merge

`gluon_dsa_merge_candidates_gfx950` in `dsa/candidate_merge.py` is
`dsa_merge_candidates` in one launch: it selects each row's global top-k from
every KVP rank's gathered candidates without a `torch.topk`.

#### Contract

- Records are contiguous int32 `[ranks, rows, candidates, 2]` (position, FP32
  score bits) pairs in the all-gather's rank-major layout. The outputs are
  int32 `[rows, topk]` positions and `[rows]` counts.
- The selection is bit for bit `select_through_threshold` over an exact top-k,
  as in `triton_dsa_merge_candidates` and `cuda_dsa_merge_candidates`: every
  live candidate above the k-th largest live score, then the first tied ones
  in candidate order up to `topk`, written in candidate order and padded with
  -1. A negative position, a NaN or a `-inf` score makes a candidate not live;
  `+inf` is live, and both zeros tie.
- A row's `ranks * candidates`, rounded up to a power of two, stay in
  registers: at most 32768 (`merge_candidates_supported`). Larger merges keep
  the portable kernel. Rows are a runtime value, and record offsets are
  64-bit.

#### Algorithm

One program takes a row (8 warps, 16 past 16384 candidates, so each lane
holds at most 32) and loads each record as one 64-bit value;
the keys order larger scores first. Up to four 8-bit radix passes over the
live keys find the bucket holding the k-th smallest, k = min(live, topk), and
stop once that bucket is taken whole (keys spread over many exponents need
two). Then one block scan carries the running counts of the live keys below
the bucket and in it, packed in the two halves of an int32, which places each
kept candidate in candidate order.

- Histogram contention: a row's scores mostly share their sign and exponent,
  and runs of equal scores share every digit, so every pass's histogram keeps
  8 copies of each bucket, lane l adding to copy l % 8. All-equal rows then
  take ~20 us per row instead of ~57 us with one copy. The first pass adds
  zero for dead candidates to per-lane slots (unmasked atomics, no branch);
  later passes, where few keys usually still match, mask their atomics so a
  wave skips the instructions none of its lanes issue.
- Digit search: every wave reads the whole histogram, lane i holding buckets
  [4i, 4i + 4) with their copies, and finds the digit with in-lane sums and a
  DPP prefix sum (`wave_inclusive_sum_i32`), so a pass needs no cross-wave
  exchange. The first pass's total gives k. The four histograms (32 KiB) are
  zeroed once.
- Registers: 118 VGPRs for 32 candidates per lane, two 8-warp programs per
  CU. 64 per lane on 8 warps took 217 VGPRs and ran up to 14% slower.

### gfx950 KVP decode owned-page candidates

`gluon_dsa_row_bounded_candidates_gfx950` in `dsa/sparse_mla.py` selects
each row's top-k over the scores of the pages its KVP rank owns, compacted
from column 0, and returns them as `gather_index_candidates` would from the
selection's offsets: logical positions (the page's logical index times the
page size, plus the column within the page) and their scores, `-1` and
`-inf` where empty. For rows wider than the selected power-of-two top-k,
`_select_compact_candidates` uses this fused gather when given a scores
buffer or when selecting 2048 candidates, including MXFP4 prefill. With
no scores buffer it writes interleaved int32 positions and FP32 scores
directly into the records used for exchange. Rows requiring ascending
offsets keep their separate ordered selection.

`_dsa_oneblock_manual_radix_topk_kernel` assigns one workgroup per row.
For top-2048 candidates in aligned rows of whole four-score vectors, it
first tries two scans of the live scores. A 4096-bin histogram counts
ordered FP32 key prefixes. Each sign gets 2048 bins spanning 16 exponents around
unit magnitude, with the first and last 64 bins reserved for the tails.
Spreading tail scores across those bins limits contention on zeros. Each
interior bin identifies one exact 16-bit prefix. Two counters per bin
spread LDS updates while keeping room for two workgroups per CU.

If the cutoff bin is interior and holds at most 2048 scores, the second
scan packs each guaranteed winner and each cutoff-bin entry into LDS as
an FP32 score and an int32 column. Two 8-bit radix passes on the latter
entries resolve the exact cutoff. The kernel maps the winners to logical
pages and writes positions and scores directly, without rereading any
output offsets or logits. A crowded or tail bin takes the full radix
selection and in-place gather. It also handles unaligned rows and row
widths not divisible by four. Rows with at most 2048 live keys skip
selection at this top-k. Selection order and the choice among scores tied
at the cutoff remain unspecified.

### gfx950 KVP decode top-k gather-merge

`gluon_dsa_topk_gather_merge_gfx950` in `dsa/topk_gather_merge.py` gives
every KVP rank its owned share of a decode row's global top-2048 from every
rank's local candidate scores in one launch, instead of all-gathering every
rank's score plane and selecting from it with
`gluon_dsa_select_owned_from_gathered_gfx950`. Ranks exchange only the
scores near the cut through mailboxes in the Iris symmetric heap, which
`IrisTopkGatherMerge` in `tokenspeed-kernel` owns. K3.1's KVP decode takes it
at every row count where the ranks' packets together hold 2048 keys
(`packets_cover_topk`: eight ranks). Fewer ranks' packets send every long
row to the whole-row round below, which costs more than the gather, so
they keep the gathered selection.

#### Contract

- Every rank of a 2-, 4- or 8-rank group calls with the same rows (1 to
  512) and rider width, in one stream order. Each passes its FP32
  `[rows, 2048]` candidate scores (contiguous rows; NaN and `-inf` dead),
  their int32 logical positions, its int32 local page table (`-1` where it
  does not own the page) and every row's request.
- The output is bit for bit what `gluon_dsa_select_owned_from_gathered_gfx950`
  selects from the gathered scores: int32 `[rows, 2048]` local cache slots,
  the kept ones first in candidate order and `-1` after, and `[rows]` counts.
  Both zeros tie; ties at the k-th score go to the ranks in order and within
  a rank in candidate order.
- An optional rider (contiguous uint8 `[rows, width]`, `width` a multiple of
  4, such as the decode query) lands as every rank's in
  `[ranks, rows, width]`, as an all-gather lands it.
- The mailbox (`mailbox_words` int32 words) and the int32 `[2]` call counter
  are zeroed once; receivers restore every key word they read, so graph
  replays reuse them. Mailbox offsets are int32 words, so a mailbox must be
  smaller than 2 GiB. Rows are a runtime value, and row offsets into the
  scores, positions, slots and riders are 64-bit.

#### Algorithm

One 8-warp program per row. Both searches below bucket scores linearly
over their range, 2048 buckets from the largest live score to the smallest
finite one (+inf joins the first bucket). Key digits would crowd every score
near zero into a few buckets; a linear spread splits the scores near any
one key finely whatever their sign.

A rank's cut is the smallest key it does not push, so that at most a block
of keys (24 lines of 16 words, less a 4-word header) lies ahead of it: one
histogram pass over its spread scores finds the bucket of the
block-plus-first key, and every key in the buckets ahead of it goes. A few
outlying scores stretch the range and crowd the rest into few buckets, so
when that bucket leaves the block more than 32 keys short, a second pass
splits it by the spread's fraction into 2048 parts and the parts ahead of
that key's go too; packets then rarely miss the k-th key and take the
whole-row round below. A rank pushes one packet of one word per lane to
every rank: the header (cut, live count plus one and two arrival words),
then its keys ahead of the cut in candidate order. A mailbox word carries
data as its own ready signal (no key is zero), so receivers poll the data
itself.

Below the lowest cut every rank's keys have arrived. When at least 2048 keys
lie there, every rank finds the k-th key, the count above it and the ties
before its own from the packets alone; otherwise every rank pushes and reads
whole rows. All ranks decide from the same pushed words, so they take the
same path. A histogram pass over the spread scores finds the k-th key's
bucket, which usually holds a few keys: they are listed in LDS with their
tie counts (one, and whether their rank lies before or through this one)
packed in one word, and each listed key counts the listed keys below and
equal to it, 32 at a time; the one whose counts straddle the remaining
rank is the k-th. A bucket longer than 512 keys takes radix passes over
the keys' distances past its smallest instead. Each pass counts into its
own zeroed LDS histogram. A rank's candidates then keep every live one
below the k-th key and, only when this rank's ties straddle the quota, a
scan picks its first ties in candidate order.

A rider has no empty value, so a rank pushes it first and its packet after
every subgroup's stores complete; a receiver that sees the packet reads the
rider. Calls alternate between two mailbox stages by a per-rank call count,
which the last program to finish advances. A rank finishes a call only after
every peer pushed it, which follows that peer's previous call, so the stage
a call pushes into was restored one call earlier. Past 64 rows, row `r`
waits `2r` ticks of the 100 MHz realtime clock before pushing, so the rows'
packets do not land at once.

### gfx950 BF16 DSA decode splits

With BF16 query and KV, decode sizes the launch from the selected-key
capacity and the count of 16-head groups across its rows. The dense core
uses 32-key tiles with RoPE and 64-key tiles without RoPE. Widths of at
most eight tiles use one split. Larger widths use the occupancy rule,
up to 32 splits.
The core writes normalized FP32 partials and FP32 LSEs for these splits.
The plain and fused reducers merge in FP32, then round the latent to BF16.
The tuned 16-head schedule without RoPE keeps its split counts, BF16
partials and separate projection. A BF16 query over FP8 KV keeps its
original serving schedule.

Startup warms the dense core and each power-of-two reduction bucket that
serving can select. It also warms the fused projection's block shapes from
an eligible prefix when the largest decode batch projects separately.
DCP records keep their original split schedule and word layout. The
8-head BF16 record path with RoPE uses one split.

### gfx950 DSA decode records row kernel

`gluon_dsa_decode_dcp_records_row_gfx950` in `dsa/attention.py` serves
`launch_gluon_dsa_decode_dcp_records_gfx950` from 64 rows with FP8 queries
and cache, a 512-wide latent and a 64-wide rope, where the dense matrix core
would spend most of its time on split partials and their reduction.

#### Contract

- Inputs and outputs are the records launcher's: the KVP gather's rank-major
  query `[ranks, tokens, local_heads, 576]`, the dense FP8 cache and each
  row's top-k slots and length; the output is the int32
  `[ranks, tokens, local_heads, 257]` records (the head's BF16 output, then
  its LSE word).
- Head counts that do not divide by the program's (32 or 48) keep the dense
  core. Rows are a runtime value; each of the three tile configurations
  compiles once.
- The records launcher keeps the query and the records workspace under
  2 GiB, so their offsets stay int32. Cache keys load at uint32 offsets
  through a 2**32-byte buffer descriptor, and a cache spanning more takes
  64-bit pointers.

#### Algorithm

A program takes one row's 32 or 48 heads (padded to 32 or 64), with Q in
registers. It streams 32-key tiles through a two-deep LDS ring of async
copies, each tile's copy carrying the indices of the next tile, runs QK and
PV on FP8 MFMA with the waves over heads so that the online softmax stays
inside a wave, and writes the row's record and LSE directly, with no key
split and no reduction. Tiles follow rows of 96 heads on 256 CUs: three
32-head programs per row through 85 rows, two 48-head programs through 128,
three 32-head programs through 170, then 32-head programs of two waves.

### gfx950 DSA prefill top-k compile keys

A long prefill scores and selects in row tiles bounded by the logits
workspace, so per call the tile's row count, the logits width (the prefix)
and the row offset of each tile's slice of `row_starts`, `row_ends` and
`lens_out` all vary. None of them keys a compile once the startup warmup of
the selection kernels has run (see the prefill top-k above):

- The prefill scorers take the logits stride as a runtime value and do not
  specialize on the alignment of the row-bound slices.
- The one-block plan's tiles follow the logits width: four variants (up to
  90K columns, then compact finals of 4096, 8192 and 16384 columns), each
  warmed at both residencies. Decode, which is not warmed, launches
  `_dsa_oneblock_manual_radix_topk_kernel` with two resident workgroups per
  CU (`waves_per_eu=8`) whatever its row count: grids of at most one
  workgroup per CU lose little to the register bound.

### gfx950 DSA top-k in ascending position order

`gluon_dsa_decode_topk_standard_gfx950`,
`gluon_dsa_prefill_topk_standard_gfx950` and the multi-row prefill leaves
(`gluon_dsa_prefill_topk_fp8_rows_gfx950`,
`gluon_dsa_prefill_topk_mxfp4_rows_gfx950`) declare `slot_order`
`{"selection", "sorted"}`. Under `"sorted"` each row's selection is emitted in
ascending token position order (decode: global slots ordered by position;
prefill: request-relative positions ascending), the same set as `"selection"`.
The one exception is the decode leaf's
[one-launch top-k](#gfx950-dsa-decode-top-k-in-one-launch), which serves only
`"selection"` and can keep other keys of those tied at the cutoff.

- The trivial top-k (rows of at most `topk` candidates) already emits
  positions in order. Otherwise the selection kernels (multi-CTA, one-block,
  persistent) take `EMIT_POSITIONS` and write positions instead of slots, and
  `_dsa_sort_topk_kernel` (one 16-wave workgroup per row) rewrites the row in
  place: it sets one bit per selected position in an LDS bitmap of 2^18
  positions, counts each word's bits below it with a block scan, and stores
  each position's slot at its count of selected positions below it; longer
  rows take one bitmap segment per 2^18 positions. The block-table gather of
  the slots is issued before the ranking and waited on after it.
- One launch per call; rows, lengths and table widths are runtime values.

### gfx950 DSA top-k in FlashInfer's tie order

`gluon_dsa_decode_topk_flashinfer_gfx950` and
`gluon_dsa_prefill_topk_flashinfer_gfx950` (`dsa/flashinfer_topk.py`) are for
a model whose reference selects tied index scores in FlashInfer's order. A
caller gets them only when it requires the `flashinfer_tie_order` feature.
Every other caller keeps the leaves above. The workspaces, the selection
kernels and the decode scorer are those of the `standard` leaves. Prefill scores
with `gluon_dsa_prefill_topk_fp8_rows_gfx950`, whose programs share each key tile
across a block of query rows. Its score bits are those of the `standard` prefill
scorer where `softmax_scale` is a power of two. The launches set the
compile-time flag `FLASHINFER_TIES`, which gives each row one result, whatever
the plan, the batch size or the order in which workgroups arrive:

- The set is the top-k of the row's keys, the 32-bit order keys of the FP32
  scores: a negative score has all its bits inverted, and a positive one
  has its sign bit set. Thus `-0.0` ranks below `+0.0`, and the two zeros
  never tie, unlike in `torch.topk`.
- When more keys equal the k-th key than places remain, the tied keys fill
  the places in ascending `p % 1024`, then ascending `p`, where `p` is the
  offset of the key from the row start. For example, ties at offsets 1000
  and 1030 with one place left keep 1030 (1030 % 1024 = 6). In a row of at
  most 1024 keys, the ties of lowest offset fill the places. The row start
  is token 0 in decode and MTP verify rows, and `row_starts` in prefill and
  chunked prefill.
- This is the rule of FlashInfer v0.7.6.post1,
  `include/flashinfer/topk.cuh`, `DeterministicThreadStridedCollect` and
  `FilteredTopKTraits<float>::ToOrdered`: 1024 threads each read offsets
  `t, t + 1024, ...`, and a block exclusive scan orders their ties thread
  by thread. This matches FlashInfer's deterministic top-k with its default
  `tie_break` (NONE) on the fused page-table and ragged transforms. A
  deployment that sets an explicit tie-break (small or large) selects
  different keys.
- The order is ascending token position, padded with -1, for both slot
  orders. Decode gives global slots, and prefill gives request-relative
  positions.

How each part is deterministic:

- Each kernel counts the keys equal to its 32-bit threshold in its last
  radix pass. When they fit, it emits them all. When the last radix bucket
  holds at most 64 keys, the one-block and multi-CTA paths rank the whole
  bucket in LDS by key, then by the tie order (`_flashinfer_tie_order`), and
  emit the places that remain from it, excess ties included.
- Otherwise, when more keys tie than places remain, no tied key emits in
  the main pass. Instead one workgroup (the row's last to arrive, in the
  split kernels) reads the row in the tie order (offset 0 of each 1024-key
  block, then offset 1 of each, and so on) and emits the first ties that
  fit (`_emit_flashinfer_ties`). This read occurs only for such rows. Its walk
  limits a row to fewer than 2^30 keys.
- The trivial top-k (rows of at most `topk` candidates) emits positions in
  order. The other plans write positions, and the sort pass of the section
  above then rewrites each row. The sort is one more launch per call (about
  3-5 us at decode, 17-20 us for a 2048-row prefill chunk).

During startup, the decode leaf passes the configured request and context
bounds to selection. Selection compiles plans for the scorer's query length
and for the single query per request that a draft step can use after
prefill. Warmup includes both pointer alignments for the length slices
that mixed batches can shift. It launches no extra kernels and does not
allocate a selection workspace.

### DeepSeek V4.1 CSA2 index selection

CSA2 picks, for each query, the KV rows its sparse attention reads. The
`tokenspeed-kernel` adapter (`run_dsv41_csa2_index_topk`) owns query
preparation, validation and tiling, and runs two steps per query tile: a
scorer writes one row of FP32 logits per query, one per candidate column, and
a selector turns each row into that query's sorted list of logical KV row ids.
gfx950 runs both steps in Gluon. Its Full scorer is
`gluon_dsv41_index_grouped_gfx950` when the rows carry request ids,
`gluon_dsv41_index_qtile_gfx950` when all queries of a tile share one
page-table row, and otherwise `gluon_dsv41_index_topk_gfx950`; candidate rows
use `gluon_dsv41_index_candidates_gfx950`. Then
`gluon_dsv41_index_topk_select_gfx950` selects the rows. gfx1250 does the
same (`gluon_dsv41_index_qtile_gfx1250` for Full scoring,
`gluon_dsv41_index_topk_gfx1250` for candidate rows, then
`gluon_dsv41_index_topk_select_gfx1250`). gfx950 selects candidate blocks with
its row selector over 8-row block maxima, which the grouped scorer writes
(otherwise `gluon_dsv41_index_block_max_gfx950`); gfx1250 uses the portable
Triton radix select (`tokenspeed_kernel` `index_block_select`). Both scorers
take queries packed as MXFP4 values with one E8M0 scale per 32 values; the
adapter packs a call's queries once.

#### Contract

Visible lengths are bounded by the block table's row capacity in each consumer,
before narrowing int64 inputs to int32. The adapter passes dense raw lengths
without a separate clamp launch. Candidate-block selection uses the same table
bound, including when compact candidate logits have a smaller width, so forcing
the newest visible block preserves its logical position. The gfx950 and
gfx1250 scorers write every column the selections read, -inf where no row is
scored: each query's columns through the end of its last visible 8-row block
(block selection reads whole blocks), and every candidate column. Their
logits are therefore not pre-filled.
Histogram scratch is zeroed before its atomic sums.
The gfx950 and gfx1250 row selectors read live-width strides directly, including
broadcast limits and strided single-row tail tiles. Such tails retain their stride
after PyTorch `contiguous()`, so selection cannot require a unit limit stride.
Block selection suppresses scalar specialization only for the table bound.
Its existing scalar arguments retain their alignment information: removing that
information scalarizes vector score loads and regresses the measured Full
candidate-source path. Widths and strides still arrive as runtime integers;
model-fixed selection capacities retain the existing launch policy.

- Queries have 1..32 index heads of dimension 128 from one local or
  replicated shard, with FP32 head weights. The index cache uses 64-row,
  page-planar pages of 68-byte MXFP4 rows. Sharded heads, wider head counts
  and 132-byte FP8 index rows use portable Triton.
- Column `c` of a query's logits is logical row `c`, or
  `candidates[q, c // 8] * 8 + c % 8` when candidate blocks are given. Its
  logit is `sum_h w_h * relu(q_h . k_c)`; columns past the visible length,
  without a candidate, or on a missing or out-of-range page stay `-inf`.
- Row selection writes the logical ids of the `min(topk, width)` largest
  finite logits in ascending order, then -1, plus their count (the
  `select_rows_torch` contract). The Gluon selectors keep the lowest columns
  among equal-score boundary ties; the gfx1250 selector also ties `-0.0` with
  `+0.0`.
- Optional block selection keeps the best 8-row blocks by their maximum logit.
  A valid newest visible block remains eligible regardless of its score.
- Selection scores the configured page-table or candidate capacity without
  reading device lengths on the host. The query tile shrinks with that width
  to keep FP32 logits within 32 MiB (at most 256 queries at 32K rows, 64 at
  128K, and 8 at 1M). Score CTAs honor the caller's row-chunk bound up to the
  256-row tuned maximum. The gfx950 per-query scorer uses at most 64 columns
  per chunk (64 or fewer queries) or 128; in Full mode the chunk is a
  multiple of 32 or a divisor of 64, so a chunk never straddles a 64-row
  page. Its grid is bounded, and each CTA strides over the chunks of a
  capacity-wide row. The gfx1250 Full scorer rounds the chunk down to whole
  64-row pages and, with at least 32 CTA rows, scores two chunks per CTA;
  chunks below one page, and query planes that are not contiguous, use the
  per-query scorer.
- Full selection writes finite logits only for each query's visible rows, so
  row selection reads just that prefix of the capacity-wide row (the
  per-query visible length, read on device).
- On gfx950, Full rows with request ids and more rows than one tile holds
  (tiles of at least 12 rows) pack their logits: each row is its visible
  length rounded up to 64 long, in row order. A buffer of one tile holds a
  window of these rows, and each window scores and selects the rows that start
  in it. The window count covers capacity-wide rows, or the host bound
  `visible_total` from `new_index_metadata` when given, so the launches do not
  read device lengths. A bound below the rows' actual total leaves the
  selections of the rows past it undefined.
- The gfx950 row selector takes rows of fewer than 2**26 columns: it packs a
  row's key counts in 26-bit fields.
- Arena page strides are kept without copying the cache; a non-unit stride
  between page bytes, or a page stride that is not a multiple of 16 bytes, is
  normalized to contiguous storage before scoring.
- Launch metadata reports score-capacity FLOPs and estimated tensor traffic,
  also without reading device lengths.

#### Algorithm

The gfx950 scorers score 32-column key tiles: the 32 padded heads form two
16-head MFMA groups that share one loaded tile of MXFP4 key rows and scales,
scored with E2M1 scaled MFMA, then ReLU and the weighted head sum. Both are
compiled without FP contraction, so they produce the same bits.

- The shared-table scorer runs one program per four queries and chunk of up
  to 256 columns. A 32-row tile never crosses a 64-row page, so each tile
  needs one scalar page lookup, and the next tile loads before the current
  tile's MFMAs.
- The per-query scorer runs one program per query and grid split. In Full
  mode each tile also takes one scalar page lookup; with candidates it maps
  columns to pages through the candidate ids and page table. Two tiles are in
  flight. A chunk bound that is not a multiple of 32 masks its last tile.
- The grouped scorer scores groups of 6 consecutive rows over 64-key tiles.
  Rows of a group with the same request id share the first such row's page
  table, so each key tile is read once for them. A group scans the tiles up to
  its widest row's visible end. The grid is the resident waves, and the
  programs split the groups' tiles, in group order, into shares within a tile
  of each other; a share can span groups. When the select needs them, it also
  writes the 8-key block maxima (three DPP maxima a tile).
- The candidate scorer runs about three programs a CU over each row's
  candidate tiles of 8 blocks.

The gfx1250 scorers use E2M1 scaled wave32 WMMA with the 32 heads on the M
axis. The non-transposed result layout keeps a key column's head partials in
one lane pair, so the weighted head sum is in-lane plus one cross-lane add,
and the four warps split each 64-column tile without loading each other's
keys.

- The Full scorer reads one 64-row page per tile: a CTA loads its chunk's
  page ids once into registers, so key loads never wait on a table read, and
  keeps two tiles in flight. Two queries that share a broadcast table row
  stack on the M axis and share each key tile; per-query tables (decode) use
  one query per CTA.
- The candidate scorer maps columns to pages through the candidate ids and
  page table. It scores its whole chunk as one tile, so the dependent id,
  page and key loads are issued once per CTA.

The gfx950 selector reads each row's live width only. In calls of fewer than
256 rows, rows of at most 16K columns (16 a lane) select from registers, with
4, 8 or 16 warps by the widest row; block maxima of wider rows select in
LDS. When the CUs
hold at least 4 parts of each row, wider rows split by their live width into
parts (`select_parts_gfx950`): each part selects its top-k and writes its
picks' logits, and one merge launch selects from the parts' picks, with as few
warps as hold them. Otherwise the selector runs one workgroup per query in
LDS and reads the row twice:

1. A histogram of the top 11 key bits finds the pivot digit of the K-th
   largest logit.
2. Each warp scans its own contiguous columns and appends, in column order,
   every key at or above the pivot digit to its LDS region.

The regions in warp order are in column order, so the exact threshold (one or
two more digits, from LDS), the lowest-column boundary ties, and the output
order follow without another row read or a sort. If a region overflows, each
warp's exact count gives contiguous column-ordered offsets and a third pass
rewrites the keys; if the pivot digit alone is too large, a second histogram
pass first refines it to 22 bits. Only when the 22-bit boundary bin still
does not fit does the selector fall back to a three-pass MSD radix select and
a column-order compaction. Candidate columns map to logical rows; their picks
are ranked when the candidate list is not ascending.

The gfx1250 selector runs the same passes on sixteen 32-lane waves, so each
workgroup keeps 512 lanes and the 2048-bin histograms.

Block selection takes the maximum logit of each 8-row block, forces the
newest visible block to `+inf`, and keeps the top blocks in ascending order.
On gfx950 the grouped scorer (or one kernel) writes the visible block maxima
and the gfx950 row selector picks up to 2048 blocks. Some rows select within
their best blocks, which hold every top-k row for finite scores: a candidate
source with more blocks than top-k within its candidate blocks, and a Full row
without blocks wider than `16 * topk` columns within its best `topk + 1`
blocks (the forced newest block takes one more). Outside packed windows, such
a Full row selects directly in tiles of more than 512 rows or when its select
splits into at least 5 parts. The block select also gathers the picked blocks'
logits in the same launch in packed windows and, outside them, for at most 64
rows when it does not split; otherwise a gather kernel does. The portable
Triton block select runs one program per query: it reads only the visible
blocks, runs a four-pass MSD radix select (8 key bits per pass), and emits the
picks in block order, so no sort is needed.

### gfx950 DeepSeek V4.1 selected attention

`gluon_dsv41_selected_attention_gfx950` reads the page-planar SWA
(E4M3 values, E8M0 per 32) and global (E2M1 values, E4M3 per 16) caches
directly and runs one online softmax over both segments with a single sink.
Dense-workspace prefill calls are forwarded to `dsv41_dense_prefill`.

#### Contract

- BF16 queries `(tokens, heads, 512)`, any head count; FP32 sinks. Caches are
  uint8 `[pages, 64, 528]` / `[pages, 64, 288]` views with contiguous page
  bytes and 16-byte aligned page strides (arena padding allowed).
- Slots and lengths follow `dsv41.selected_attention`: holes, out-of-range
  slots and positions past the length are skipped; empty selections write 0.
- Grid, split count and workspace depend only on tensor shapes; nothing reads
  device lengths on the host, and the token count is never a compile key.

#### Algorithm

A four-wave workgroup owns one query row, up to 64 heads and a contiguous share
of the row's 64-row tiles (SWA tiles, then global tiles). Each wave owns 16
rows of a tile: a lane loads a quarter of its row and, per 128-dim chunk,
dequantizes it with the CDNA4 scaled conversions (`v_cvt_scalef32_pk_bf16_fp8`;
E2M1 through `v_cvt_scalef32_pk_f32_fp4` times the exact FP32 E4M3 scale) and
runs QK on it from registers (16x16x32 BF16 MFMA). Q and K share one
permutation of the head dims, so the loaded bytes are already the QK operand.
The chunk also goes to LDS, from which each wave reads V for its 128 head dims.
Invalid rows read a per-device zero row instead of their slot. Slots are
prefetched two tiles ahead and rows one tile ahead. Zero-query heads (the
64/128-head padding of other layouts) run the same path: their scores are all
zero.

The main kernel fits two workgroups per CU. While `tokens * head_blocks` is
below 256, rows are split over up to 16 workgroups that store FP32
`(max, sum)` and BF16 `P @ V` partials.
`gluon_dsv41_selected_attention_reduce_gfx950` merges them in a fixed order
and adds the sink once; each of its workgroups owns one token, 16 heads and a
64-dim slice, so the merge of a small batch still spreads over many CUs.

### gfx1250 DeepSeek V4.1 selected attention

`gluon_dsv41_selected_attention_gfx1250` and its reduce kernel follow the
gfx950 contract and split above. The decode layout pads queries to 64/128
heads with zero rows. A 16-head group whose query is all zero scores exactly
zero, so its output is `row_sum(V) * e^-m / (count * e^-m + e^(sink - m))`
with `m = max(sink, 0)`: such groups skip the score and PV passes, and one
all-ones WMMA per tile accumulates the V row sum for all of them. QK and PV use
16x16x32 BF16 WMMA. Rows are dequantized with the CDNA5 `scaled_upcast` at a
unit scale and then multiplied by the block scale: the E8M0 SWA scale as an
exact BF16 power of two, the E4M3 global scale as BF16. V is read from LDS
only after QK, so the K and V operands are never live together.

Unlike gfx950, each split stores its `P @ V` partial in FP16, normalized by
the split's own denominator, which bounds it by the largest value row.
Zero-query groups still store only the row sum and count, but the reduce
applies the single-split closed form to their totals instead of merging
splits.

A workgroup stages its slots in LDS, resolving each position's gather row (-1
when unusable) in one pass, since TDM takes row indices in SGPRs. Its tiles
then run through a two-deep LDS ring: while one tile is dequantized, a TDM
gather fetches the next tile's value rows and an async copy its scales.
Prefetching rows into registers instead was slower: it doubled the live rows.
The gathers view a cache as rows of a page's value bytes (512 SWA, 256
global) with int32 row indices, so page strides must be whole such rows, as
the arena plan aligns them, and a cache spans at most 2^31 rows. Invalid rows
gather as zero values while their scale copies read row 0, so a cache needs at
least one page; the dequant reads NaN scale bytes as tiny or zero, so those
rows stay zero even over unwritten memory.

Tiles dequantize from the ring straight into the QK operand layout, which
reads 16 value rows at once, so the ring pads every 256 bytes of a row by 8
to keep them off shared banks; the BF16 tile in LDS only feeds the
transposed PV read.
SWA and global tiles share the ring, so a workgroup takes 146 KiB of LDS, two
fit on a CU and rows split until the grid reaches 512 workgroups. The
zero-query check, the staged slot rows and the reduce's splits load clamped
rather than masked, since a row mask becomes a branch and a full wait around
each load. Outputs and partials store straight from the WMMA layout. The
reduce loads all splits at once; its width depends only on the slot widths,
so batch size never recompiles it.

The launch differs from gfx950 in two ways. Small batches give each
workgroup one or two 16-head groups instead of four while rows x head blocks
x tiles stays within 640. That re-reads each selected row once per head
block in exchange for more parallel workgroups, so the token count picks one
of three compiled head-group widths. A split also covers at least two tiles,
so SWA-only calls, which have two tiles, never split.

`gluon_dsv41_selected_attention_rope_gfx1250` serves
`dsv41_selected_attention_rope`. The split reduction rotates the RoPE tail of
each output row back with the FP32 inverse table at the row's position before
its store, so the unrotated output never reaches memory. Unlike gfx950, rows
that do not split (from about 129 decode rows) rotate after the main kernel,
in `gluon_dsv41_output_rope_gfx1250`, because rotating in its epilogue cost
that register-heavy kernel 7 us at 129 and 192 rows. That pass covers 16
heads per program and loads even and odd dims separately, so the rotation
needs no lane swap; it costs no more than `rope_inplace` over the real heads.

### gfx1151 QSA sparse attention

`gluon_qsa_sparse_attention_gfx1151` serves BF16 Q, K and V with 256 channels
per head and 1 to 16 query heads per KV head. Head dimensions and each row
of physical slots must be contiguous. The head and row strides can otherwise
vary. The registration leaves FP8 and FP4 caches on the portable path.

Four waves process a row, KV head and split. They stage Q in LDS and read it
128 channels at a time to limit register pressure. Pairs of waves compute
the two 16-slot halves of each score tile with RDNA 3 WMMA. The kernel
redistributes the scores before softmax to match the portable reduction
order, then partitions the value channels across the four waves.

A tile without a positive slot contributes no probability mass or values.
Skipping it saves both KV gathers and both matrix products. Each tile is
checked independently, since the causal suffix may follow an empty tile.
In a partially valid tile, masked lanes read finite slot 1. Slot 0 may hold
NaNs. Empty rows return zeros. The split boundaries, 32-slot tile order,
BF16 probability rounding and FP32 split merge follow the Triton path.
For split rows, one wave per query head finds the maximum log-sum-exp
across splits in parallel. It then accumulates the partials in split
order before writing the contiguous BF16 result.

### gfx950 QSA sparse attention

`gluon_qsa_sparse_attention_gfx950` serves `qsa_sparse_attention`: each query
row attends to its own list of physical KV-cache slots (Qwen3.8 QSA selects
2051 per row).

#### Contract

- BF16 queries `(tokens, q_heads, head_dim)`; BF16 or FP8 E4M3 caches
  `(slots, kv_heads, head_dim)` of any size with contiguous, 16-byte aligned
  head rows; `head_dim` and `value_head_dim` in {128, 256}; any GQA group
  (blocks of 16 query heads, or 8 for row pairs).
- int32 `selected_slots (tokens, width)`, any column order: slots `<= 0` are
  ignored (slot 0 may hold NaN), rows without a valid slot return zeros.
  Scalar FP8 `k_scale` / `v_scale`. Consecutive rows that select the same slots
  in the same order, as a request's verify rows do with the indexer's
  increasing block ids, cost less (row pairs below); other orders are correct
  and cost the same as unrelated rows.
- Grid and split count depend only on tensor shapes; the token count is never
  a compile key. The compile-time variants are the row-pair flag, the split
  flag and the power-of-two bucket of the split count (merge kernel).

#### Algorithm

A one-wave workgroup owns one row, up to 16 query heads of one KV head (the
MFMA M dimension) and a share of the row's slots. It first compacts the row's
valid slots to the front of LDS lists (prefix sum and scatter; the
power-of-two head of the row and its short tail each get a list), so invalid
columns, such as the unselected middle of a short context, cost neither
gathers nor MFMAs. Each 16-slot tile's K and V rows are gathered as 32-bit
words, 16 bytes a lane with consecutive lanes on one cache row, so every load
instruction reads whole 128-byte lines; the next tile's gathers are issued
before the current one is consumed. Launches whose requests have at most 16
rows gather non-temporally (`.cg`, bypassing the vector L1): no CU reuses a
gathered row, and with L1 tag handling in the path gathers from distinct
requests ran at 2.5 TB/s; without it they run 1.8 times faster. The rows of
one request select overlapping slots, though, so a request with many rows
re-reads the cache rows it gathers, and non-temporal loads keep them out of
the caches its later rows would hit. By rows per request, non-temporal
against cached gathers (MI350X, 20k-token contexts, 256 to 4096 rows, cold
cache): 1.13-1.66x faster at 1, 1.05-1.5x at 4, the same at 16, 6-10% slower
at 64, 12-19% at 256 and 20-37% from 1024, whatever the number of requests.
The launcher bounds a request's rows by `max_seqlen_q` on decode calls and
by the row count on prefill calls (`max_seqlen_q` None; the request bounds
are on device), so a prefill of many few-row requests gathers cached, up to
12% slower than it could (256 requests of 4 rows). The registration carries
the `qsa_sparse_metadata` feature only so that `qsa_sparse_attention` hands
it `max_seqlen_q` as given; it ignores the metadata.
The tile then passes through per-wave LDS
buffers into the MFMA operands: K is read back in the 16x16x32 B-operand
layout, V with `ds_read_b64_tr_b8` transposed reads for the 16x16x16 PV MFMA.
Gathering K straight into the B-operand layout instead touched 16 lines per
load instruction with 32 bytes of each, which bounded the whole kernel by the
load pipe (identical, L2-resident selections ran no faster than random ones);
carrying the gathered FP8 values as words avoids unpacking and repacking bytes
across the loop. Gathers use 64-bit pointers, since serving caches exceed the
2 GiB reach of buffer loads; lanes past the valid slots read slot 1, so no
gather is predicated. Q stays in registers as the QK A operand, and LDS (17 KB,
34 KB for pairs) no longer limits occupancy below the two waves per SIMD that
VGPRs allow.

Row pairs. The verify rows of one request select nearly the same slots, and
rows on different workgroups share no L2 hits even when pinned to one XCD
(measured hit rate 8% with the rows of a request on one XCD, 128 resident
workgroups per XCD): every row re-read the whole list from HBM, so the kernel
ran at the gathered-byte rate, not the unique-byte rate. For GQA groups of at
most 8 heads, with `max_seqlen_q` not 1 and from 512 (row, KV head) programs
(64 verify requests of two KV heads), a workgroup takes two consecutive rows
and stacks their query heads in the 16 MFMA rows. It compacts both lists, finds
the length of their common compacted prefix, and walks the tiles of that
prefix once with both rows' heads, then the two rows' remaining tiles
alternately (so overlapping rows of different pairs keep reading the same lines
at the same time and share L2), masking the other row's heads in the scores.
Rows that share nothing walk the same number of tiles as unpaired rows.
Below 512 programs
pairing measured slower, because a pair doubles the prologue and the rows' tiles
no longer overlap in time with their neighbours' (+14% to +42% at 8 and 16
requests), and in long contexts whose rows select unrelated slots it costs
up to 5% (7% before the alternation); the short-context verify cells it
targets gain 27% to 45%.

Batches with fewer than 1024 workgroups (four per CU) split the compacted
tiles over up to 32 workgroups that store FP32 partials and base-2 LSE;
`gluon_qsa_sparse_attention_merge_gfx950` merges all splits of a (row, head)
in one pass, with its split dimension padded to the next power of two. The
split count rounds down, so a grid never spills into a mostly idle second round
of workgroups; splitting further toward the eight workgroups per CU that stay
resident measured slower, with or without pairs: the gathers are bound by
memory traffic, and each extra split adds a compaction, its partials and merge
work.

### gfx950 QSA indexer

The `qsa_block_scores` and `qsa_block_topk_select` ops, which the `logits`
algorithm of `qwen4_exp_qsa_block_topk` composes, and the `qsa_block_topk_stream`
op select these Gluon kernels on gfx950. They return the same blocks as the
portable Triton registrations up to ties and near-ties at the threshold (the
FP32 head sums associate differently); the selected ids come out in
increasing order rather than by score.

- `gluon_qsa_block_scores_gfx950` writes `sum_h relu(q_h . k)` for each valid
  compressed block below each row's `complete_blocks`, leaving the tail
  unwritten. Each request run stops at its current maximum frontier.
  - A program owns 16 query rows (large batches), 4 rows, or 1 row (one row
    per request, zero heads filling the MFMA rows); their index heads form
    the MFMA M dimension. A row's heads are summed within the lane in a fixed
    order, so scores do not depend on the tile. Programs go round-robin to
    the XCDs so a split's key tiles stay in one L2; a tile spanning requests
    scores one request run at a time, so ragged batches need no grouping.
  - A program stages its next tiles' cache slots in LDS and copies each
    tile's keys straight to LDS with asynchronous 16-byte copies, one tile
    ahead of the MFMA. Copies are unmasked (dead slots read slot 0 and are
    never stored) to keep the wait counts static, and a tile's scores are
    stored one iteration late with masked buffer stores, because gfx950
    counts stores and loads on one counter.
  - Keys are gathered with 64-bit pointers (the compressed cache may exceed
    2 GiB) from 32-bit slot ids; key rows must be 16-byte aligned. Page ids,
    request ids and complete-block counts accept int32 or int64. Query and
    page-table buffers must fit within 2 GiB; their buffer-load offsets and a
    tile's score-store offsets remain 32-bit.
- `gluon_qsa_block_topk_select_gfx950` selects the `topk` largest finite
  scores of a row in one program (8 warps, or 4 for large batches):
  1. The `topk`-th largest maximum of small groups of consecutive scores
     bounds the `topk`-th score from below; an LDS histogram over buckets of
     the positive floats (the 11 bits below the sign) finds that bound's
     bucket edge. Negative values share the last bucket with zero.
  2. Scores at or above the bound are compacted, in column order, into a
     4032-entry LDS list.
  3. 8-bit radix passes over the list find the threshold, stopping once the
     threshold bucket is taken whole.
  4. The ids above the threshold and the first ids equal to it are written in
     increasing column order (ties keep the smaller id, like the portable
     selection).

  When the live prefix fits in `topk`, a single prefix sum compacts eligible
  column ids and pads the tail with `-1`, skipping the histogram and ranking.
  Longer prefixes that fit in the ranking tile (`max(4096, 2 * topk)`
  columns) start at step 3 with the scores in registers and their column
  offsets as ids. The first radix pass counts eligible scores for padding.
  Rows whose candidates overflow the list (many equal scores) take four
  8-bit radix passes over the whole row instead. `-inf` and NaN scores are
  never selected. Supplied per-row lengths bound every load; columns beyond
  them may be uninitialized, and `None` scans the full row. No constexpr
  depends on the score width; the batch picks one of two warp counts.
  Below 256 rows, where each row's program streams its scores alone, the
  histogram pass reads four groups (64 bytes) per lane and iteration: a
  quarter of the iterations and LDS barriers, which cut a 32K-column row by
  about a fifth. Larger batches keep one group, as the extra registers would
  cost them programs in flight.
- Chunked selection of long rows. One program per row reads a row at the
  rate one CU keeps in flight (about 14 GB/s): a 1M-token decode step (4 rows
  of 260k scores) took 80 us on 4 CUs. Batches of at most 16 rows (verify
  steps of up to 4 requests, drafts of up to 16) whose score width exceeds
  32768 columns (decode graphs sized for long contexts) add two passes over
  `(row, chunk)` programs, the chunk count derived from the row count and the
  width (`_select_chunks`: about 1024 programs, chunks of at least 4096
  columns, at most 256 a row), each row's live prefix split into equal
  chunks on device:
  - `gluon_qsa_block_topk_select_histogram_gfx950` histograms its chunk's
    group maxima (step 1's digits) in LDS and stores the band of bins from
    its first nonzero one to its own `topk`-th group maximum's, with the
    band's ends and its live group count. The row's `topk`-th group maximum
    is at least every chunk's own, so its digit lies in every band.
  - `gluon_qsa_block_topk_select_compact_gfx950` sums the bands of the row's
    chunks over their common range, which gives step 1's bound exactly, and
    compacts its chunk's scores at or above the bound, in column order, into
    its slab of global scratch, with their count.
  - The one-program kernel then takes, for rows longer than 32768 columns,
    the chunks' candidates concatenated in chunk order as its list (the same
    list step 2 builds), and continues with steps 3 and 4 or the recovery;
    shorter rows of the same call run the one-program selection. The selected
    ids, their order and ties are those of the one-program selection (bit
    for bit on every dumped decode selection and the test rows).
  No atomics and no zero-filled buffer: per call, the bands (8 KB per chunk),
  the candidate slabs and the counts. A row of 260k scores: passes 4.7 + 7.4
  us, list and write 8.4 us (vs 77-80 us); in a replayed graph 1M x 4 rows 85
  -> 30 us, 512k x 8 rows 51 -> 31 us, 128k x 32 rows (32k columns: one
  program) 25 us both ways. A graph whose rows are all short still runs the
  two passes nearly empty: 7-8 us a call (16.5 -> 24.2 us at 8 rows of 400
  scores), about 0.1 ms of a 5-6 ms decode cycle at 1 to 4 requests (13
  calls) and 0.02 ms from 5 to 16 (the 3 draft calls), hence the 16-row
  limit. In servers (CUDA graphs, BF16, decode
  cycle averaged over two GPU-rotated rounds), chunking verify steps of 8
  requests (32 rows) cost 0.10 ms at 8k tokens (6.94 -> 7.04 ms) and 0.24 ms
  at 128k (rows of 32k scores, selected whole), and gained 0.08 ms at 512k:
  not worth it. One request at 1M tokens: 6.22 -> 5.61 ms a cycle. Larger
  batches' rows are also bounded by the KV pool (64 requests: 29k columns),
  and one program per row fills more of the GPU (512 rows: two chunks a row
  measured 8% slower).
- `launch_gluon_qsa_block_topk_stream_gfx950` (the `qsa_block_topk_stream`
  registration) scores and selects row chunks in one reusable buffer bounded
  by `max_partial_bytes`. The budget must cover at least one FP32 row.
  Large batches with long rows can store just the high 16 bits of each
  nonnegative score's magnitude, giving zeros and invalid scores distinct
  codes. This fits up to twice as many rows in the same budget.
  - Each prefix covers a disjoint score interval. The group maxima and
    radix passes find the interval containing the last selected score.
    Only an interval taken in part needs the remaining 15 bits. The
    selector recomputes those scores with the same MFMA and head reduction.
  - If the shared candidate list overflows, the selector reuses the
    score row for the low bits. The output IDs and tie order match full
    FP32 selection in both cases. Many equal or nearly equal positive
    scores at the cutoff can require rescoring the entire row and make
    streaming slower. Zeros and infinities need no refinement.

### gfx1250 MLA decode

`gluon_mla_decode_gfx1250` computes absorbed MLA decode over a paged cache,
one query token per sequence. The projected-value variant fuses the value
projection and optional sigmoid gate into its split merge.

#### Contract

- Queries are `(batch, 1, heads, 576)` (512 latent plus 64 RoPE dimensions)
  and the cache is a contiguous `(pages, 64, 1, 576)` of the same dtype: FP16,
  BF16, FP8 E4M3, or FP8 E5M2. The page table and cache lengths are int32.
  `logit_cap` is unsupported, and the projected-value variant is FP8 only.
- The output is BF16 `(batch, 1, heads, 512)`, with an optional log-sum-exp
  in natural-log units. The projected-value variant writes BF16
  `(batch, heads * 128)` instead.

#### Algorithm

Each workgroup owns one sequence, a block of up to 16 query heads, and one
split of the keys, and walks one 64-key page per tile. TDM
loads the latent and RoPE parts of each page into LDS as two loads. The
splits write FP32 partials that a second kernel merges. Each merge program
owns 128 latent columns of one token and head, so even a single request
spreads its merge over many programs. It streams up to 64 splits per step
straight into registers, stopping at the last split that holds keys, and
reduces across warps once at the end, so a few dependent loads cover even
the largest split count and the merge has no split-count limit. The split
count follows the query-block decode's rule below for blocks of up to 32
rows.

The QK product spreads 16-row tiles over warps and the PV product spreads
latent columns. A 16-row block is a single row tile, so 16-bit inputs use two
warps that each compute all of it, while FP8 inputs use four warps that split
its keys instead (`KEYS_SPLIT`): each warp loads and multiplies only its 16
keys of every tile, and keeps per-key exponent sums that the split adds up
once at the end. When QK really spans several warps, each tile hands the
probabilities and rescale factors to every warp through two small LDS buffers
behind a single barrier; that barrier also orders the tile's last LDS reads
before the TDM load that reuses its slot.

16-bit inputs load each tile into one LDS slot and wait for it before the
math. FP8 inputs use two slots: the next tile's page index and its two TDM
loads go out before the current tile's math, and each split issues its first
tile before loading the queries. The loop unrolls by two so each slot index
is a compile-time constant; waiting until two loads remain then leaves the
other slot's loads in flight. FP8 programs compile for two waves per SIMD
only when the grid holds more programs than CUs; otherwise one wave per SIMD
leaves the whole register file to one program.

### gfx1250 MLA query-block decode

`gluon_mla_decode_query_blocks_gfx1250` decodes 2–16 causal queries per
request, such as an EAGLE3 verify step, reading each KV tile once for all of a
request's queries. It is selected for `mla_decode_with_kvcache` requests with
queries blocked on the query axis. Its projected-value variant,
`gluon_mla_decode_query_blocks_projected_value_gfx1250`, fuses the value
projection and optional sigmoid gate into the split merge for up to four FP8
requests of up to four queries.

#### Contract

- Queries are `(requests, queries, heads, 576)` with 2 to 16 queries and 1 to
  128 heads, and a contiguous last dimension. The cache is a contiguous
  `(pages, 64, 1, 576)` of the same dtype: FP16, BF16, FP8 E4M3, or FP8 E5M2.
  `logit_cap` is unsupported.
- The page table is int32 `(requests, pages)` with a unit inner stride, one
  row per request. Cache lengths are a contiguous int32 `(requests,)`, at
  least `queries` each, and include every query of the block: query `j` sees
  `cache_seqlens - queries + j + 1` tokens.
- The output is BF16 `(requests, queries, heads, 512)`, with an optional FP32
  log-sum-exp `(requests, queries, heads)` in natural-log units. The
  projected-value variant takes BF16 `(heads, 512, 128)` value weights and
  writes BF16 `(requests * queries, heads * 128)`.

#### Algorithm

The query-block decode reuses the flattened decode's scan and merge kernels.
Each request's queries start at `request * queries`, so no query-start
metadata is read. A program holds every head of a block of whole queries in
16, 32, or 64 rows, the smallest that covers `queries * heads`. More than 64
rows split the block by query; more than 64 heads split it by head. FP8
blocks also halve by query while even 128 splits would leave CUs idle: Kimi
K3 verify at one request (4 queries of 12 heads) runs as two 32-row halves,
each reading the request's KV, which at one request is far from the
bandwidth limit. Each KV tile the program loads serves all of its rows, and
per-query lengths apply the causal mask within the block. FP8 blocks of up to
32 rows use four warps that split QK by keys as in the flattened decode;
16-bit blocks of 16 rows use two warps, and other blocks four. FP8
double-buffers its TDM loads as in the flattened decode.

The KV split count first spreads the programs over every CU. A 64-row FP8
program needs a whole CU's registers: two squeezed onto one CU
(`waves_per_eu=2`) each run slower than the extra splits gain, so these
programs stop at one per CU and compile for one wave per SIMD. Smaller and
16-bit blocks keep doubling the splits toward two programs per CU while each
split still walks at least 12 pages of `max_seqlen_k`; shorter splits spend
more on their prologue and partials than they save. The count is a power of
two of at most 128. A query that sees no key in a split stores a
negative-infinity maximum, so the merge skips that split without producing
NaN. The splits store their partials in BF16, halving the partial traffic
that at 32 or more splits otherwise reaches a fifth of the KV bytes. The
page-table stride and the request and token counts are runtime arguments, so
batch sizes that keep the split count reuse one binary.

The projected-value merge runs the latent merge's programs, one per token,
head and 128 latent columns. Each also multiplies its BF16 latent slice by
the matching 128 rows of the head's value weight and publishes an FP32
partial; the last of a row's four programs, found by an arrival counter, adds
the partials in a fixed order, rounds to BF16, applies the gate and rezeroes
the counter. The partials go through `.cg` stores and loads, which work at
device scope, so a relaxed counter bump after the stores drain is enough;
every program loads the gate before the bump so the last arrival does not
wait for it. Past 16 rows every row reloads its weight slice, and the latent
merge followed by the batched projection GEMM is faster.

### gfx950 MLA prefill

Two kernels compute dense, non-absorbed MLA prefill attention over ragged
sequences, `gluon_mla_prefill_gfx950` and `gluon_mla_prefill_8wave_gfx950`.
The 8-wave kernel handles 16-bit inputs as well, but the package registers it
for FP8 only for now.

#### Contract

- Queries are `(tokens, heads, 192)` and keys are `(tokens, kv_heads, 192)`
  (128 no-PE plus 64 RoPE dimensions); values are `(tokens, kv_heads, 128)`,
  all FP16, BF16, FP8 E4M3, or FP8 E5M2 with one shared dtype and a contiguous
  last dimension. Query heads must be a multiple of KV heads.
- `cu_seqlens_q` and `cu_seqlens_kv` delimit the sequences. Causal masking
  aligns each query block to the end of its keys. `logit_cap` is unsupported.
- The output may be any caller-owned floating dtype with a contiguous last
  dimension; the optional log-sum-exp is FP32 in natural-log units.
- For FP8 inputs the 8-wave kernel requires `avg_kv_len_min=1024`: at least
  1024 key tokens per sequence on average, measured on Kimi-K3 prefill shapes.
  Selection rounds the average down to a power of two to bound its cache;
  this preserves the 1024-token cutoff exactly, including ragged batches.
- Both launch a persistent grid of 512 workgroups. Batch sizes, sequence
  lengths, and scheduler slots are runtime values, so varying ragged batches
  reuse the warmed binaries.
- Low-level launchers require explicit `is_causal`, `logit_cap`, and
  `return_lse`. `seq_lens_kv` and `max_seqlen_kv` are redundant hints that must
  agree with the authoritative `cu_seqlens_kv` lengths.
- Both share launch metadata that reports attention FLOPs and each tensor's
  bytes once without reading device-resident sequence lengths: FLOPs assume
  every sequence has the batch's average query and key length.

#### Algorithm

All paths use base-2 online softmax. `gluon_mla_prefill_gfx950` runs 16-bit
inputs with four wave64s over 128-row query blocks and 64-key tiles: fully
visible tiles double-buffer their asynchronous copies, and the diagonal band
and key tail run masked and unpipelined. Its FP8 path uses eight wave64s over
256-row blocks, 64-key tiles with the unscaled K=64 FP8 MFMA, splits each score
tile into two 32-column halves, and overlaps a tile's QK MFMA with the previous
tile's softmax and PV MFMA.

K, RoPE K and V tiles use the full padded LDS layouts of
`compute_efficient_padded_shared_layout`, row order included, and their
asynchronous copies follow that row order so each wave still writes one
contiguous run. Padding alone leaves the key rows that one LDS read serves
together in the same banks (4-way for 16-bit K). The 8-wave kernel's 16-bit
32-key tiles have no such layout and keep padding alone.

`gluon_mla_prefill_8wave_gfx950` follows the 8-wave warp-pipeline design:
each of eight wave64s owns 32 query rows of a 256-row block. Key tiles are 32
rows for 16-bit inputs and 64 for FP8, which keeps the working set within 256
VGPRs. Each loop iteration runs four clusters: K reads with the rescale, the
next tile's QK MFMAs with the current tile's softmax, V reads, and the PV
MFMAs with the next tile's row maximum. The two waves on a SIMD run one
cluster apart, so one wave's MFMAs overlap the other's memory work.

K and V stream into 4-slot LDS rings by asynchronous copies, K four tiles
ahead and V three. Tiles past the visible range load fully masked; buffer
loads zero-fill masked rows in LDS, so the loop needs no drain, and only tiles
crossing the causal diagonal or the key tail apply a score mask. For 16-bit
inputs the running maximum moves only when a tile maximum exceeds it by more
than 8 (base 2); FP8 keeps the exact maximum so P stays at most 1 before its
FP8 conversion. A wave skips the rescale when none of its rows moved. Empty
asm statements keep LLVM from moving each cluster's results across cluster
barriers.

### gfx950 MHA decode

`gluon_mha_decode_gfx950` computes paged MHA decode with grouped-query
attention. Full attention always splits the KV stream, and
`gluon_mha_decode_reduce_gfx950` merges the partials by LSE; sliding-window
attention uses its own split kernels.

#### Contract

- The KV cache is paged with 64-token pages, FP16, BF16 or FP8, and head dim
  64 or 128. FP8 queries produce a BF16 output. Sinks are supported;
  `logit_cap` and LSE output are not.
- FP8 queries and caches are read at unit scale. Their P @ V MFMA takes the
  softmax probabilities in FP8 at 256 times their value, so a probability
  down to about 2^-17 of its row's largest keeps a nonzero FP8 value
  (2^-17 x 256 = 2^-9, e4m3's smallest subnormal; e5m2 has more range).
- Each request has `max_seqlen_q` queries, its last cached tokens (1 for plain
  decode, the verify width for speculative verify): query `i` sees the keys
  before `cache_seqlens - (max_seqlen_q - 1 - i)`, so every length counts at
  least the request's queries.
- Full attention takes the split count from the base CTAs (requests x KV heads
  x row blocks) and `max_seqlen_k`, capped at 64 splits. The count does not
  read device-resident lengths, so graphs pass the maximum context as
  `max_seqlen_k` and replay for any batch composition.
- Optionally, full attention takes a `schedule` from `mha_decode_schedule`
  instead (see Balanced split schedule).

#### Algorithm

A request's queries of one KV head form `max_seqlen_q` x group-size rows,
ordered by query position and then by query head. Each workgroup owns one KV
head, one split of the request's pages and a block of up to 64 of those rows,
one 16-row MFMA tile per wave. Its waves share every K/V page it loads, so an
8-token verify over 8 query heads per KV head streams the KV once rather than
once per token. The block covers the keys of its last query position and,
under a sliding window, from its first one's window start; each row masks its
own causal end and window start. A window of at most 16 pages gives four waves
too few pages to share, so its rows take one-wave blocks of 16 and its split
count follows the window: at least two pages per split, so a window of 3
pages or fewer runs unsplit, and past 4 requests the splits are divided among
the request's row blocks.

K/V pages are copied into LDS with `buffer_load_dwordx4 ... lds`. K and V
tiles each take the full layout of `compute_efficient_padded_shared_layout`,
row order included, and each copy follows its own tile's order
(`async_copy_layout`), so neither the K reads nor the transposed V reads
conflict on LDS banks. When the grid holds enough waves to hide load latency,
the loop is single-buffered: copy a page, wait for it, consume it.

When `select_kv_splits` returns its 64-split maximum, even that leaves the grid
below its occupancy target, so each workgroup streams a long split through a
four-deep pipeline: three pages in flight while one is consumed, if each wave's
share of their copies fits the 6-bit vmcnt count (a single wave's BF16 head dim
128 pages do not). Splits with fewer pages than buffers stay single-buffered.
vmcnt retires in issue order, so page indices are loaded two iterations ahead,
one entry per lane: as vector loads they retire with the copies, whereas scalar
loads of the read-only (`tl.const`) table could only be waited on with
`lgkmcnt(0)`, placed just before each copy, which then waits for a scalar-load
round trip. The index loads are volatile so the compiler keeps them ahead of
the copies. `v_readfirstlane` moves each index into an SGPR for a buffer
descriptor based at that page. Prefetches past the split repeat its last page,
since a masked copy becomes a branch followed by `s_waitcnt vmcnt(0)`; only
pages crossing the split's end or a row's causal end are masked. The loop waits
for the prefetches before the epilogue reuses their LDS.

A long sliding window in four-wave blocks (more than 16 pages) streams each
split through the same pipeline two deep: one page is in flight while another
is consumed, and every page is masked to the rows' windows. Its rows equal the
single-buffered loop's bit for bit.

Every split stores its partial and LSE (-inf for rows without keys in it), so
the reduce does not read cache lengths.

The sliding-window split kernel merges in the same launch with the dense BF16
decode protocol above: write-through partials, a relaxed arrival counter, and a
merge in split order by the last arrival with cache-bypassing loads.

#### Balanced split schedule

Under a captured graph the split count above follows the padded batch, so a
few long requests among short ones leave CUs idle. For calls whose shape
takes a balanced schedule (`mha_decode_takes_schedule`, from
`prefers_gluon_mha_decode_balanced_gfx950`), the caller computes one per step
with `mha_decode_schedule` (`gluon_mha_decode_schedule_gfx950`) and passes it
to `mha_decode_with_kvcache`, which then selects
`gluon_mha_decode_balanced_gfx950` and its reduce,
`gluon_mha_decode_balanced_reduce_gfx950`.

- Full attention only. Every split covers the same number of pages, the
  fewest whose work items fit 1024 (four per CU), at least 2 and at most 128
  splits per request; a padding request takes one. The grid holds at most
  max(1024, one per row block) items; positions past the last item exit.
- A workgroup finds its request by comparing its slot with 64 requests' first
  slots per round of vector loads, and items run in XCD-contiguous order
  (`_remap_xcd`), so the row blocks of a slot, which read the same pages, share
  one XCD's L2. Splits are bounded by the live `cache_seqlens` and a request's
  last split runs to its end, so a schedule older than the lengths (a drafter's
  steps) still covers every key.
- Page loads pipeline two deep in every split of at least one pipeline
  iteration.
- The reduce finds a row's partials from its request's first slot and split
  count, stored next to each other, and loads them 16 bytes per lane in one
  tile of 16 or 64 splits. A row without keys merges to its sink alone.
- The choice is by shape only: calls whose rows of one KV head take a multi-wave
  workgroup (for example, speculative verify) take the schedule. There, at two
  workgroups per CU, it matched or beat the split grid at every batch (1-64
  requests) and length (8k-190k, uniform and mixed) measured on MI355X,
  counting the 4-7 us schedule once per step; four per CU was measured faster
  than two at 20-32 requests and ~190k mean context. One-wave workgroups
  (plain decode) lost up to ~20% on uniform batches of 4 or more requests and
  keep the split grid. Batch sizes and lengths are runtime values: the kernels
  compile once per layer shape.

### gfx950 MHA prefill

`gluon_mha_prefill_gfx950` computes causal MHA over packed sequences without a
KV cache, and `gluon_mha_prefill_sliding_gfx950` the sliding-window variant.

#### Contract

- Q, K and V are `[tokens, heads, head_dim]`. The kernels compile in their
  strides, which lets K and V share load offsets, so the launcher makes
  views (such as V inside a packed QKV projection) contiguous first. A
  model whose rows arrive as views on some batches and as copies on others
  then still uses one binary, at the cost of a copy of the views.
- The request count and `max_seqlen` are unspecialized runtime arguments:
  one binary serves every batch.
- FP8 Q/K/V are read at unit scale, with the probabilities scaled as in
  decode, and produce a BF16 output.

#### Algorithm

Both kernels launch a persistent grid of 512 workgroups, each owning one
128-row query block of one head at a time. The causal kernel gives every
workgroup a fixed batch slot, head and query slot: up to 512 / heads
requests share a round, and the workgroups left per request become query
slots, which take that request's query blocks in alternating directions so
the long late blocks spread out. More requests take further rounds; in the
last round, slots past the last request are skipped. With skip-softmax, a
shared ticket counter hands out blocks instead. The sliding-window kernel
walks (request, head, query block) items in order, 512 apart. FP8 runs both
products on `V_MFMA_F32_32X32X64_F8F6F4`, as in extend.

### gfx950 MHA cached extension

`gluon_mha_extend_gfx950` computes paged MHA attention for multi-token queries
over cached keys, as in prefix-cached and chunked prefill. When the grid is
short of workgroups, full attention splits the KV stream with
`gluon_mha_extend_split_gfx950`, and `gluon_mha_extend_reduce_gfx950` merges
the partials by LSE.

#### Contract

- The KV cache is paged with 64-token pages, FP16, BF16 or FP8, and head dim
  64 or 128. Query heads per KV head need not be a power of two. Full,
  causal and sliding-window masking, sinks and LSE output are supported;
  `logit_cap` is not. FP8 queries and caches are read at unit scale, with
  the probabilities scaled as in decode.
- The split count comes from the query blocks and `max_seqlen_k`, not from
  device-resident lengths, so graphs replay for any batch composition.
  Sliding-window attention does not split.
- The request count is an unspecialized runtime argument. The tile (64 or
  128 rows, or 256 on eight waves), the pipeline depth (1 or 4; always 4 for
  the 8-wave tile), the grid (ragged or per request)
  and whether the split count is a multiple of 16 also follow the batch but
  compile into the kernels: the tile and depth size the LDS buffers, and
  as runtime values the other two cost 6-9% on short extends (1.5% on
  sliding-window layers).
  `warmup_gluon_mha_extend_gfx950` compiles every variant without running,
  for startup.
- K and V are contiguous `[pages, page, kv_heads, head_dim]` arenas whose
  base addresses are 16-byte aligned; the launcher refuses any other cache
  (the direct-to-LDS page copy has no lowering without that alignment). The
  cache pointers are not specialized, so one binary serves startup's small
  probe arena and the full arena sized after it, whichever side of 2 GB
  each falls on; the kernels state the alignment instead.
- With an optional `owner_heads` destination, a TP4 sender can store
  BF16 heads directly into its columns on each token owner. This requires
  causal, unsplit FP8 E4M3 queries and KV with 32 query heads, 4 KV heads,
  head dim 64, equal row shards, no sinks and no LSE. Each shard must
  hold at least one query block so a store crosses at most one boundary.
  This applies to the eight-wave full-attention tile and the single-buffered
  four-wave 2,048-key sliding window. Other schedules return local heads
  for the ordinary exchange. The sliding grid interleaves complete pairs
  of query blocks across row shards and leaves the tail in place.
  Both grids split a store crossing a shard boundary and drain write-through
  stores before the caller joins the senders.

#### Algorithm

Each workgroup owns one KV head and packs its query-head group with up to 16
query positions into the MFMA rows: 128-row tiles on four waves, or 64 rows on
two when no request has more than 64 queries. Unused head lanes are masked.
With head dim 64 and 16-bit or FP8 K/V, 256-row tiles on eight waves (below)
take over when each workgroup streams many cached keys: under full attention a
cached prefix (`max_seqlen_k - max_seqlen_q`) of at least 8192 keys; under a
window of at least 2047 keys a prefix of at least the window and one to four
workgroups per CU over the launch. `max_seqlen_k` should be the longest
request's length, as serving passes for pure extends; the context limit would
send short-prefix extends to the slower 8-wave tile.
Both products run on 32x32 MFMAs: depth 16 for BF16, and
`V_MFMA_F32_32X32X64_F8F6F4` for FP8, four times the depth in twice the cycles
(CDNA4 ISA, Table 28).

K/V pages use the same four-deep LDS pipeline as decode when the buffers leave
two workgroups per CU (head dim 64). Split launches always pipeline; unsplit
ones only if that adds no round of workgroups, since single-buffered they fit
three per CU. Ranges with fewer pages than buffers stay single-buffered. Every
lane reads the same page-table entries, so the indices are scalar loads, already
in SGPRs and counted by lgkmcnt, and never wait for the copies. Prefetches past
the range repeat its last page; only pages crossing the range end, a causal
diagonal or a window edge are masked.

The 8-wave tile runs a warp-pipelined page loop, as in the MLA 8-wave prefill:
each wave owns 32 rows, and an iteration finishes one page in four clusters
(read K and copy V; QK MFMAs with the previous page's exp2 and row sums; read
V and copy K; PV MFMAs with the next page's row maxima). The two waves on a
SIMD run one cluster apart, and the copy clusters raise their priority with
`s_setprio`, so one wave's MFMAs and softmax overlap the other's LDS reads and
copies. The MFMA clusters take no `schedule_hint="mfma-valu"`: the next
cluster's `s_setprio` ends their scheduling region ahead of the hint's
declaration, and with the priorities dropped the hinted loop measured slower.
K and V pass through 4-slot LDS rings, K four pages ahead and V two.
With 16-bit K/V the running maximum moves only when a page raises it by more
than 8 (base 2), so most pages skip the accumulator rescale. With FP8 K/V the
maximum moves on every page that raises it, as in the 4-wave loop, because FP8
P is quantized against it. Either way a wave whose 32 rows all kept their
maximum skips the rescale with one scalar branch. Left to the compiler a wave
uses 130-170 VGPRs, so one 8-wave workgroup runs per CU and the split count
counts each as two 4-wave workgroups. With FP8 K/V, a one-request launch
compiles at four waves per SIMD (128 VGPRs), so two workgroups share a CU.
The FP8 split count starts from the 4-wave grid's, since split boundaries
change FP8 bits; where the 8-wave grid would leave a partial round of the CUs
it takes the count, up to twice that, that finishes soonest.

With FP8 K/V the K and V LDS layouts keep both reads free of bank conflicts.
On the 8-wave tile each wave copies four 64-byte rows with 32-bit loads, and
each such group is padded by 16 bytes for K and 32 for V. Where FP8 P enters
the PV MFMA at `k_width` 4 (the unsplit 4-wave tile at head dim 64 and group
8), K and V take K's row order from `compute_efficient_padded_shared_layout`,
with V padded for its transposed reads.

The unsplit kernel places its workgroups by KV head when the head count
divides the eight XCDs: workgroup `i` lands on XCD `i % 8`, each head gets its own
`8 / heads` XCDs, and a head's blocks alternate over them, so the workgroups
sharing an XCD's L2 stream one head's pages. Workgroups left over when the
launch is not a multiple of eight take each head's last blocks.

For these head counts, blocks run in reverse order within each request. For
ragged full attention on the 8-wave tile, longer contexts come first
for batches of up to 16 requests. Requests with equal context lengths
keep their reverse request order. Larger batches keep the original launch
order to bound the cost per workgroup. Each query block keeps its KV head
and visits the same pages in the same order. Only its workgroup assignment
changes.

### gfx950 MLA extend

`gluon_mla_extend_gfx950` computes absorbed MLA attention for cached extend
(chunked prefill over a prefix cache) directly on the paged latent cache.
`gluon_mla_extend_bf16_gfx950` registers the same launcher for a BF16 cache.

#### Contract

- Queries are `(total_q, heads, 576)`, already projected into the 512-dim
  latent space plus 64 RoPE dimensions; the cache is
  `(pages, 64, 1, 576)` and already holds the new tokens. Values are the first
  512 dimensions of the cache rows, and the output is BF16
  `(total_q, heads, 512)`.
- Supported `(q, cache)` dtypes are `(FP8 E4M3, FP8 E4M3)`,
  `(BF16, FP8 E4M3)` (the query is cast to FP8 on load) and `(BF16, BF16)`.
- Attention is causal: query `i` of a request sees keys up to
  `cache_len - q_len + i`. `logit_cap` and LSE output are unsupported.
- Registration limits `max_seqlen_q` to 256 for an FP8 cache and 16 for BF16.
  Absorbed attention spends 512 + 576 MACs per (query, key) pair and head
  against 192 + 128 for prefix replay, which also expands every prefix token
  once; these bounds are where the kernel's throughput stops paying for the
  extra MACs.
- The grid is ragged over `cu_seqlens_q` and the KV split count depends only
  on `max_seqlen_k` and the grid size, so batch composition and lengths are
  runtime values and reuse the warmed binaries.

#### Algorithm

Each program packs query positions of a head group into 128 MFMA rows, so a
KV tile read from LDS serves every packed head. Four waves each own 32 rows
and the full 512-wide FP32 accumulator, which keeps the kernel MFMA-bound
rather than LDS-bound. FP8 uses 64-key tiles (one page); BF16 uses 32-key
tiles.

KV tiles stream into a four-stage LDS ring with direct-to-LDS buffer loads,
swizzled so both the K reads and the transposed V reads are conflict-free.
The loop is software-pipelined one tile deep: the current tile's softmax runs
in the MFMA shadows of the next tile's Q @ K^T, and the next copy is issued
under the first P @ V chunk. The running maximum moves only when a tile
raises it by more than 8 (base 2), keeping P within FP8 range.

When the grid leaves CUs idle, the launcher splits the KV stream and
`gluon_mla_extend_reduce_gfx950` merges the partials by LSE. Splits fill at
most one wave of CTAs and stream at least four pages each, since every split
pays a fixed prologue and an FP32 partial store.

### gfx1250 MHA prefill

The kernel computes causal attention over packed sequences with equal or ragged
lengths. It supports BF16, FP16, and FP8, head dimensions 64 and 128, grouped
query heads, sliding windows, sinks, and natural-log LSE output.

BF16/FP16 use finite tile and wave-count buckets. Compatible GQA groups pack
query heads into matrix rows so they share K/V loads. Short sequences use one-
or two-key-tile schedules with TDM query loads and fused K/V transfers. Short
eight-wave tiles preserve wave ownership through the output store. Long
sequences overlap K/V transfers with QK, softmax, and PV through a double
buffer; selected layouts defer probability reductions to reduce loop work.

Strongly imbalanced ragged batches compact live query tiles onto the grid.
Partial query tiles remain masked and can use smaller matrices while reusing
resident K/V. Request counts, uniform lengths, and tail lengths are runtime
values; changing them within a tile/feature bucket does not recompile kernels.
The launch policy and its thresholds live in `mha/prefill.py`.

QK and PV accumulate in FP32. The denominator uses probabilities before rounding
them to the input dtype for PV. Dot products must be finite in FP32. Online
softmax subtracts the maximum before scaling, preserving large finite scores.
Sink-derived initial references are capped at the FP32 maximum to prevent
positive overflow when converting to unscaled score units.
The fixed-shift schedule changes probability rounding, so its results are
numerically equivalent within tolerance, rather than bitwise identical.

The normalization modes have these prerequisites and numerical bounds:

| Mode | Eligibility | Numerical contract |
| --- | --- | --- |
| Online softmax | General path, including FP8 and windows | Keep the maximum in unscaled score units; update it and rescale FP32 state for each key tile. |
| Single-tile normalization | Short BF16/FP16, D128, 256 query rows, 128 keys, eight waves, no sinks/LSE | Subtract the tile maximum, accumulate the FP32 denominator, then round probabilities for PV. A finite maximum seed gives masked rows zero probability. |
| Fixed first-tile shift | BF16/FP16, four waves, D64/D128, 64/128-key tiles, no window, at least three key tiles | Keep the first tile's shift. Require an absolute base-2 shift at most 64, denominator in `(0, 1e30)`, and finite normalized output within the output dtype's range. |
| Online retry | Any valid row fails a fixed-shift guard | Recompute the workgroup with subtract-before-scale online softmax in the same launch and buffers, overwriting provisional output and LSE. |

The shift bound limits cancellation; NaN-propagating reductions detect invalid
output, and the denominator bound prevents reciprocal underflow. Masked rows do
not participate in retry decisions. Guards evaluate current tensor values on
every graph replay; high-range inputs can pay for both passes.

LSE describes key logits and excludes sinks. When both are requested, the kernel
writes key-only LSE before adding sinks to output normalization with stable
rescaling. For BF16, values and the final denominator share a power-of-two
downscale based on sequence length, bounding the online value sum before sink
rescaling without changing probability rounding or key-only LSE. Tests cover
this contract with independent FP64 attention, changing graph inputs, storage
offsets, ragged boundaries, and bounded JIT specialization.

### gfx1250 MLA prefill

`gluon_mla_prefill_gfx1250` computes the same dense, non-absorbed attention
as the gfx950 kernels, with WMMA and TDM.

#### Contract

- Queries, keys, values, dtypes, `cu_seqlens_q`, `cu_seqlens_kv`, causal
  alignment, and the unsupported `logit_cap` are the gfx950 entry's.
- The output is BF16 unless the caller passes a buffer, which may be any
  floating dtype with a contiguous last dimension. The optional log-sum-exp
  is FP32 in natural-log units.
- The grid is one workgroup per head, 128-row query block and key split,
  and sequence. `max_seqlen_kv` bounds the split count; `seq_lens_kv` is
  ignored.
- Split FP8 launches add a merge kernel and a transient workspace of one BF16
  output tile and one FP32 LSE row per split.

#### Algorithm

Four warps own 32 rows each of a 128-row query block and walk 64-key tiles
with base-2 online softmax. TDM streams the NoPE and RoPE halves of K and all
of V into double-buffered LDS, one tile ahead. Tiles below the first query
row's causal limit skip masking.

16-bit inputs keep Q in registers and run one wave per SIMD. Tiles at or past
the causal limit mask the scores and zero the value rows past the key tail.

FP8 inputs stage Q in LDS, split the NoPE QK into two 64-wide WMMAs, and run
three waves per SIMD. Every FP8 product is 64 deep, so it uses the 64-deep
FP8 WMMA rather than padding the 128-deep one with zeros. Fully visible tiles
run in their own loop without mask code, and the boundary tiles mask keys
only, since rows past `q_len` are never stored. V is not masked: TDM
zero-fills tile rows past `kv_len`, and those keys score `-inf`.

FP8 launches that would leave workgroup slots idle split each query block's
keys into equal tile ranges, one workgroup per range:

- Non-causal launches of up to 16 sequences split every block with keys into
  the same number of ranges (at most 8, of at least 16 tiles), enough for
  three workgroups per CU. The device derives the split from `cu_seqlens`;
  the host bounds it.
- Causal single-sequence launches cut long blocks into pieces of about 1.5
  per-slot shares of the work and dispatch the heaviest blocks first, so the
  causal tail does not wait on one workgroup.
- Split workgroups publish a normalized BF16 output and base-2 LSE, which
  `gluon_mla_prefill_merge_gfx1250` combines with max-shifted weights. The
  merge is a separate launch because any side effect after the tile loop,
  such as a completion counter, spills the accumulator inside the loop.

Sequences are the slowest grid axis, so one sequence's blocks dispatch
together instead of interleaving with those of sequences that have no keys.

Non-causal FP8 launches with prefixes of at most 16 tiles compile with
`amdgpu-sched-strategy=max-memory-clause`: each block walks only a few tiles,
so one block's latency bounds the launch. Longer prefixes keep the default
scheduler, which is 3–5% faster there.

### gfx1151 GDN verify with retained history

`gluon_gdn_decode_mtp_retained_gfx1151` verifies chains of one to four
tokens with BF16 queries, keys and values, 128-wide heads and a read-only
FP32 K-last state. Request-major projections can have padding between
tokens. Q and K row starts must be 8-byte aligned. The caller supplies
contiguous FP32 history records and reserves room for the entire chain.

One wave handles 32 value channels of a head. FP32 vector multiply-adds
keep the four verification rows together without padding a matrix
instruction to 16 rows. The wave projects the page in 16-column slices
and applies accepted corrections to those projections in groups of 16.
A four-row triangular solve produces the new corrections and BF16 outputs.
The wave writes candidate corrections only to live slots. The first wave
of a value head writes log decays, and the first value head of each group
also writes the normalized keys. The launch owns no persistent buffers.

### gfx1151 GDN chunked prefill

`gluon_gdn_chunk_prefill_gfx1151` handles classic BF16 GDN with 128-wide
key and value heads. Each key head serves an integer number of value heads.
The public op supplies a dense K-last initial state and packed sequence
offsets. The result includes a BF16 output and, when requested, an FP32
K-last final state. GDP, decay clamps, intermediate states and checkpoint
writes retain their existing providers.

For each 64-token chunk, the kernel sequence normalizes Q/K when requested,
scans the log gates and forms the strictly lower triangular key products.
A 16-row diagonal solve and FP32 block products produce the inverse. Eight
32-column WMMA tiles compute W and U per value head. Adjacent programs
visit heads of the same chunk first to reuse the inverse in L2.

Each state program carries two 64 by 32 FP32 tiles across the sequence.
It saves BF16 copies for the output stage, which processes 32 queries at a
time. The final multiply-add follows the portable path's rounding order,
including the 16-row output tile used for short packed batches. The launch
reuses the existing device chunk plans. Graph replay can mask surplus
chunks when both the 16-row and 64-row chunk counts fit the captured
plans. Arbitrary repartitioning at fixed token count can grow either plan,
so this provider does not advertise device-only replay bounds. All other
scratch storage belongs to one call.

### gfx950 GDN decode and MTP verify

Two kernels run the sigmoid-gated delta-rule recurrence over the K-last
recurrent-state pool: `gluon_gdn_decode_step_gfx950` for `gdn_decode_step`
(one token) and `gluon_gdn_decode_mtp_gfx950` for chain `gdn_decode_mtp` (T
tokens). Draft trees, chains longer than 8 tokens, and head dims or pool
dtypes outside the contracts below stay on the Triton kernel: the
registrations declare these limits as traits, so selection routes around them
instead of reaching the launchers' checks.

#### Decode step

One token needs no chunk algebra, and the chunk form's T x T setup and
one-program-per-head grid made it slower than the per-token update at T = 1.
Each one-wave program owns 16 value rows of one (request, value head): each
lane holds a `[2, 16]` patch of the FP32 `[16, 128]` state tile (four 4-wide K
runs, 32 apart), so every 16-byte state access fills whole 128-byte lines and
a reduction over K is 16 in-register FMAs plus a three-step butterfly. The
step decays the state, applies the rank-1 delta update, writes the output and
stores the state to the write row (a negative row is skipped). q/k are
`[B, 1, H, 128]`, v is `[B, 1, HV, V]` with V any multiple of 16 (the trait
enumerates up to 1024), heads contiguous with any batch stride; the pool is
BF16, FP16 or FP32 with any row stride. No value derived from the batch is a
constexpr.

#### Verify contract

- q/k are `[B, T, H, 128]` and v is `[B, T, HV, V]` (V a multiple of 16, at
  most 256), with contiguous heads and any batch/token strides, so packed
  conv-output views need no split copy. a/b are `[B, T, HV]` with any strides.
- The pool is K-last `[rows, HV, V, K]`, BF16, FP16 or FP32, with any row stride.
  A negative read row starts from a zero state; negative destination rows are
  skipped.
- Per-token states go to `output_state_indices` rows of `output_state` (default
  the read pool) or to the dense intermediate buffer; the final state goes
  back to the read row only when neither applies and updates are enabled.
- `T` and the batch are runtime values; the power-of-2 token bucket
  (`next_power_of_2(T)`, at most 8) is the only T-derived constexpr.
- The verify optionally applies the layer's gated output norm
  (`rmsnorm(o) * w * sigmoid(z)` per head, `output_norm`): the head is within
  the wave, so the RMS is a lane reduction and the separate norm launch goes
  away. The gate is loaded behind the state so it holds no registers through
  the algebra.

#### Verify algorithm

One wave (four for FP32 pools, each repeating the T x T algebra) owns one
(request, value head). The outputs use the chunk (WY) form: with normalized
q/k, cumulative decays `G`, `D[t, i] = G_t / G_i`,
`A = beta D (k k^T)` (strictly lower) and `N = (D q k^T) (I + A)^-1`,

    o_t = G_t (S0 q_t) + sum_i N[t, i] beta_i (v_i - G_i (S0 k_i))

so the state is read once, straight from the pool into MFMA A operands, and
multiplied by the raw q/k rows (`[V, K] x [K, 2T]`, exact BF16 products with
FP32 sums; FP32 pools are split into three BF16 terms). The same raw rows give
the Gram matrix (norms and `k k^T`, `q k^T`) through one more MFMA tile; the
T x T algebra (`(I + A)^-1` as `(I - A)(I + A^2)...`) runs while the state
streams in, spread over the wave's lanes (one `(t, i)` pair per lane at a token
bucket of 8, only the inner index of each product in registers), and the rest
is O(V T^2) per head. Keeping whole T x T x T products in every lane took
400-510 registers at T = 8, spilling to AGPRs and dropping to one wave per
SIMD; the T = 8 verify was 1.4-3x slower. The sequential form
needed about 16 vector FLOPs per state entry for T = 4 and was VALU bound.

All activation loads are issued before the state loads and the algebra's
results are parked in LDS before the state MFMA, so the algebra overlaps the
state's latency instead of following it. State writes (non-ReplaySSM
verify) replay the tokens on the FP32 state in a blocked
layout; the ReplaySSM verify writes none.

### gfx950 retained GDN verification

For request-major chains of one to four tokens with 128 keys per head,
`gluon_gdn_decode_mtp_retained_gfx950` reads the K-last checkpoint and
appends candidates to the FP32 record arena. It accepts packed projections,
grouped value heads, and FP16, BF16 or FP32 checkpoints with a page stride.

On small grids, each wave projects the queries and keys against eight
checkpoint rows and the current keys together. The launcher widens the
checkpoint tile to 16 rows when that grid has more than six waves per
compute unit and each key head serves at least 64 value channels.
`gluon_gdn_decode_mtp_retained_products_gfx950` then computes the Gram
matrices and products with the first 16 accepted keys once per key head.
Temporary storage is 1,312 FP32 words per request and key head, independent
of history capacity. Both schedules apply history in tiles of 16 records
and solve the same short causal system in registers. Startup warmup
compiles both schedules whenever the head shape can share products.
The checkpoint is read-only. A negative page index produces zero output.
Neither a negative page index nor a reserved slot writes candidate records.

### gfx950 GDN chunked prefill

`gluon_gdn_chunk_prefill_gfx950` serves `gdn_chunk_prefill` in place of the
seven-kernel Triton (FLA) pipeline (two L2 norms, gate cumsum, KK^T, the
16x16 solve and its merge, the w/u recompute, the state recurrence and the
output).

#### Contract

- q and k are `[1, T, HQ, 128]`, v is `[1, T, HV, 128]` (BF16) with `HV` a
  multiple of `HQ`; value head `h` reads key head `h // (HV / HQ)`. g is the
  log-space gate and beta the post-sigmoid coefficient, both `[1, T, HV]`.
- `cu_seqlens` (`[N + 1]`) delimits the sequences, which may be empty.
  `initial_state` is K-last `[N, HV, V, K]` in any float dtype; the final
  state is FP32 K-last, as the Triton op returns it. `output_h` is not
  supported; optional state checkpoints (`GdnStateCheckpoints`) are stored
  from inside the walk.
- The chunk plan is the Triton op's `prepare_chunk_indices`, which reads the
  runtime's host chunk-count hint instead of synchronizing. Token, sequence,
  chunk, time-group counts and the checkpoint interval are runtime values.

#### Algorithm

The KDA prefill's WY chunking with scalar decays. One prepare program per
(chunk, value head) loads and L2-normalizes the key head's q/k, takes the
chunk-local gate cumsum, builds `Akk` and `Aqk` from batched band MFMAs,
inverts `I + Akk` by band in FP32, and writes w, u, Aqk (BF16), the cumsum
(FP32) and, once per key head, the normalized q/k. The walk carries the state
and writes the output in the same pass, so per-chunk states and new values
never reach memory. Q/K stay per key head: the decays are applied to the new
values (`e^(gc_last - gc)`) and to the output rows (`e^gc`), not to Q/K. Few
long sequences use the KDA time-group split (summary, chain, walk).

### KDA chunked prefill (gfx950 / gfx1250)

`gluon_kda_paged_prefill_gfx950` and `gluon_kda_paged_prefill_gfx1250` run
KDA prefill over packed variable-length sequences, from and into the V-major
state layout of the decode pool.

#### Contract

- q, k and raw g are `[1, T, H, K]`, v is `[1, T, H, V]` and beta logits are
  `[1, T, H]`, in FP16 or BF16, with `K = V = 128`. A_log is `[H]` and
  dt_bias `[H, K]`. An optional `lower_bound` selects the safe decay gate.
  gfx950 reads beta logits with any row stride, such as columns of a wider
  projection output; only a non-unit column stride is copied first.
- On gfx950 a `KdaPrefillConv` (the `prefill_conv` trait, which
  `kda_paged_prefill_fuses_conv` reports) makes q, k and v the projection rows
  before the short causal convolution, which the prepare kernel applies with
  SiLU; the first chunk of each sequence writes the sequence's new
  convolution window. Taps accumulate unrounded in FP32 and SiLU uses an
  approximate reciprocal, so outputs differ from the separate rows
  convolution by rounding; windows are bit-identical.
- On gfx950 a `KdaPrefillGateProjection` (the `prefill_gate_projection`
  trait, which `kda_paged_prefill_projects_gate` reports) replaces the raw
  gate with the low-rank rows `f_a` (`[T, R]`, R 64 or 128, rows may be
  strided; the launcher compacts rows so far apart that a 64-row chunk spans
  at least 2 GiB, past the buffer loads' 32-bit offsets) and the up-projection
  `f_b` (`[H * K, R]`): the prepare kernel
  forms `f_a f_b^T` per head and rounds it to the activation dtype, as the
  separate projection does, so only the FP32 summation order differs.
- `cu_seqlens` (`[N + 1]`) delimits the sequences, which may be empty. The
  initial and final states are FP32 `[N, H, V, K]`.
- Every kernel reads the live bounds from `cu_seqlens` on device: each
  prepare program finds its chunk's sequence by walking the bounds, and a
  program past the live chunks exits. gfx950 sizes its launch either from
  `cu_seqlens_cpu`, the host copy of the bounds (an exact launch, no device
  read-back), or from a `PrefillCapacity` (the `prefill_capacity` trait):
  `ceil(T / 64) + N - 1` prepare programs and a walk planned as if one
  sequence held all `T` rows, so one captured launch serves any live
  lengths within `T` rows and `N` slots. Rows past the live tokens must be
  zero.
- On gfx950, `PrefillCheckpoints` (the `state_checkpoints` trait, reported by
  `kda_paged_prefill_stores_state_checkpoints`) makes the walk also store
  the state after every whole multiple of `every` tokens of each sequence,
  `every` a multiple of the 64-token chunk, at row `starts[i] + j` of a
  `[rows, H, V, K]` FP32 or BF16 buffer: the in-forward State checkpoints,
  without a second scan. A time-split walk stores from the group that walks
  the chunk. The returned output and final state are unchanged.
- Token, sequence, chunk, time-group and checkpoint counts are runtime
  values. Row blocks and warp counts come from a fixed menu.

#### Algorithm

Sequences are cut into 64-token chunks that never cross a sequence boundary.
One prepare program per (chunk, head) computes the gated, L2-normalized q and
k, the chunk's cumulative decay, Aqk, and W and U through the FP32 inverse of
`I + Akk`: its 16-token diagonal blocks by repeated squaring and the
off-diagonal blocks from band-shifted products, with beta folded into its
columns. It writes W, U, Qg, Kg, Aqk and exp2 of each chunk's last decay.
With the convolution fused, each program first convolves its chunk's rows in
registers, two channels and a band of rows per thread; it issues the loads of
all three of q, k and v before convolving any, so they are in flight together.
Qg and Kg leave as eight adjacent channels per lane (a lane exchange from the
FP32 MFMA layout), half the store instructions of four. With the gate
projection fused, each warp projects all 64 rows onto its quarter of the
head's channels: the `f_a` rows, which every warp reads, are copied into LDS
at program start (straight from global memory when their stride is not a
multiple of 16 elements), and each warp reads only its own `f_b` rows. The
prepare kernel runs two programs per CU (`waves_per_eu=2`): with one, a
program's dependent VALU chains leave each SIMD mostly idle.

A state walk then carries the state across the chunks. Each warp keeps 16
state rows in registers, W, U, Kg, Qg and Aqk stream through a two-slot LDS
ring, and the chunk output is written in the same pass. When too few
sequences would leave CUs idle, each sequence is split into up to 32 time
groups. Every group but the last is summarized as `S_out = S_in M + B`, a
chain kernel turns the summaries into each group's entry state, and all
groups then walk at once; the last one writes the final state. On gfx950 the
chunk's decay row rides in the walk's LDS ring with its other operands, the
chain holds M and B in a three-slot ring filled two groups ahead, and a split
whose full-width chain would have 16 or more groups walks half-width row
blocks while a group spans at most 13 chunks, which halves the group count
and so the serial chain.

gfx1250 loads every tile with TDM, picks WMMA layouts whose results feed the
next product without leaving registers, walks with the `coexec` scheduler
(which the backend otherwise applies only up to four warps), and prefetches
M and B three groups ahead in the chain. gfx950 uses MFMA and schedules its
prepare kernel with `max-ilp`.

### KDA retained history (gfx950 / gfx1250)

Each physical checkpoint holds a convolution window and a V-major FP32 or BF16
recurrent base; retained records are stored in the request slot. Each resident
request slot holds every layer's FP32 correction U, normalized K and
multiplicative decay, plus one int32 accepted count H that all its layers
share: the records accepted since the dense base of the request's pages.
Verify uses the row's physical page indices for dense state, and its record
slot for the count, the accepted updates it covers and new candidates.
Reconstruction accumulates in FP32 and rounds when writing the dense base.
Shared source pages are immutable dense checkpoints. Each active request has a
private live page.

Each slot also keeps a per-layer pre-convolution ring of `R = T + 3` raw QKV
rows in `conv_state.dtype`, paired with int32 `[slots, 2]` `retained_slot_state`
`(count, qkv_ring_state)` (`0` when unseeded, else `head + 1`). Seeding fills rows
`0..2` (`head = 3`); ongoing decode commits never write page `conv_state`. The
last 3 ring rows materialize into the live page only on request end, retraction
fold, or prefill continuation (overflow folds and page moves keep the ring).
Launchers reject overlapping ring strides.

Standard target decode is a one-token verify window. Verify retains the Gluon
fused convolution and LDS vectors. On gfx950, windows of four to eight tokens
whose gate the kernel projects run one eight-wave workgroup per request head
(`gluon_kda_retained_verify_head_gfx950`). It keeps the whole 128 x 128 state
in registers, convolves Q, K and V, projects the gates, replays up to 16
accepted records from LDS and applies the gated output RMSNorm. It issues
every load before the first store, the state last: CDNA retires loads and
stores through one in-order counter, so the convolution and gate projection
overlap the state load only with no store queued behind it. Below four
requests, windows of four to eight tokens whose gate the kernel projects (with
at most 32 accepted records to replay and a QKV ring in the projection's
dtype, since each convolution tap reads one or the other through one pointer)
run `gluon_kda_retained_verify_split_gfx950`: one four-wave program
per value split of a request head, as many splits as keep each program on its
own CU, at most eight. Every program convolves the window's Q and K and
projects its gates, but convolves only its own value rows. It issues every load
before computing: weights first, then one round trip of scalar request
indices, then the state rows and every record a window can follow, then the
projection rows. The loads use unmasked, clamped addresses and no branch
precedes the last one, since a masked load under a uniform condition becomes a
branch whose join waits for every load in flight and an early return lets the
compiler sink loads to their first use. The records reach the state rows
through LDS, and all stores follow the last token. The kernel keeps the panel
kernel's lane order (`HEAD_LANES` selects the per-head kernel's instead), so
its results match bit for bit. It runs the token loop through the device
function `kda_retained_verify_split_program`, which a persistent launch may
call for one (request, value split) item after another on a fixed set of
workgroups with `WARPS` waves; both it and the closed form below share the
body `_kda_retained_verify_window`, which statically asserts that the ring and
projection dtypes match. Once the per-head kernel's programs (request heads,
eight waves, one per CU) outnumber the CUs, which would take it a second
round, windows of four to eight tokens with a projected gate whose lower bound
keeps every window decay product above exp(-48), at most 32 accepted records
to replay and a ring in the projection's dtype run the same kernel on whole
heads in closed form (`CHUNKED`, four-wave programs that pair up on a CU
for less than a second round; from 22 requests at 12 heads on 256 CUs): with
Gamma_t the window's decay product through token t, one FP32 MFMA forms
S0 @ [k_t * Gamma_t | q_t * Gamma_t] over the replayed state S0, the token
pairs (k_t * Gamma_t) . (k_s / Gamma_s) and (q_t * Gamma_t) . (k_s / Gamma_s)
complete every prediction and output, and each value row solves its
corrections by forward substitution. It keeps the per-head kernel's
convolution, norms, records and ring rows bit for bit and applies the output
norm; corrections and outputs differ from the token loop only by FP32
rounding. Other windows walk state panels. They batch gate projection and
Q/K normalization for
windows of 4–16 tokens, and project the gate in the kernel up to 64 rows and
from six tokens per request; a whole-head launch with an in-kernel gate also
applies the output norm. One-token bounded-gate windows with no value split
use 32-row state panels, other cases 16-row panels. Up to six tokens per
request and two value splits, eight waves split each panel's value rows while
every program still has a CU, otherwise four. Programs with at most two value
splits stage up to 16 accepted records in LDS once and replay each panel from
there. These choices follow the request count, which a mixed batch's decode
rows take unpadded, so under kernel warmup (`warm_variants`) one verify
compiles the plan of every request count.
gfx1250 walks one 16-, 32-, or 64-row panel for a value split, or two 64-row
panels for a whole head. Its split programs prefetch the gate inputs for
dense windows and reload them if the packed token boundaries differ. Both
architectures use supplied raw gate inputs directly.

Before verify forward, the caller runs the shared `kda_retained_prepare` launch
once across all layers (reading H and ring state only). For window T and
capacity C: fitting `0 <= H <= C - T` copies the source dense base when
`live != source`; overflowing `C - T < H <= C` folds `[0, H)` into `live`;
invalid H writes the source base with no records applied. A request whose ring
state is 0 gets ring rows 0..2 of each layer seeded from its source page's
convolution taps. The prepare writes each row's snapshot (applied count and
ring head) for verify and commit. Empty requests and padding pages stay
unchanged.

On AMD the prepare is `gluon_kda_batched_retained_prepare`: program
`(layer, row, split)` seeds its share of the row's ring and readies heads
`split, split + splits, ...`. A folding head stages its corrections, keys and
decays in LDS once; four waves then fold the state in `[PANEL, 128]` panels
of 16 values a lane, record by record as `fma(u, k, s * d)`, the Triton
prepare's contraction, so both fold bit for bit alike. Reading the records
from global memory per panel would re-read a head's keys and decays once per
wave and bind the fold by L1 traffic. Heads with a unit key stride and a
`head_dim` value stride take vector loads and stores; other strides fold the
same values with element accesses in a separate head loop, since under one
loop LLVM merges both cases' stores into element stores.

Verify reads `eff` records: H when H is fitting, or 0 when it is overflowing
(the prepare folded its records) or invalid. Each architecture's kernel
derives it with one scalar select
on its compile-time `CAPACITY` and `TOKENS_PER_SEQUENCE`. It reconstructs the
accepted endpoint from the live base and those records, then writes candidate
U, K and decay at `eff` + token offset. It preserves H and the dense base.
Convolution reads the three taps from ring rows `(head - 3 + i) mod R` of the
row's slot, with the head loaded beside the record slot so the tap loads keep
their single round trip, and one value split writes token t's raw row to
`(head + t) mod R` after every input load is issued (CDNA retires loads and
stores in order). R is a compile-time value: a compare and an add or subtract
replace the modulo, and the ring's slot stride stays a runtime value. The fused
convolution,
activation-dtype rounding, gate projection and state-panel scheduling are
shared by one-token and speculative windows. The registered activation dtype
is BF16.

Retained commit (`retained_batched_commit_kernel`) mirrors the NVIDIA Triton
single-launch kernel over 13-column descriptors (ring/conv pointers, page
count, strides, v-major recurrent pointer/strides, ring slot stride). The first
`cdiv(batch, 256)` programs publish `(eff + take, next_head + 1)` from the
prepare snapshot (or `(0, 0)` when `request_stopped[request_slot]` is set); the
remaining `layers x min(heads, 16)` programs fold records and write the last 3
accepted ring rows into live pages only for ended requests. Uncarried rows stay
untouched.

Prefill materializes gathered dense inputs and any seeded ring's last three
inputs via `retained_materialize_kernel` and clears counts and ring states once
after the last layer via `retained_reset_length_kernel`. Retraction folds all
layers' victims and writes any seeded ring's last three inputs asynchronously
in one `retained_batched_materialize_kernel` launch over CSR group slices,
followed by one reset. Both kernels use wave64 on gfx950 and wave32 on gfx1250
and skip out-of-range counts without modifying recurrent state (while still
writing a seeded ring's last three inputs). Counts carry no
generation stamp.


## Transform

### gfx950 Hadamard query transform

The operation applies a length-128 Hadamard transform with an explicit output
scale to contiguous BF16 query rows on gfx950, returning the same shape and
dtype. Empty inputs return an empty output of the same shape.

One 64-lane wave handles each row, keeping two FP32 values per lane during
seven add/subtract butterfly stages. Their order matches the portable
reduction tree so the BF16 results agree exactly. The output scale is fixed
for a compiled kernel; the launch grid supplies the number of rows.

### gfx1250 length-128 Hadamard

`gluon_hadamard_transform_128_gfx1250` applies the Sylvester Hadamard along
the last dimension for BF16, FP16, and FP32.

#### Contract

- The last dimension is 128. Leading dimensions flatten into rows.
- Fewer than 256 rows use `triton_hadamard_transform_128`. Larger row counts
  use the WMMA kernel. The row count and output scale are runtime arguments,
  so those larger shapes share one binary per input dtype.
- BF16 products are a single BF16 WMMA. FP16 and FP32 values split into a
  BF16 rounding and two BF16 remainders, so the products match the FP32
  value up to WMMA accumulation order.

#### Algorithm

One wave owns 16 rows and 16 of the 128 outputs. The contraction steps
through K in four 32-wide tiles. Signs are `(-1) ** popcount(k & n)` and are
exact `+-1` in BF16.

## Sampling

### Argmax

`tokenspeed_kernel.ops.sampling.argmax` returns row-wise indices for `(M, N)`
logits. The public API automatically selects the AMD Gluon kernels on gfx950
and gfx1250 when the optional `tokenspeed-kernel-amd` package provides both
implementations. If either import is unavailable, the API falls back to
PyTorch on both architectures.

#### Contract

- Kernel inputs are 2D FP16/BF16/FP32 GPU tensors with `N >= 4096` and unit
  vocabulary stride. The kernels support padded row strides.
- Optional `out` is an int32/int64 tensor of shape `(M,)` on the input device;
  the operator supports strided outputs and returns them directly. Without
  `out`, the operator allocates an int64 result.
- Ties choose the lowest index. The kernels ignore NaNs; all-NaN rows
  return `-1`. Unsupported inputs fall back to `torch.argmax`, including its
  NaN semantics.
- The operator isolates scratch by device and stream and reuses it across
  serialized calls (`tokenspeed_kernel_amd._scratch.warmed_stream_scratch`),
  allocated in the same registered region as the GEMMs' partials. Graphs
  sharing warmed scratch must also replay serially. Warm up on the capture
  stream to avoid scratch initialization during capture; cold captures keep
  their allocations out of the eager cache.

#### Algorithm

Each workgroup loads a vocabulary tile and reduces `(value, index)` pairs.
Small batches split rows across workgroups. A GPU-scope acquire/release counter
publishes completion; the last workgroup reduces the partial results and resets
the counter in the same launch. Larger batches use one workgroup per row,
iterating over vocabulary tiles without atomic scratch traffic.

On gfx1250, split counts account for row count and vocabulary width, and FP32
tile widths are capped to limit register pressure. A bounded CPU cache reuses
configuration choices across calls. Split counts need not be powers of two;
the final reduction masks unused partial-result slots.

On gfx950 each logit is read once, so the loads are non-temporal. For
vocabularies with at least 180,000 columns and batches of 33 rows through 128
rows, each row splits into 32,768-element tiles. Smaller batches split each
row into narrower tiles, and larger batches use one program per row.
The row count selects the kernel and its tile: during warmup
(`is_warming_up()`) the operator compiles every kernel and tile that any row
count and either output dtype select, so a new batch size compiles nothing
while serving. The output stride is a compile-time value. Warmup compiles the
stride of the warmed buffer and the unit stride.

The gfx950 implementation uses CDNA4 buffer loads and 64-lane waves. Each
program advances the logits pointer to its row in int64, so the 32-bit
buffer-load offsets stay within one row at any row count. The gfx1250
port uses 32-lane waves and buffer loads for split reductions and single tiles.
Larger rows use double-buffered TDM loads, overlapping the next tile's transfer
with per-lane candidate updates and reducing across lanes once per row. The
kernel masks TDM's zero padding before comparison. Tile sizes account for
element size and batch size to limit shared-memory usage.

### EAGLE-4 candidate head

`tokenspeed_kernel.ops.sampling.eagle4_shard_topk` and
`eagle4_candidate_tail` run the EAGLE-4 low-rank candidate head around its
candidate all-gather. On gfx950 they select
`gluon_eagle4_shard_topk_gfx950` and `gluon_eagle4_candidate_tail_gfx950`; the
CUDA kernels serve SM90 onward. Both solutions return the same results.

#### Contract

- The shard top-k takes `[M, N]` BF16 scores of a vocab shard and writes
  `torch.topk(scores, k, sorted=False).indices + vocab_start` into a
  `[M, k]` int64 view with any row stride. The order is CUDA's: keys above
  the k-th largest by position, then its first ties by position. ROCm's
  `torch.topk` leaves that order open.
- The tail takes `[R, M, NC]` BF16 logits and int64 ids of the gathered rank
  blocks, with any rank and row strides. It keeps the NC largest in the same
  order. It writes FP32 logits, their ids, and with `top_k > 0` the draft
  top-k probabilities and ids. The probabilities equal `torch.softmax` bit for
  bit; tied probabilities go in slot order.
- The shard top-k keeps up to 256 ids a row. The tail covers NC in 32, 64,
  128 and 256, `R * NC <= 1024` and `top_k <= 32`. Row counts and strides
  are runtime arguments; `k`, `NC`, `R`, `top_k` and the split count, which
  `N` fixes, are compile-time.
- The shard top-k allocates a scratch pool of `ceil(N / 4096) * k * 8` bytes
  a row: 61 KiB at `N = 248320` and `k = 128`, 19 MiB at 320 draft rows (80
  requests at a tree top-k of 4).

#### Algorithm

The shard top-k selects on the order-preserving 16-bit key of each BF16 score,
in two launches. The first, `gluon_eagle4_shard_topk_local_gfx950`, splits
each row into 4096-column ranges, one workgroup each, and reads its range into
registers once. A binary search over the key range, one count reduction a
step, finds the range's k-th largest key; one packed prefix sum ranks the keys
above it and its ties, and the workgroup writes its k largest to a per-row
pool: keys above the k-th largest by column, then its first ties by column,
padded with -1; a last range of fewer than k columns writes them all by
column. The row's k largest are among the ranges' k largest, and the row's
k-th largest is at least each full range's, so the pool's keys above the row's
k-th largest, and its ties, are each already in column order. The second,
`gluon_eagle4_shard_topk_gfx950`, runs the same select over the pool in
registers, one workgroup per row, and writes the ids. No pass rereads the
scores, and no atomics are needed. The search replaces byte-wise
`gl.histogram` passes, which cost several count reductions per element on
gfx950.

The tail runs one workgroup per row, with one element per gathered candidate.
For `R > 1` it runs a two-byte select in registers with `gl.histogram` and
scatters the NC kept candidates into the output. At `R * NC <= 1024` that is
cheaper than the shard top-k's 16-step search. A barrier orders those writes
before the softmax reads them back in slot order. The softmax repeats torch's
64-lane-wave reduction. Lane `l` of a `min(NC, 64)`-wide warp adds
`exp(x - max)` over slots `l`, `l + warp`, and so on. The lanes then combine
by xor butterfly, written as repeated half folds of a reshaped vector, with
libdevice `exp` and round-to-nearest division. The draft top-k repeats an
argmax that breaks ties toward the lower slot.

### DSpark Markov walk step

`tokenspeed_kernel.ops.sampling.draft_markov_shard_keys` runs one greedy step
of a DSpark Markov walk over a vocabulary shard. On gfx950 BF16 logits with a
Markov rank that is a multiple of 32 select
`gluon_draft_markov_shard_keys_gfx950`; the portable solution runs the
unfused steps (embedding gather or pick, the bias GEMM, the shard keys).

#### Contract

- Inputs: the step's `[B, V]` BF16 base logits of the shard (any row stride,
  unit column stride), the previous tokens as an int32/int64 `[B]` anchor
  column in any stride or as int64 `[R, B]` keys of every shard (rows
  contiguous; `R = 1` after the group's word MAX), the contiguous BF16
  `[VOCAB, RANK]` Markov table, the contiguous BF16 `[P, RANK]` projection
  rows of the shard's first `P <= V` columns (later columns take no bias) and
  the shard's global start id.
- Program 0 records the previous tokens (`max(anchor, 0)`, or the decoded
  token of the largest key, 0 for a row without one). The bias is the FP32
  MFMA sum of `table[clamp(token)] @ projection.T`, rounded to BF16, added to
  the logits in FP32 and rounded to BF16 again, as the unfused hipBLASLt GEMM
  and add round. Only the bias's summation order differs from that path.
- Output: one int64 key a row, `ordered32(value) << 32 | (INT32_MAX - id)`
  over the row's largest non-NaN value (signed zeros tie, lowest id wins),
  with its top bit flipped so that int64 MAX (`try_word_max`, an all-reduce
  MAX) picks the greedy draw over shards. A row without a non-NaN value keys
  below every value's key and decodes to token 0. `keys_out` may alias the
  previous keys.
- Row counts, strides and the shard start are runtime arguments; launches
  take 64 rows at most (larger batches launch per 64 rows), and the row
  bucket (16, 32, 64), the previous-token form and the model dimensions are
  compile-time. The anchor and token pointers do not specialize on
  alignment. The `[B]` uint64 key workspace and the int32 arrival counter
  start and end at zero.

#### Algorithm

Every load issues before the first wait: the previous keys (the one dependent
round trip, since they pick the embedding rows), the step's logits tile, then
the shard's projection rows. A program takes 64 shard columns (320 programs
over a 20480-column shard), and its four waves split the rank: a batched
`16x16x32` MFMA whose batch dimension is the wave, as in the decode GEMV, then
one LDS sum. Each program raises its rows' keys with device-scope
`atomic_max`, waits for its raises (`s_waitcnt vmcnt(0)` and a barrier) and
arrives on one relaxed counter; the last arriver exchanges the keys back to
zero and writes them out. Device-scope atomics are performed at the memory
side, so the arrival needs no acquire/release: an `acq_rel` arrival would
write back and invalidate L2 in every program.

## MoE

### gfx1151 routed experts

`gluon_fp8_moe_apply_gfx1151` and `gluon_mxfp4_moe_apply_gfx1151` read the
original linear gate/up and down weights. Each wave computes 16 route rows
with BF16 WMMA and FP32 accumulation. For up to four tokens with at most
one route per eight experts, the first occurrence of each expert in a
16-slot window projects all matching rows. This lets consecutive tokens
share weights without a separate routing pass. FP8 uses this schedule
only for split-K and at most 16 slots. Grouping across windows avoids
repeating the FP8 weight loads for each K split.

Larger batches group route ids by expert. Each expert reserves consecutive
16-row tiles. Adjacent waves visit the same weight columns across tiles.
Both projections scatter to the original slots, so the final FP32 sum
follows top-k order regardless of the order in which slots were assigned.
Invalid expert ids contribute zero. All scratch belongs to the invocation
or graph. Route tables are rebuilt on replay. The launcher accepts at most
16,384 routes and at most 64 routes per expert on average. The route-id
matrix, gate/up and route-output buffers are capped at 32, 32 and 64 MiB
respectively.

Block FP8 decodes E4M3 to BF16 and scales each FP32 partial after 128
columns. Short batches can split at those boundaries, using up to 8 MiB
for partials and reducing them in K order. Otherwise a persistent grid
walks the occupied tiles and fuses gate and up with SwiGLU.
The combine masks loads from dropped routes so the down projection can
write into uninitialized storage. Valid rows are accumulated in slot order.

Dynamic MXFP4 decodes E2M1 weight pairs with an E8M0 scale per 32 values.
The down projection consumes the quantized product of the BF16 SiLU result
and the BF16 up projection. As in the portable kernel, the mantissa shift
is capped at 31 bits so tiny activations round to zero even when the
exponent gap exceeds the word size. The expanded BF16 activations are
shared across output column tiles. If only the loaded module specifies
SiTU or expert parallelism, the same weights run on portable Triton.
For invalid experts, the activation pass skips the unwritten gate and up
values and clears only those route outputs. Every valid route overwrites
its own gate, up and output rows, including on graph replay.

### Packed FP8 routed experts on gfx950

The GLM-5.3 path computes clamped SwiGLU routed experts from BF16 activations
and E4M3 weights with FP32 scales per 128-by-128 weight block. It returns this
rank's contribution; expert selection and cross-rank communication remain
outside the operation.

At checkpoint load, each local expert's weights are packed once into canonical
parameter storage. The loader accepts complete local rows and aligned gate/up
halves, and rejects partial input-column writes before modification. Runtime
keeps no duplicate linear weight bank or unpacking step.

For small, fully local batches, warp-level FP32 arithmetic streams packed
weights and remaps activation loads. Other supported batches quantize the BF16
input into E4M3 groups and use public scaled matrix multiplication. Both paths
perform gate/up projection, clamped activation, and down projection. The matrix
path reuses existing route sorting and shared activation quantization.

### gfx950 block-FP8 expert dequantization

`gluon_fp8_block_dequantize` expands E4M3 experts `[E, N, K]` with one FP32
scale per 128-by-128 block to BF16 once at load, for the prefill copies of
block-FP8 experts. Each program dequantizes one 256-element tile of one
expert. Offsets inside an expert stay int32, which the launcher asserts, and
the expert base is added in int64, so the tensor may hold more than 2^31
elements (GLM-5.3-Flash MTP experts at tensor parallel 2).

### gfx950 latent input projection

The Kimi K3 prefill path projects one packed BF16 input weight into router,
routed-latent, and shared-expert inputs. Automatic selection uses the
small-batch Gluon kernel through 320 tokens, a mid-range Gluon tile for
321-1280, and the large-M Gluon tile from 1281 tokens. The portable packed
Triton kernel remains available for other shapes and devices.

#### Contract

- The input is contiguous BF16 with shape `[M, 7168]` for any `M >= 1`.
- Router `[896, 7168]`, routed `[3584, 7168]`, and shared gate/up
  `[1536, 7168]` weights must be consecutive row views of one packed allocation.
- Outputs are FP32 router logits, BF16 routed latents, and a BF16 768-wide
  shared input after SiTU. Positive gate clamp and optional linear clamp values
  are applied in FP32.

#### Algorithm

The mid-range path uses `128 x 128 x 64` tiles through 640 tokens and
`256 x 128 x 64` tiles from 641 to 1280 tokens. Both use eight waves, vectorized
loads, padded LDS layouts, and a three-buffer K pipeline to overlap data
movement with MFMA. The 256-row tile also orders workgroups to reuse weight
tiles within each XCD, starts each XCD's K loop at a different eighth of K and
wraps around, so the XCDs spread their activation reads over K instead of all
reading the same columns at once, and runs its leftover K tiles inside the
pipeline. The 128-row tile keeps the plain launch order and an unpipelined K
tail, which measured faster on MI355X. Column tiles follow the packed output
boundaries: the kernel stores router logits as FP32 and routed latents as BF16,
and shared gate/up pairs apply SiTU in registers before writing the BF16 shared
input. The kernel masks tail rows.

The large path uses an eight-wave `256 x 256 x 64` double-buffered MFMA/LDS
warp pipeline. Its 128-column accumulator halves route FP32 router and BF16
latent/shared stores independently, with tail rows and columns masked. Unlike
the mid-range path, it materializes BF16 gate/up values and applies SiTU in a
separate Gluon kernel.

### gfx1250 latent input projection

The same Kimi K3 packed projection as the preceding gfx950 entry, with
separate decode and prefill launchers because the shape changes character
with the batch. Decode streams the whole 86 MB weight past a handful of rows
and is bound by memory; prefill is bound by arithmetic. Every path is a
single launch.

#### Contract

Input, weight, and output shapes and dtypes are the gfx950 entry's. Two
things differ:

- Automatic dispatch selects the decode launcher for 1 to 64 tokens and the
  prefill kernel from 129; the range between them retains the Triton kernel.
- The packed tensor passed alongside the three weights must be their
  consecutive view. The kernels read only it, so the launchers reject a
  packed tensor the weights do not live inside.

#### Algorithm

Decode is one launch that streams the weight once. Every output tile goes to
one consumer, and a shared-region tile always holds matching gate and up
columns, so SiTU never needs a second kernel.

- From 17 tokens, `gluon_latent_input_decode_nosplit_gfx1250` gives each
  workgroup the whole reduction for a 32-column tile built from two 16-row
  weight slices: adjacent rows in the router and routed regions, the gate
  rows and the up rows 768 below them in the shared region. Its 188
  workgroups each stream 256-wide K steps through six TDM buffers,
  with one warp per 16 rows of the 32- or 64-row tile.
- Up to 16 tokens one row tile leaves those 188 weight streams too few to
  saturate memory, so `gluon_latent_input_decode_gfx1250` gives each
  one-warp workgroup a single 16-row weight slice through eight 256-wide
  TDM buffers. The 280 router and routed slices stream the whole reduction
  and store directly. The 48 gate and 48 up slices of the shared region
  split it in two, launch first, and so finish early enough to hide their
  exchange: each stores an FP32 partial at device scope, drains its stores,
  and bumps its column block's arrival counter. The last arrival sums the
  partials in split order, so results are deterministic, applies SiTU, and
  rearms the counter for the next launch or graph replay. Each stream keeps
  its own counter buffer, which the launches ordered on it share.

Prefill is one launch too, the clustered warp-pipeline schedule of the
dense large-M GEMM in `gfx1250/gemm/fp16/mm.py` with no split, accumulating
in FP32 over 128-wide K steps. Each CTA computes two `256 x 128` half tiles
on eight warps: 128-row slices of two consecutive panels of the router and
routed regions, or 128 gate rows with the up rows 768 below them, so the shared
region finishes SiTU in the epilogue with no BF16 gate/up buffer or second
launch. CTAs run as 1 x 2 clusters whose TDM loads multicast the activation
panel to both, with a cluster barrier per K tile. The router region rounds
up to whole 256-row panels, so no panel holds both router and routed
columns; the 4480 columns take nine clusters and the shared region three.
Below 1281 tokens every 256-row tile already fits in one wave, so the
kernel switches to `128 x 128` half tiles on unclustered CTAs, which
finish sooner.

Each K tile is consumed in two half-K steps of an LDS-read stage and a WMMA
stage (`warp_pipeline_stage`), and the two warps that share a SIMD run a
stage apart, so one reads LDS while the other issues WMMA. Operands sit in
partitioned LDS layouts that split each panel across the two LDS
partitions, so paired waves read different partitions in one instruction.
The next K tile streams into the other of two TDM slots meanwhile, issued
by one warp per SIMD. Clusters are renumbered so each of the eight XCDs gets
a contiguous run of the `GROUP_M`-grouped tile order, which keeps the CTAs
that share A or B rows on one L2. The epilogue writes `sigmoid(x)` as
`(1 + tanh(x / 2)) / 2`, so the whole activation runs on the hardware tanh.
Each half tile is staged in the freed operand LDS and written by one TDM
store, clipped at the last row and at the router width, so FP32 router
logits reach memory without a round trip through BF16.

All kernels mask partial row tiles, so they accept any token count.

### gfx950 fused router and sigmoid-bias top-k

`gluon_router_sigmoid_bias_topk_gfx950` (`moe/router_sigmoid_topk.py`) serves
`moe_topk(None, score_function="sigmoid", hidden_states=, gate_weight=)`:
DeepSeek-V3 `noaux_tc` routing with one expert group over a plain BF16
router, in one launch instead of the router GEMM (two hipBLASLt kernels at
decode sizes) and the top-k kernel. `MoEBlockFusion.ROUTER_TOPK` uses it.

#### Contract

- BF16 tokens `[M, H]` (unit inner stride), contiguous BF16 weight `[E, H]`,
  `[E]` correction bias; `1 <= M <= 32`, `H % 512 == 0`, `1 <= E <= 512`
  (GLM-5.3 routes 256 experts, GLM-5.3-Flash 288). Returns FP32 weights and
  int32 ids `[M, top_k]` ordered by descending choice.
- Logits are FP32 sums rounded to BF16, as the separate GEMM returns them;
  only the FP32 summation order differs from hipBLASLt's. Scores are
  `sigmoid` rounded to BF16, selection is by `score + bias` in FP32 with ties
  to the lower expert id, and the selected BF16 scores are summed, divided
  and scaled in BF16 (the torch reference on BF16 logits and the decode
  route kernel). The prefill route kernel this replaces for 17-32 tokens kept
  the scaled weights in FP32.
- Zeroed int32 arrival counters (one per token tile, plus one counting
  routed tiles) come from `zeroed_state`; the launch leaves them zeroed.
- The token count is a runtime argument; one binary serves each launch
  shape.
- Given the A4W4 experts' prepared routing
  (`prepare_gluon_mxfp4_a4w4_moe_routing_gfx950`, the plan's
  `prepare_routing`), the launch also does their prep launch's work, so the
  experts skip it: trailing programs quantize the tokens to MXFP4, and the
  last token tile to be routed groups every route by expert with the prep's
  grouping program. The buffers hold what the prep launch writes, so the
  experts' output is bitwise unchanged.

#### Algorithm

Programs enumerate `(token tile, K split, expert tile)`: a token tile holds
one token per wave (the first rows of a 16-row MFMA tile), a program covers
16 experts per wave (the last expert tile reads zeros past `E` and stores
nothing there), and its BF16 weight slice is loaded once into registers and
multiplied with `V_MFMA_F32_16X16X32_BF16`. Each program writes its FP32
partial through to memory and bumps the token tile's arrival counter; the
last one sums the partials in split order and routes the tile, one token per
wave, as a tournament: a lane owns `ceil(E / 64)` experts, `V` consecutive
ones (one vector load per split) in each of `G` groups of `64 V` (`V` the
largest power of two dividing `ceil(E / 64)`: GLM-5.3's 256 experts are one
group of 4 a lane, GLM-5.3-Flash's 288 five groups of one, so no lane holds
padding). Each of the `top_k` rounds is the lane's max over its keys (with
one group, the head of keys sorted once) and one cross-lane max of one 64-bit
key per lane (two 32-bit maxima); the winning key then drops out. A key holds
the order-preserving choice bits over the inverted expert id and the BF16
score, so the winner carries its weight and ties go to the lower id.
A launch takes 512-wide K splits on 4-wave programs while all its programs
run at once on the CUs, so the switch follows the router's size and the CU
count; then 256-wide splits on 8-wave programs, which halve the token tiles.
Past 32 tokens the token tiles re-read the weight too often to beat the
separate GEMM and top-k kernels; past 512 experts the routing tournament and
the partial-logit reads cost too much (and from 2048 experts the routing
spills registers).
hipBLASLt's decode router GEMM (`MT16x16x1024`, workgroup `16_4_4`: local
split-U 4, used from 20 to at least 256 tokens) accumulates each wave's
256-wide K chunk of every 1024 in order and sums the four waves in order,
so a launch with 16-token tiles over those four K partitions, and the
per-row top-k kernel's weight arithmetic, reproduces the separate path's
logits, ids and weights bit for bit (GLM-5.3 routers, 33-128 tokens). It
was still slower at 64 tokens than the GEMM, top-k and prep launches: each
partition sums six chunks in order, so each program streams six chunks of
weight and tokens, and the 16-row top-k adds its own latency on top.
Taking over the A4W4 prep saves its launch but puts the sort after the
routing, on the router's critical path, which gives back part of the saved
launch.

### gfx950 softmax top-k routing

`gluon_softmax_topk_gfx950` serves `moe_topk(score_function="softmax")`
(the Qwen3.5/3.8 router) in one launch, replacing `torch.topk`, the bitonic
sort, a softmax and two casts.

#### Contract

- FP16, BF16 or FP32 logits `[tokens, experts]` with a contiguous expert
  dimension, at most 1024 experts and top-k at most 32. Returns FP32 weights
  and int32 or int64 ids `[tokens, topk]`, ordered by descending logit.
- Ties select the lowest expert id first (`-0.0` ties with `+0.0`), as the
  NVIDIA Triton kernel does; PyTorch leaves the order unspecified.
- With `renormalize` the weights are a softmax over the selected logits,
  which equals the full softmax renormalized over the selection; otherwise
  they are the full-row softmax probabilities. Both are scaled by
  `routed_scaling_factor`, a runtime argument.
- The token count is a runtime argument; one binary serves every batch.

#### Algorithm

One wave owns one token row and holds its logits as integer keys: the
order-preserving bits of the value above the inverted expert id (32-bit keys
for 16-bit logits, 64-bit for FP32). Keys are unique, so each of the `topk`
rounds is one wave max reduction followed by clearing the winning key. The
selected logits come back exactly from the key bits, so no second gather is
needed. The ids and weights collect in registers and leave with one buffer
store each.

### gfx950 squared-ReLU expert routes and per-expert norm

`gluon_relu2_moe_routes_gfx950` (`moe/mxfp4/relu2_routes.py`) serves
`relu2_moe_routes` for MXFP4 expert weights whose hidden and intermediate widths
are multiples of 128 (BF16 weights keep the Triton kernel), and
`gluon_expert_norm_combine_gfx950` (`moe/expert_norm_combine.py`) serves
`expert_norm_combine`. Both return the bits of the portable Triton kernels in
`tokenspeed_kernel/ops/moe/_triton/relu2.py`.

#### Contract

- Routes: contiguous BF16 `x [tokens, H]`, int32 or int64 global expert ids
  `[tokens, top_k]`, packed E2M1 weights `up [E, I, H / 2]`,
  `down [E, H, I / 2]` with E8M0 scales `[E, I, H / 32]`, `[E, H, I / 32]`.
  Returns `[tokens * top_k, H]` in BF16 or FP32, with zero rows for routes to
  other ranks' experts. `x` must be smaller than 2 GiB (its row copies use
  32-bit buffer offsets from its base; `relu2_moe_routes` passes
  `buffer_offsets_fit_int32` and takes the Triton kernel for a larger `x`);
  the BF16 intermediate and an expert-major weight bank may exceed it.
- The up projection rounds to BF16 before squaring its positive part in FP32
  and rounds back to BF16 for the down projection.
- Combine: BF16 or FP32 routes `[tokens * top_k, H]`, ids and BF16 or FP32
  weights `[tokens, top_k]`, FP32 gains `[E, H]`; FP32 `[tokens, H]` out, bit
  for bit the Triton kernel's.
- Token and route counts are runtime values: the grids follow them, and only
  the row-tile height and the plan's counting step, bucketed by the route
  count, are compile-time.

#### Algorithm

Three launches. The plan (`gluon_relu2_moe_routes_plan_gfx950`,
`moe/mxfp4/relu2_routes_plan.py`) zeroes the output rows of nonlocal routes and
places the local routes, sorted by expert and then by route, with each
expert's start and its exclusive end in the grid of row tiles; every placing
program histograms all route ids, so programs need no communication.

Each projection launches a static grid bound of row tiles times output column
blocks, tile-major, so active tiles dispatch first and the trailing programs
exit after reading the tile ends. A program owns `BLOCK_M` routes of one
expert (16 rows up to 3072 routes, 32 up to 4096, else 64) and `BLOCK_N`
output columns, and streams K in `BLOCK_K` blocks: the packed weights, their
E8M0 scales and the gathered input rows go straight to LDS (`buffer_load ...
lds`, `STAGES` blocks in flight), into the padded operand layouts of
`compute_efficient_padded_shared_layout`; each wave's copy fills one
contiguous KiB of them. Each block upcasts the weights with
`v_cvt_scalef32_pk_bf16_fp4` into the A operand of a transposed BF16 MFMA
(16x16x32 for 16- and 32-row tiles, 32x32x16 for 64-row tiles, warps along
the output columns) whose B operand is the input tile, so the accumulator is
`[BLOCK_N, BLOCK_M]` and route columns never mix; the K order of the
accumulation is the Triton kernel's, hence identical sums. Masked copies read
out of bounds, which the buffer loads turn into zeros; absent routes feed only
accumulator columns that are never stored. The up projection gathers each
route's token row of `x` and stores its activations in plan order; the down
projection reads a tile's rows from one int64 base, so the intermediate has
no 32-bit bound, and stores each output row by route.

The row-tile bounds count every route in `topk_ids`; on any EP layout a local
expert averages `routes / num_experts` of them. The router's expert count is
not an input, so the bounds are 12 and 16 routes an expert of a 256-expert
router. Other routers get the same results, since every tile height
accumulates in the same K order, at a tile height that may be slower.

Three details keep the copies pipelined. The expert index and the tile's
first row go through `readfirstlane`, since buffer descriptors built from a
value the compiler cannot prove wave-uniform turn every load into a waterfall
loop. Every
operand, the scales included, travels as a direct-to-LDS copy, and the loop
peels its last `STAGES - 1` blocks instead of skipping copies conditionally:
a register load or a conditional copy among the copies makes each
`wait_group` wait for all of them. A step starts its successor's copies before
reading its own stage from LDS.

The combine runs one program per token over its `top_k` slots in order:
BF16 rounding, the RMS reduction in the Triton kernel's per-lane layout, the
gain, BF16 rounding and the weighted FP32 sum, with `enable_fp_fusion=False`.
It loads the token's ids and routing weights together before the first slot
(every thread holds all of them and picks a slot's in registers; the expert
goes through `wave_uniform_i32` for the gain's buffer base), so the slots do
not each wait on a scalar load.

### MXFP4 sorted experts

The gfx950 block-sorted path uses native scaled matrix instructions for MXFP4
activations and weights. Stage 1 fuses the gated activation and intermediate
quantization; stage 2 applies route weights and combines expert outputs.
Expert tiles support 16, 32, 64 and 128 rows. Sparse route counts select smaller
tiles to limit per-expert padding, while dense routes retain larger tiles to
amortize weight loads. This does not change activation precision or routing.

Both stages stream routed-expert weights with non-temporal loads (`.cg`)
when `tokens * top_k <= global_experts * min(block_m, 32)`. EP ranks count
routes before the sort drops nonlocal experts. Denser launches keep the
default policy so later row tiles can reuse weights from L2. On MI355X,
streaming reduced the DeepSeek-V4.1 Flash TP4 decode step at 24 requests
from 12.89 to 12.65 ms. With Kimi K3 TP8 at 3,072 tokens, streaming on
64-row tiles slowed the MoE by 9.86%. Capping the threshold at 32 routes
per expert brought it back to 661.58 us versus 661.70 us at baseline.

Over N16 weights a 64-row stage-1 tile runs four waves across 256 interleaved
gate/up weight columns (128 outputs), two waves per SIMD; narrower tiles load
weights two K tiles ahead. Stage 1's SiTU builds both `tanh` factors and the
sigmoid from `exp2` with one approximate division: libdevice `tanh` and IEEE
divisions cost about as much issue time as the K loop. Its MoE output is
within about 5e-5 relative L2 of the libdevice form.

Scale storage keeps its 32-row CDNA4 layout even for 16-row expert tiles.
Each such tile reads and writes its own half of the scale panel; expert
boundaries need not coincide with panel boundaries.

E2M1 activation tiles of 32 or more rows (64 or more in stage 2) sit in LDS
in the row order of `compute_efficient_padded_shared_layout`, and the
direct-to-LDS copies follow that order, so each wave still writes one
contiguous 1 KB run. With rows in order, the 16 rows that one
`ds_read_b128` of the MFMA operand serves together share banks: 4-way for
128-byte rows (stage 1, both wide tiles), 2-way for 64-byte rows (stage 2).
A 16-row tile is one or two 1 KB copies, too few to spread its rows over
the banks, and keeps its row order. So do 32-row stage-2 tiles: they read
with 2-way conflicts only, and reordered they measured 1% slower.

For TP E2M1 inputs through 2048 tokens, stage 2 combines routed outputs directly
with BF16 atomics. Two adjacent columns per lane match packed atomic stores;
column-first workgroup order distributes concurrent updates across the output.
This avoids the per-route partials buffer and FP32 reduction kernel, at the cost
of order-dependent BF16 rounding. Stage 2 clears the destination on each call
and graph replay. Larger token counts retain the FP32 reduction path.

### Wide E2M1 prefill tiles

The gfx950 MXFP4 `fused/tuning.py` grouped table sets `wide_tiles` for
4096 x 4096 experts with 32 or 64 of 256 experts local from 192 rows.
Both GEMMs then use wide tiles on 64-row sort blocks.

Sorted SiLU prefill at TP8 (all 256 experts local, top-8) uses the same
tiles at 2049–8192 rows. Each rank projects the 4096 input columns to 512
intermediate columns. Down reads all 4096 gathered columns and writes 512 per
rank. This halves the sort padding unit at 2049–4096 rows. Warmup and
execution share this choice. The ordinary deferred down projection reads
512 columns per rank and keeps its own schedule.

The gate/up GEMM's wide tile is 64 rows by 256 interleaved gate/up weight rows
(128 outputs) on four waves, each wave owning 64 weight rows for all 64 rows,
so it reads the activation tile from shared memory once per K tile.
Activations are copied two K tiles ahead through three shared-memory slots,
and weights and scales load one K tile ahead. The epilogue splits gate from up
in registers and quantizes the 64 x 128 output in one pass. A 128-row sort
block is two such tiles with the block's expert. Every output element sees the
same MFMAs in the same K order as the general tile, so the bits are the same.

The down GEMM's wide tile serves reduce mode: 64 rows by 256 columns on four
waves through the same K loop as the gate/up tile (256-wide K tiles,
activations two ahead). Each element accumulates the same 128-wide MFMA steps
in the same order as the general 128-wide K tile, then rounds once to BF16;
the 64 x 256 tile is redistributed once and each route's row stored as one
contiguous span. Both tiles take row, route and token counts at run time, and
address an expert's weights and the sorted intermediate past 2^31 bytes in
64-bit offsets. Measured on MI355X (one EP4 rank, served EP facade) they are
faster than the general tiles from 3k to 24k rows; the table row spans 192
rows up to the stage-1 launcher's 2^31-byte activation bound.

### gfx950 BF16 expert routes

`gluon_bf16_moe_routes_gfx950` serves `bf16_moe_routes`, the unweighted
expert (down-projection) output of every route, replacing the portable Triton
kernel, which loops over every local expert in every program. Up to 16 tokens
take the direct decode kernels (`moe/fp16/routes_decode.py`), larger batches
the grouped prefill kernels (`moe/fp16/routes_prefill.py`).

#### Contract

- Contiguous BF16 `x [tokens, hidden]`, gate/up weights
  `[experts, 2 * I, hidden]` (gate rows first) and down weights
  `[experts, hidden, I]` for intermediate size `I`, with `hidden % 512 == 0`
  and `I % 256 == 0`; global expert ids `[tokens, topk]` with `topk` in
  {1, 2, 4, 8, 16}.
- Writes the output of every selected local expert to row
  `token * topk + slot` and zeros for routes to non-local or invalid experts.
  A token may select one expert in several slots.
- Both GEMMs accumulate in FP32; the SwiGLU intermediate is rounded to BF16
  between them.
- The token count is a runtime argument. Other shapes, and route buffers or
  an expert's gate/up weights of 2 GiB or more (`buffer_offsets_fit_int32`),
  select the Triton kernel.

#### Algorithm

Decode launches one program per output tile and route for each GEMM. The
first route that selects an expert gathers every token routed to it into one
16-row MFMA tile and streams the expert's weights once; later routes of the
same expert exit. The waves split K and reduce through LDS once, as in the
dense decode GEMV.

Prefill zeroes the rows of non-local routes, then packs each expert's routes,
in route order and without atomics (per-block histograms, one prefix sum and
a stable scatter). The standard plan uses 256-row tiles plus at most one
128-row remainder. For 32 local experts with hidden and intermediate widths
of 4096 and top-k 8, batches of 17 through 384 tokens use 128-row tiles.
The last 1 to 64 routes of each expert use one or two 32-row streaming
tiles to reduce wasted work. A larger remainder uses a single 128-row tile
to limit weight reads. Warmup runs one batch of each plan when the configured
batch limit allows it: 17 tokens, and one more than the largest tuned limit.

For 128- and 256-row tiles, both GEMMs run the eight-wave tile of the BF16 prefill
kernel and gather activation rows through the sorted route ids. Programs are
numbered over the live tiles only, so the XCD remap spreads them over all
eight XCDs.

### MoE route from precomputed top-k

`_precomputed_topk_route` builds the ragged expert metadata, gather/scatter
indices and gate scales from `[M, topk]` ids and weights in one launch for
any `M * topk <= 65536`, replacing the torch stable argsort, scatter-add
histogram and two metadata kernels. Rows are stably sorted by expert,
bit-identical to `_route_from_topk_torch`; ids outside `[0, E)` sort last with
a zero gate and count in no slice. Each program owns 64 rows and builds the
full and preceding-chunk expert histograms with LDS atomics, so it places a
row at `offset[e] + earlier[e] + rank-in-chunk` without a global sort. Every
program re-reads all ids, so work grows as `G^2 / 64` while the torch route
grows about linearly; the `G` cap sits below their crossover, and larger routes
use the torch route. Five trailing programs write the block offsets and
schedules, one per block size.

### MXFP8 SiTU experts

On gfx950, the MoE API selects Gluon kernels with MXFP8 activations and MXFP4
weights for EP8 SiTU experts with a 3072-wide intermediate and supported clamp
settings. The `input` activation policy selects
BF16-activation decode for eligible batches of up to four tokens; explicit
`fp8` uses MXFP8 throughout.

Weight preparation interleaves gate/up weights and arranges weights and scales
for tiled loads. MXFP8 and BF16-activation kernels share one prepared
weight bank.

#### Algorithm

Starting from BF16 activations and precomputed top-k expert IDs and weights:

1. **Sort routes** into padded blocks for local experts, preserving repeated
   expert selections as distinct slots. Zero the output during route scatter.
2. **Quantize inputs** to E4M3 values with one E8M0 scale per 32 values.
   Values remain in token order; only scales are gathered into sorted-route
   order.
3. **Gate/up GEMM + SiTU** uses scaled matrix instructions and FP32
   accumulation, fusing the activation into a BF16 token-slot intermediate.
4. **Quantize intermediates** to MXFP8, keeping values in token-slot
   order and scales in sorted-route order.
5. **Down GEMM + weighted combine** accumulates in FP32, applies route
   weights, and atomically adds BF16 results into each token's output row.

Batches of up to 1024 tokens use 32-row expert tiles to reduce padding;
larger batches use 128-row tiles. With 32-row tiles, quantization and
sorted-scale production share a launch. Small route sets use a two-launch
sorter; larger route sets use four phases. Blocks beyond the valid routed
prefix skip work.

Both GEMMs overlap loads with matrix computation using double-buffered shared
memory. Phased operand loading and scheduling barriers limit live registers;
compiler-inserted shared-memory barriers provide inter-wave synchronization.

### Finding routes inside the gfx950 MXFP4 gate/up GEMM

For top-8 routing, each stage 1 workgroup can look up its own expert tile
directly from the token-ordered IDs. With four subgroups, the following
[route-tiled schedules](gfx950/moe/mxfp4/README.md) pack each run of 16
slots into a hit count and a 16-bit mask.

- TP8/EP1 with 256 local experts and route capacity 32, 64 or 128.
- TP4/EP4 with 64 local experts and 32-route tiles. The capacity is 64 for
  56–64 rows and 128 for 65–128 rows. With aligned scale words, one
  workgroup handles one gate/up tile. A bound on each expert's unused
  slots lets the host size the grid without reading device counts.

A prefix scan over at most 64 counts locates the run for each tile member.
For example, if the first run holds three matches, the fourth match is
the first set bit of the next nonempty run. Selecting bits in slot order
keeps the activation and output rows unchanged. The same capacity can
serve different tile heights. The separate grouping launch above capacity
128 keeps its original lookup.

### Precomputed expert sort for the A8W4 SiTU decode

The expert-sorted A8W4 decode in `gluon_mxfp4_fp8_precomputed_situ` sorts
its routes with `gluon_moe_sorting` (16-row blocks) before the stage GEMMs.
A caller that already holds that metadata for the same routes passes
`sorted_routes=(sorted_ids, sorted_weights, sorted_expert_ids,
num_valid_ids)`, and the wrapper checks the buffers' shapes and dtypes against
`gluon_moe_sorting`'s and skips the sort. The Kimi K3 router
`kimi3_sigmoid_bias_topk_sorted` (tokenspeed-kernel) writes it while routing.
The stage GEMMs do not depend on the order of routes inside an expert's
blocks, so either sort gives the same output bit for bit.

### N16 expert banks for the gfx950 A8W4 SiTU experts

The A8W4 SiTU tensor-parallel experts on gfx950 also read MXFP4 banks in the
N16 layout when a plan asks for it (`moe_plan(expert_layout="n16")`). Their
results are bit-identical to the default gdot128 layout. The N16 prefill
takes E2M1 activations only.

### Expert-sorted A8W4 SiTU decode on gfx950

With a 384-wide intermediate and every expert local (Kimi K3 TP8),
`gluon_mxfp4_fp8_precomputed_situ` sorts 2-288 decode rows by expert into
16-row blocks (`A8W4_SORTED_DECODE_ROWS`). The bound keeps 48 requests'
6-token verify off package prefill, whose 16-row expert tiles are mostly
padding at a few rows per expert. A stage-1 tile computes W13 and SiTU for one
block and a stage-2 tile one W2 column slice of it. On the N16 bank:

- 16-48 rows run both stages in one launch. Stage-1 programs come first in id
  order; each writes its intermediate through to memory and counts itself in
  its block's ready word (one 128-byte line per block). A stage-2 program
  waits until its block's stage-1 tiles have counted; programs issue in id
  order, so it only waits on programs already running. Every launch leaves
  each counter at a multiple of its period, so a device's launches share one
  buffer and must not run concurrently. The buffer is allocated at the first
  eager call, inside the zeroed-state region registered through
  `add_state_region_setter` so that it survives a memory release; a launch
  captured before then takes the two-launch path.
- In that launch and from 24 rows, stage 1 splits K across the CTA's four
  warps and streams the weights straight into registers, without an LDS ring.
- Each launch deals the valid blocks' tiles to the eight XCDs in contiguous
  runs, so a block's tiles share one L2, and stage 2 reads its E8M0 scales as
  aligned 32-bit words, each holding two N16 tiles' scales of two K tiles.

### gfx950 dynamic-MXFP4 (A4W4) SiLU experts

`gluon_mxfp4_a4w4_moe_apply_gfx950` runs the experts of MXFP4 checkpoints that
quantize activations to MXFP4 at runtime (`internal_activation_dtype="mxfp4"`,
for example Quark MXFP4), with precomputed top-k and SiLU or SwiGLU (optionally
clamped). It replaces the portable Triton path on gfx950. The deferred-finalize
EP kernel that also serves EP1 at 512 intermediate values a rank
(`gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply`) is selected only by
callers that defer the finalize (Muse Spark), so callers that finalize, such as
GLM-5.3 at TP4, take this kernel, which runs their MoE block faster. That
kernel is several times further from the checkpoint semantics below (relative
RMS error 3.1% vs 0.17% on random TP4-shaped experts), so the switch changes
TP4 outputs.

#### Contract

- BF16 input `[M, H]` with `H % 512 == 0`; intermediate `I % 64 == 0`.
- Weights use the N16 bank layout of `moe/mxfp4/n16_weights.py`, shared with
  the MXFP8 pipelines, so a wave reads a weight fragment with one contiguous
  load. Wrapped `weight_loader`s keep checkpoint updates working.
- Numerics follow the Triton path bit for bit up to FP32 accumulation order:
  activations take a per-32 E8M0 scale (Quark's "even" mode) and saturating
  E2M1 round-to-nearest-even; gate, up, SiLU and their product are rounded to
  BF16 before the intermediate is requantized; per-route BF16 outputs are
  summed in FP32 in slot order. Expert ids outside `[0, E)` contribute zero.
- A clamped SwiGLU (GLM-5.3-Flash, limit 10) caps the gate at the limit and
  clamps up to `[-limit, limit]` before SiLU. The limit is compiled into the
  gate/up kernels per model; 0 means no clamp.
- The launch returns the combined `[M, H]` output or, with
  `do_finalize=False`, the BF16 per-route rows `[M * top_k, H]` in token order
  (zero for dropped routes) with their FP32 weights. The kernel declares
  `deferred_finalize_is_slot_sum`, so a caller that folds the finalize into
  another kernel (`moe_finalize_gate_add`, the row-owned fused all-reduce) or
  runs `moe_finalize_add_shared` reproduces the combine bit for bit.
- Optionally the layer's MXFP4 shared expert runs in the same launch as one
  more expert (`I % 128 == 0`), handed over once through the plan's
  `fuse_shared_expert` hook. It uses the routed experts' SwiGLU, clamp
  included, and matches the separate shared expert bit for bit up to FP32
  accumulation order. A deferred output holds its `[M, H]` rows after the
  routed ones.
- The quantized tokens and the route grouping can come from an earlier
  launch: `prepare_gluon_mxfp4_a4w4_moe_routing_gfx950` (the plan's
  `prepare_routing`) makes the buffers, the fused gfx950 router fills them,
  and the apply takes them as `routing_prepared`, skipping its prep launch.
  The router's ids are always in `[0, E)`, so no route row needs zeroing.

#### Algorithm

A launch does four things:

1. **Prep.** Quantize the activations to MXFP4 and group the routes by
   expert. One program groups up to 8192 routes with LDS atomics, laying out
   each expert's routes in whole tiles; larger sets use `gluon_moe_sorting`.
2. **Gate/up GEMM** with fused SiLU-and-mul, requantizing the intermediate to
   MXFP4.
3. **Down GEMM**, writing BF16 per-route rows.
4. **Combine** in slot order, skipped with `do_finalize=False`. When the next
   operation is a hyper-connection combine-norm, the deferred finalize runs
   inside that launch (`triton_hyperconnection_finalize_combine_norm`, bitwise
   the same), one launch shorter.

Both GEMMs are scaled `e2m1 x e2m1` MFMAs that load weights straight into
registers. Every schedule computes each route row on its own and combines in
slot order, so all schedules produce the same bits; which one runs is purely a
performance choice by batch size and expert width.

- **Decode stages** (MTP verify batches and small prefill chunks). Each
  program takes one expert group and column tile, loads the expert's weights
  for the whole K into registers once, and runs the group's routes through
  them 16 at a time. Nothing re-reads these weights, so they load
  non-temporally (`.cg`): every touched expert's weights are read from memory
  once, all in flight together, and the activation loads are issued right
  behind them so nothing waits for a later weight load. Experts narrow enough
  to keep their gate/up weights in registers (such as Qwen3.8) do so.
  Small grids use two waves per 32-column gate/up tile when all tiles,
  including those of the shared expert, fit one per compute unit. This
  distributes the same weight loads over twice as many workgroups. Wider
  experts (such as GLM-5.3) stream their weights in 16-route blocks and
  move to the block stages beyond five routes per expert.
- **Block stages** (prefill). Routes run in blocks of 32 or 64 rows of one
  expert, taller when experts have more routes. Waves share activations
  staged through an LDS ring, and each block's programs stay on one XCD so L2
  serves the weight and activation re-reads. The down GEMM keeps W2 in
  registers and streams chunks of an expert's route rows through it; with
  many routes per expert, a persistent down GEMM walks consecutive blocks and
  keeps an expert's W2 resident across them. Its activation rows of 256 bytes
  or more (`I >= 512`) sit in LDS in the conflict-free row order of
  `compute_efficient_padded_shared_layout`; 128-byte rows keep their order
  (2-way conflicts, measured faster than reordered).
- **Large prefills.** When the per-route rows would outgrow the Infinity
  Cache, the down GEMM and the combine run over column slices of the output so
  each slice's rows stay cached; the result is unchanged.
- **Fused shared expert.** Its rows lead the routed rows in every stage, so
  they start first and spread over all XCDs.

Alternatives that produced the same bits but ran slower were dropped: one
launch for both decode stages, combining inside the down GEMM, folding the
prep into the GEMM stages, and staging weights through LDS. The block stages
remain limited by L2 traffic from weight re-reads and by dependency waits,
not by MFMA throughput.

### RDNA4 dynamic-MXFP4 (A4W4) experts

`gluon_mxfp4_moe_gfx120x` runs the routed experts of dynamic-MXFP4 checkpoints
(`internal_activation_dtype="mxfp4"`, for example Quark MXFP4) on gfx1201, from
one token to long prefills.

#### Contract

- BF16 `x [M, H]`, `H` a multiple of 512 up to 8192, precomputed top-k ids
  (int32 or int64) and weights, and packed E2M1 banks in checkpoint order with
  one UE8M0 scale per 32 values: `w13 [E, 2I, H/2]` (gate rows first) and
  `w2 [E, H, I/2]`, `I` 128, 256 or 512. SiLU or standard SwiGLU; no clamp, bias
  or EP.
- For finite inputs, numerics follow the portable experts bit for bit up to
  FP32 accumulation order: activations are quantized as `mxfp4_quantize` does,
  and gate, up, SiLU and their product are rounded to BF16 before the
  intermediate is requantized. The portable combine sums the BF16 route rows.
- Expert ids outside `[0, E)` contribute zero. Plans that need a deferred
  finalize select the portable experts.
- Row and route counts are runtime arguments of the kernel.

#### Algorithm

The portable routing lists every expert's routes, and the dense decode GEMM's
quantizer writes the activations as int8 at twice their value. Then one launch
computes all route rows. A program takes a block of up to 32 routes of one
expert, which it finds from the experts' route counts, and runs the whole
expert, so it reads the weights once and keeps the intermediate in shared
memory. A wave computes 32 gate and 32 up columns and later 32 output columns
at a time.

Weights are expanded to int8 as well, with two `v_perm_b32` lookups for four
values, and multiplied with `v_wmma_i32_16x16x16_iu8`. A 32-value group is exact
in int32; it is scaled and added in FP32. The portable experts use the BF16
WMMA, which is slower and needs twice the registers for its operands.

Three things keep the program from waiting for memory:

- Each wave loads eight groups of a weight row, one 128-byte cache line, at a
  time. Loading group by group rereads most lines from memory, because the other
  programs evict them in between.
- Blocks of up to 16 routes, the usual size in decode, load the next line while
  they multiply the current one. Their run time is mostly the time to read the
  weights. Larger blocks spend the registers on 32 rows instead.
- The activations of a block are copied to shared memory, up to 32 KiB at a
  time, so that no wave reads them again or holds their addresses.

The program takes at most 192 registers per wave, which lets two programs of 16
waves (`I` 512) run on each workgroup processor. At `I` 128 and 256 shared
memory sets the limit, 24 waves.

#### Small batches

With `H` 2048 and up to half a route per expert (16 rows at top-8 for 256
experts) few routes share an expert, so the op runs each route on its own
instead of grouping them: quantizer, gate/up projection, requantization
(`gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x`) and down projection. A
program of `gluon_mxfp4_moe_decode_gfx120x` reads its route's expert id and
reduces its rows with the dense decode GEMM's integer E2M1 dot and
`v_ldexp_f32`. A wave holds one gate/up row, two groups to a lane; the 512-,
256- and 128-wide down reductions split it into two, four and eight rows. Every
route adds two idle programs to a projection: a launch of exactly 2048 waves,
which one token at `I` 128 would need, takes about 10 us longer on the R9700
than a slightly larger one.

A route reads its expert's whole bank, so the cost grows with the route count,
while the grouped experts read a bank once per block of routes. With the routes
of real prompts on 256 experts the two break even at 0.7 to 0.9 routes per
expert, with random routes on 32 to 256 experts at 1.3 or more. At the limit
running each route on its own is at least 1.1x faster.

### gfx950 slot-sum MoE finalize

`gluon_moe_finalize_add_shared_gfx950` serves `moe_finalize_add_shared` for
token-order deferred routes (row `token * top_k + slot`, every row defined)
on gfx950: GLM-5.3's prefill MoE output when the fused all-reduce after the
block does not finalize it.

#### Contract

- BF16 route rows `[tokens * top_k, >= hidden]` with unit column stride, FP32
  route weights `[tokens, top_k]`, an optional BF16 shared-expert output
  `[tokens, hidden]`; `hidden % 8 == 0` up to 8192 and `top_k <= 8`.
- `out[t] = bf16(bf16(sum_k w[t, k] * route[t * top_k + k]) + shared[t])`:
  one FMA per route in FP32 slot order and one BF16 rounding, then the
  shared row added in FP32 and rounded again; the portable Triton finalize's
  bits.

#### Algorithm

One program a token row, four waves over 2048-column chunks of 16 bytes a
lane. A row's route weights load first, then every route and shared chunk of
the row, all before the first store (the stores may alias the loads as far
as the compiler knows, so loads after a store would wait for it), with 64-bit
per-program bases and 32-bit tile offsets. The route rows, read once, load
with `.cg`: at prefill sizes they come from HBM (GLM-5.3, 8192 tokens: 805 MB
of routes, 100 MB of shared rows, 100 MB out), and skipping L2 allocation
brings the stream close to the HBM read rate where the default policy falls
short of it. The shared rows and the stores gained nothing from `.cg` or
streaming policies.

### gfx1250 MXFP4 experts

On gfx1250, the MoE API selects Gluon kernels with FP8 or MXFP4 activations
and MXFP4 weights for precomputed top-k routing. The `fp8` activation policy
selects FP8; `input` and `mxfp4` select MXFP4, the A4W4 numerics gfx950 runs
for DeepSeek V4.1. Two expert GEMMs run per layer: a
gate/up GEMM with a fused SwiGLU or SiTU activation, then a down GEMM that
combines into each token's output row.

#### Contract

- FP8 activations enter both GEMMs as E4M3 divided by a per-tensor FP32
  scale, which the GEMM multiplies back into its FP32 accumulator. MXFP4
  activations are quantized per row with one dynamic UE8M0 scale per 32
  values, bit-identical to the portable `quantize_mxfp4`; scale rows are
  padded to 16 bytes for TDM. Weights are packed MXFP4 with one UE8M0 scale
  per 32 values.
- `y_global_scale` divides the result by a scalar before the epilogue casts it
  to the output dtype. It applies after bias and after the fused activation,
  so combining it with an FP8 `out_dtype` produces an activation the next GEMM
  can consume directly. The scale is a one-element FP32 tensor or a float, and
  is applied as a reciprocal multiply.
- Neither the epilogue nor the standalone activation quantizer clamps before
  the FP8 cast, so out-of-range values saturate the same way in both.
- The combine path rejects `y_global_scale`: it has no output-scale
  epilogue and would otherwise drop it silently.

#### Algorithm

Starting from BF16 or FP16 activations and precomputed top-k expert IDs and
weights:

1. **Route** the top-k selections into per-expert row slices, producing ragged
   metadata plus gather and scatter indices.
2. **Quantize inputs** to E4M3 by the gate/up activation scale in one pass
   over the layer input. For multi-token batches covered by the one-launch
   route, extra programs in the route launch perform this quantization.
3. **Gate/up GEMM** gathers routed rows, accumulates in FP32, applies bias and
   the fused activation, then divides by the down GEMM's activation scale and
   casts to E4M3 in the same epilogue. The intermediate therefore never lands
   in memory at a wider dtype, and rounds once rather than twice.
4. **Down GEMM + weighted combine** consumes that E4M3 intermediate,
   accumulates in FP32, and scatters into each token's output row, followed by
   the weighted top-k reduction.

With MXFP4 activations, step 2 quantizes the input to MXFP4 instead, in extra
programs of a step 1 launch: the one-launch route when it covers the batch (up
to 3072 rows when it also quantizes), otherwise stage 4 of the staged route.
Single-token batches keep the standalone quantizer. The gate/up epilogue
quantizes its FP32 result and stores it as MXFP4 directly, in the layout the
down GEMM reads.

Decode (a few routed rows per expert) uses a separate kernel that streams
each touched expert's weights once, so its tiles target HBM streaming rather
than reuse. Every program owns one 16-row block of one expert and a 128-column
slice. Padding blocks of the over-sized grid carry a `-1` schedule entry and
exit after one load. The program issues its weight TDM loads as soon as the
expert ID is known, before the row metadata, gather indices and scatter rows
that the activation loads and epilogue need. Long reductions (gate/up) load
512-wide K steps (256-byte MXFP4 row segments). Short reductions (down)
load 128-wide steps so three buffers hold all of K in a small LDS footprint,
and more programs stay resident to hide each one's fixed latency.

The FP8 SiTU experts store the down weight in K planes: each 128-wide K step
of an expert is its own row-major `(N, 64-byte)` slab, so a weight tile is one
contiguous run. Kimi K3's 384-wide TP8 reduction otherwise streams as 64-byte
pieces of 192-byte rows, which TDM reads well below its contiguous bandwidth.
The decode and prefill down GEMMs both read the planes. When a down
projection launches at least 16 programs per CU (a dozen or more decode
requests), each program streams two consecutive N tiles through one TDM ring
and stores both from registers.

FP8-activation prefill (about 150 routed rows per expert at 8192-token
chunks) uses 64x256 tiles. Neither GEMM saturates WMMA, TDM or HBM there:
each program runs its load, LDS and WMMA phases largely back to back, so the
tiles are picked for resident programs and L2 sharing. Gate/up uses eight
warps, since four would need ~560 VGPRs per wave and leave one program per
WGP. Down loads 128-wide K steps, which divide its K of 384 exactly. Both
swizzle tiles over the XCDs so the tiles that share an expert's weights or an
activation tile share an L2. MXFP4-activation prefill keeps the earlier
four-warp tile with 256-wide K steps until it is measured.

The launcher resolves the row tile from the gathered row count and expert
count unless the caller pins it. The kernels mask ragged M and N edges rather
than peeling them, so a trailing partial tile loads only the rows that exist.

Routes of up to 2048 rows, or 3072 when the launch also quantizes the MXFP4
input, build all metadata in one launch, as a stable counting sort by expert:
the gather, scatter and gate rows match a stable argsort, and invalid ids sort
last with a zero gate and count in no slice. Each
program first builds the whole expert histogram with LDS atomics; one atomic
per row also counts the rows before the program's chunk in its high 16 bits.
`cdiv(rows, 64)` programs then place 64 rows each. A row lands after the rows
of lower experts, the same-expert rows of earlier chunks, and the same-expert
rows earlier in its chunk, counted with a 64 x 64 comparison tile. Five more
programs write the slice offsets and the block offsets and schedule for one
block size each. No program waits on another, so latency stays near one
histogram and scan instead of one workgroup's serial pass over every row and
block size.

The large-batch router counts expert assignments in groups of at most 256
experts, using four warps in the counting stage. This reduces LDS atomic
contention when routing across many experts. The router counts duplicate
expert IDs separately and excludes invalid IDs from every group.
The subsequent prefix scan processes eight adjacent experts per four-warp
block, coalescing accesses to the row-major chunk-count buffer. Each expert
retains an independent scan over chunks, with partial expert groups masked.
When the layer quantizes an MXFP4 input, the placement stage adds one program
per 8 x 512 tile of it after its routing programs.

### gfx1250 warp-pipelined FP8 x MXFP4 experts

`gluon_mxfp_precomputed_mxfp4_warp_pipelined_moe` (`mxfp4/warp_pipelined.py`)
runs the FP8-activation layer of the section above on the same preprocessed
weights, routing and numerics: E4M3 activations scaled by the static
per-tensor input scales, a gate/up epilogue that applies SwiGLU or SiTU and
writes E4M3, and a down GEMM scattered to the route rows before the weighted
top-k reduction. Three kernels replace the two expert GEMMs:

- `gluon_moe_gate_up_warp_pipelined_gfx1250`: persistent prefill gate/up.
- `gluon_moe_down_warp_pipelined_gfx1250`: prefill down, one tile per
  program; `gluon_moe_down_warp_pipelined_persistent_gfx1250` keeps the ring
  across tiles and stores from registers.
- `gluon_moe_decode_warp_pipelined_gfx1250`: persistent 16-row decode tiles
  for either GEMM.

#### Contract

- Prefill tiles are `block_m` routed rows by 512 columns with 256-wide K
  tiles. The gate/up K must span at least three K tiles (K > 512); the down
  K at least `num_buffers` of them, so a two-slot ring covers K of 384 or 512.
  Decode tiles are 16 x 128 with `block_k` from 128 to 512.
- M, N and K need not be tile multiples. Every K step moves its TDM
  descriptors with `clamp_bounds`, so a partial last K tile reads zeros past
  K; `add_offsets` alone moves the tile but keeps the descriptor's extent.
- A cluster of `cta_m` workgroups owns `block_m * cta_m` rows of one expert
  and shares each W tile by multicast; that product must be a routing block
  size.
- `resolve_partition_conflicts` splits X (by rows) and W over the two LDS
  partitions, so the two warps that issue together read different
  partitions. The gate/up GEMM gathers into, and stores its output from, the
  row-partitioned X ring; that needs a Triton whose TDM gather and store
  accept partitioned layouts. It measured no faster for gate/up, so only the
  down GEMM enables it by default.
- Per-batch counts and routing buffers are `do_not_specialize`, so token
  counts never recompile a kernel.

#### Algorithm

Each program keeps a `num_buffers`-slot ring of X, W and W scales. Step t
waits for K tile t, refills the slot step t - 1 consumed with K tile
t + num_buffers - 1, and runs four warp-pipeline stages: load the low K half,
its WMMAs, load the high half, its WMMAs. Warps 4-7 run one stage behind warps
0-3, so one group reads LDS while the other issues WMMAs. Only warps 0-3
produce TDM copies, because a TDM wait covers only the waiting warp's own
copies and warps 4-7 reach theirs one stage late. Each K tile is one gather
for X plus one fused copy of W and its scales (gate/up), or one fused copy of
all three (down; two copies when the operands are partitioned).

The persistent kernels issue the next tile's leading K tiles before the
epilogue, so their latency hides under it. The gate/up epilogue stages its
256-column E4M3 output in a ring slot and leaves the TDM store in flight; the
next tile's first wait retires it, since TDM ops complete in order. The
one-tile down kernel allocates its ring per tile, so the BF16 output tile is
staged in the LDS the ring frees and scattered with one TDM op.

The decode kernel keeps two 16-row programs per CU and streams each touched
expert's W once with non-temporal loads. The down GEMM may stage its output
and copy it with asynchronous LDS-to-global stores that drain under the next
tile's K loop.

`select_prefill_tiles` and `select_decode_tiles` hold the tiles measured on
MI450 for GPT-OSS-120B, Kimi K3 (TP8 and EP8 shards), GLM-5.3-Flash and
DeepSeek V4.1-Flash expert shapes. Against the A8W4 GEMMs of the section
above, at 4096 to 8192 tokens the down GEMM runs 20% to 140% faster wherever
its K spans three K tiles, and gate/up 30% to 50% faster except for Kimi K3
(20% slower to 15% faster). A down K of 384 or 512 (two-slot ring) and Kimi K3
TP8's 768-column gate/up stay slower than A8W4, as do prefill batches near
1024 tokens. Decode GEMMs match or beat A8W4 except the down GEMM with K of
384 or 512. With FP8 activations, `gluon_mxfp_precomputed_mxfp4_fused_moe`
runs a projection on these kernels only for the shapes and token counts where
`select_warp_pipelined_gemms` lists a measured gain above 10%, and on the A8W4
kernels otherwise.

The fused gate activations use approximate (2.5 ULP) reciprocals and an
exponential form of `tanh`; libdevice `tanh` made the SiTU epilogue 15% to
20% slower and, on newer Triton, spilled about 400 VGPRs.

### Causal MLA verification on gfx950

`gluon_mla_decode_fp8_query_blocks_gfx950` decodes 2–16 causal queries per
request using one page-table row and one cache length per request. The cache
length includes all queries in the block; query `i` sees
`cache_seqlens - q_len + i + 1` tokens. It requires E4M3 queries and cache,
512 latent plus 64 RoPE coordinates, and 64-, 128- or 256-token pages.
Non-causal draft blocks and single-query decode keep their existing kernels.

Each request selects a path using its length on the GPU, so one graph replay
can contain:

- Histories below the batch-size cutoff, with 64-token pages and at most
  16 heads, use the existing single-query scan when the launch has at least
  one workgroup per query. The launch divides workgroups among the query
  positions, and each scans a separate portion of the history for its query.
  Each thread merges up to sixteen partial results per query; larger split
  buckets distribute the reduction across threads.
- Requests with 64-token pages and `R = queries * heads` between 65 and 128
  can use one 128-row tile instead of two 64-row tiles. Each row represents
  one query position and one head. The launcher selects the larger tile when
  `ceil(ceil(length / 64) / splits) >= ceil(R / 4) + 8`, using its split count.
  The measured margin amortizes its extra output and reduction work over
  the saved KV loads.
- Other requests flatten the query and head dimensions into 64-row tiles,
  each of which loads a 64-token KV tile once for all its rows. This path
  also handles the page sizes and head counts unsupported by the existing
  single-query scan. Its KV and RoPE tiles are swizzled so that key reads hit
  every LDS bank once.

The existing FP8 MLA occupancy policy sets each tile's split count.
The single-query cutoffs are 12,288, 8,193, 5,377, 10,241, 4,609, 4,096,
4,096 and 5,121 tokens for batch sizes 1–8, respectively, and 4,096 otherwise.
The launcher passes the cutoff as a runtime scalar shared by the scan and
reduction.
Each request reserves partial-result storage for the larger split count,
with rows packed to the selected count's bucket. Its reduction reads only
the splits its scan wrote. The launcher buckets split counts to powers of
two, so nearby counts share one compiled kernel. The actual split counts,
page-table stride and softmax scale are runtime arguments. The reduction
combines partial attention outputs using their log-sum-exp values. Both FP8
scans multiply probabilities by 256 before the E4M3 cast to preserve small
weights, and divide out that factor at normalization. The projected-value API
applies the existing value projection to the latent output. Graph replay reads
updated page tables and lengths in place.

### gfx950 MLA query-row decode

`gluon_mla_decode_query_rows_gfx950` decodes up to 16 query rows per request
whose visible lengths need not follow a causal offset, such as a KVP rank's
local lengths for a draft block. The MLA DCP decode takes it for the drafter
under KVP through `mla_decode_query_rows`.

#### Contract

- Queries are BF16 or FP8 E4M3 `(requests, queries, heads, 576)` with 1 to 16
  queries and a contiguous last dimension. The cache is a contiguous FP8
  `(pages, 64, 1, 576)`; FP8 queries require an E4M3 cache.
- The page table is int32 `(requests, pages)` with a unit inner stride, one
  row per request. Row lengths are a contiguous int32 `(requests, queries)`:
  query `j` of request `i` sees the first `row_lengths[i, j]` tokens.
- The output is BF16 `(requests, queries, heads, 512)`, with an optional FP32
  log-sum-exp `(requests, queries, heads)` in natural-log units. A row with
  no visible token has zero output and a negative-infinity log-sum-exp.

#### Algorithm

A program holds 64 (query, head) rows of one request and loads each 64-token
KV tile once for all of them; each row masks the tile by its own length. FP8
queries keep the FP8 MFMA and the scaled FP8 probabilities of the folded
FP8 decode. BF16 queries widen the FP8 tile to BF16 in registers, as the
folded BF16 decode does. Only the reduction order differs from the folded
kernels.

Each program needs one CU, so the split count is the one of at most 32, at
most about three waves of 256 workgroups and at least four KV tiles per split,
whose grid fills its last wave best. Splits store BF16 partials in a
power-of-two bucket, and a second kernel merges them by log-sum-exp. The split
count and page-table stride are runtime arguments, so batch sizes and table
widths that keep the split count reuse one binary.

### gfx1250 general biased-sigmoid top-k

`gluon_sigmoid_bias_topk_route_gfx1250` selects experts for shapes outside
the Kimi K3 specialists: FP16, BF16, or FP32, 1 to 1024 experts, and top-k
1 to 16.

#### Contract

- Logits are `[tokens, experts]` with a unit expert stride. The bias is a
  contiguous `[experts]` vector on the same device.
- Selection scores are FP32 `sigmoid(logit) + bias`. NaN scores are excluded.
  Equal scores take the lowest expert id.
- Route weights are the FP32 sigmoid of the selected logits, optionally
  divided by their sum, then multiplied by the routed scaling factor.
- It stays below the single-token decode kernel, the packed 896-expert K3
  kernel, and `gluon_sigmoid_bias_topk_gfx1250`, which keep those shapes.

#### Algorithm

One program handles one token with four warps. It walks the expert vector
once per selected route, keeps the maximum finite score, and breaks ties by
the minimum expert id. The weight is the sigmoid captured for that expert.

### gfx950 channel-FP8 experts with BF16 projection operands

Channel-scaled FP8 expert weights can remain in their compact checkpoint
format while projections use BF16 operands and FP32 accumulation. FP8 storage
does not require native FP8 matrix arithmetic.

### gfx950 Kimi-K3 MoE layer tail

`gfx950/kimi_k3/moe_tail/` runs a Kimi-K3 (and K3.1) decoder layer's work
after the attention core as one persistent launch per layer and rank: the
attention output projection and its reduction across the eight TP ranks, the
MLP attention-residual mix and post-attention norm, the router, the shared
expert, the latent projections and norm around the MXFP4 routed experts,
and the layer output. `tokenspeed_kernel/ops/model/kimi_k3/` registers it as
the `kimi_k3` family's `moe_tail`, `moe_tail_prepare` and `moe_tail_pack`
ops; its README describes the API.

The tail is not a decode monokernel, and `docs/design/monokernel.md` does
not apply to it: it covers only the part of a layer after the attention
core, owns its buffers and step words, and needs no server flag. The
Kimi-K3 model binds it wherever a registration serves its shapes. Unlike a
monokernel, it does not keep the regular path's activation quantization
(see the Algorithm).

#### Contract

Every registration of the `kimi_k3` MoE-tail API keeps this contract.

- Scope: one Kimi-K3-family decoder layer's work after the attention core,
  for the rows of one request's decode or speculative verify step, or of
  several requests' steps in one launch, with one tensor-parallel group for
  attention and MoE. A registration declares the
  shapes (`KimiK3MoeTailShape`), expert weight formats and platforms it
  serves as traits. For any other shape, `kimi_k3_moe_tail_expert_layout`
  returns `None`, and the model keeps the regular path.
- The layout query returns the routed-expert bank layout that the serving
  registration reads. The MoE layers store their banks in that layout, and
  `pack_kimi_k3_moe_tail_layer` refuses weights of any other dtype, shape or
  layout.
- A tail's row count (`shape.rows`) is one request's. A packed layer also
  takes the row counts that `kimi_k3_moe_tail_rows` returns for it, several
  requests' rows in one launch. A layer's launch options (its
  index, whether it starts a step, its residual-block state, its norm
  epsilons and whether it writes the next layer's input) are fixed when it
  is packed.
- Every rank of the group runs the same layers' tails in the same order.
  `prepare_kimi_k3_moe_tail` is collective and returns this rank's buffers,
  which every layer shares. A layer's first `kimi_k3_moe_tail` call is
  collective too.
- A registration may compute with numerics that differ from the regular
  path's ops, for example in how it quantizes activations, and documents
  them. The model binds a serving tail automatically, so a request's decode
  numerics can depend on whether its step has the tail's row count.
- With `next_mix`, the caller passes the next layer's FP32
  attention-residual block partial, complete before the launch. The launch
  writes that layer's normalized attention input with the separate
  combine's reduction order and roundings.
- With `attn_norm`, given only where `kimi_k3_moe_tail_applies_attn_norm`
  holds for the layer, the attention output is a KDA layer's raw recurrence
  output, and the launch applies the layer's gated output norm as it stages
  those rows, bit for bit the separate norm launch
  (`apply_kda_output_norm`). The gfx950 kernel takes it at every row count
  it serves, with int32 gate offsets (the build rejects a gate stride that
  overflows them). Its registration applies the norm for a request width
  only where the KDA verify applies it inline
  (`kda_retained_verify_fuses_output_norm_gfx950`) at none of the row counts
  the tail takes: there the tail saves the norm's own launch, and elsewhere
  the norm stays in the verify.

#### Algorithm

This kernel serves Kimi-K3 and K3.1 at TP8 (hidden size 7168, latent size
3584, 896 routed experts) at up to sixteen rows (one request's verify rows,
or two requests'), on gfx950 with 256 to 1024
compute units: all 256 workgroups are resident at once. Its routed experts
read N16 banks and run A4W4: the normalized latent rows and the SiTU outputs
are quantized to MXFP4, with one E8M0 scale per 32 values rounded up from
amax / 6. The regular decode MoE quantizes its activations to FP8 (A8W4).
Every wait has a time limit. A wait past its limit sets a stop flag on every
rank and stops its launch with a store to the null page, so the process
aborts with a GPU memory access fault; no host-readable record is kept, and
a rank blocked outside the tail does not see the flag.

Workgroups hand off through eight-byte tagged pairs, a payload and the
step's tag read by one atomic load. Across ranks, the reductions use
four-byte exchange words that each consumer re-arms after reading, and the
router logits' partials and the quantized latent rows travel as tagged pairs
in every rank's peer buffer. A launch of up to eight rows uses the
one-request buffer regions; a wider launch uses its own regions past them,
so one-request launches keep their layout. A reduction across ranks adds the
eight ranks' words in rank order, so every rank computes the same sums. One
group of workgroups projects the attention output while another reduces it
slice by slice, mixes the residual blocks and normalizes; the completed
blocks' partials of the mix go out before the attention output's reduction
arrives. The router, latent and shared-expert projections then read the
tagged rows. Every workgroup takes routed gate/up tasks over the sorted union
of the rows' experts, then down tasks, and the shared-expert and latent up
projections add into the exchanged layer output. Each task issues its weight
loads before it waits on its inputs, and a gate/up task past the union reads
nothing. The kernel is modified from sgl-amd-mono (Apache License 2.0);
see `THIRDPARTYNOTICES`.

With the gated norm, each output-projection workgroup normalizes the
attention rows as it stages them in LDS: 32 head rows of 128 values at a
time, each head row reduced in its own lanes in the separate norm's order.
Where the rows end inside a chunk, its remaining head rows load zeros and
stage past the step's rows, in LDS that no other stage uses before the
projection's GEMVs finish.

### gfx950 Kimi-K3 KDA front

`gfx950/kimi_k3/kda_front/` runs a Kimi-K3 (and K3.1) KDA layer's merged
input projection, the next layer's two AttnRes block partials, and the
layer's retained speculative verify as one persistent launch.
`tokenspeed_kernel/ops/model/kimi_k3/` registers it as the `kimi_k3` family's
`kda_front`, `kda_front_prepare` and `kda_front_serves` ops; its README
describes the API.

The launch uses the decode monokernels' plan, mailbox and trace building
blocks (`gfx950/monokernel/`) and keeps their deadlock and tag rules: one
workgroup per compute unit, all resident, a wait only on flags that an earlier
stage raises, and each workgroup's own launch count as the tag. It is not a
decode monokernel: it needs no server flag, and the layer's other launches
stay as they are.

#### Contract

- Scope: one KDA layer of hidden size 7168 and head dimension 128, at 5 to 16
  verify rows (the decode GEMV's MFMA tile; at 1 to 4 rows the partials
  launch sums the projection in a different order), where the split verify
  plan serves the step (fewer than four requests, windows of four to eight
  tokens, record capacity at most 32 past the window, no raw gate, a ring in
  the projection's dtype) and one wave of workgroups covers the projection's
  tiles, none wider than the decode GEMV's widest MFMA tile. The launch picks
  its own value splits: the plan's, halved while their verify tasks would take
  more than half the projection's workgroups or leave its tiles too wide (two
  requests take four splits, three take two). Each split then verifies more
  value rows; the splits shape the launch, not the arithmetic.
  `kda_front_serves` checks these per step; elsewhere the caller runs the
  projection on its own and then the regular verify. The caller hands over
  only a projection the partials launch takes.
- Numerics: the projection, both partials, the verify's output, its records
  and its ring rows equal the partials GEMV launch
  (`linear_attnres_partials`) followed by the gfx950 retained verify
  (`kda_fused_paged_verify`, gate projected inside, no output norm), bit for
  bit. The launch also writes the output-gate columns for the next launch
  (the MoE tail's gated norm); no verify task waits on them.
- Buffers: `kda_front_prepare` allocates one rank's flag pairs and one launch
  count per workgroup, zeroed, under the persistent workspace region. Every
  KDA layer's launch shares them, and launches run one after another on one
  stream.
- A wait that outlasts the monokernels' production poll bound stops the
  launch with a GPU trap.

#### Algorithm

Workgroups `[0, rows)` compute one row's two AttnRes partials each. The
device function shared with the MLA projection prefetches one residual
block ahead. It reduces the squared norm and both score dots together
across waves, keeping the two halves of each sum separate until the final
addition to match the standalone partials bit for bit.

The other workgroups each project one tile of the
columns the verify reads (q, k, v, then f_a, beta and padding), with the
decode GEMV's MFMA chain and K order, store it past the caches and raise its
flag. The verify tasks, one per (request, head, value split), run on the first
projection workgroups: each issues its own loads (gate weights, records,
state, ring rows) before its projection tile, replays the accepted records,
then waits for the flags of the tiles that hold its columns and reads them
past the caches. Those workgroups take a few columns less than an even split.
A head's value splits run on the workgroups of one or two XCDs, so they share
those loads through the XCD's L2. The workgroups that host no verify task
then project the output-gate columns. At twelve rows or more, those
workgroups load the activation rows as whole cache lines and move them to the
MFMA operand layout through LDS: a workgroup's load rate, not HBM, bounds the
tiles, and each tile reads all of the activation rows.

## Residual

### gfx950 Kimi K3 AttnRes

The operation mixes the current BF16 residual with up to 11 stored block
snapshots and applies the following RMSNorm. Startup prepares both the
prefill and small-batch launch configurations without performing additional
residual updates. This covers eager tails even when graph capture fuses the
corresponding layer into a collective. Each normalized snapshot append
also prepares subsequent reads of the new block count, with and without
an attention delta. A short final prompt chunk can use both forms even
when the full prefill fuses the intermediate layers.

### gfx1250 Kimi K3 AttnRes

`attention/kda/attn_res.py` mixes the current residual with up to 11 stored
block residuals (snapshots) and applies the following RMSNorm in one launch.

#### Contract

- Candidates are the `N - 1` snapshots, then the current residual. Each is
  scored by `<v * rsqrt(mean(v^2) + eps), res_weight * score_rms_weight>` in
  FP32; the softmax-weighted sum is rounded to BF16 before the output RMSNorm.
- With `delta`, the BF16-rounded `layer_residual + delta` is written back and
  is the current residual. With a snapshot write, it is also stored to snapshot
  row `N - 1`, which the mix does not read.
- `N` and the snapshot write switch are compile-time; the token count and the
  snapshot-row stride (`T * H` for block-major storage) are runtime, so batch
  sizes share binaries. Rows and pointers must be 4-byte aligned.

#### Algorithm

One workgroup handles one token. BF16 rows are read as 32-bit words holding an
(even, odd) element pair, so each element converts to FP32 with one shift or
mask, and results are packed back into words before 128-bit stores.

The snapshots form one `[BLOCK_ROWS, H / 2]` word tile (`BLOCK_ROWS` is `N - 1`
rounded up to a power of two) with every row of a column in the same lane.
Each row is a buffer load from its own 64-bit row base, so offsets stay 32-bit
at any token count, and masked padding columns read zero. All loads, including
the three weight vectors, issue before the first store because the compiler
cannot hoist a load above a possibly aliasing store. One two-operand reduction
then yields every row's square sum and score dot product. When the tile has a
spare row, it carries the current residual so that reduction scores all
candidates; otherwise the current residual gets its own reduction. The softmax
weights are normalized once, so the mix is a lane-local FMA per element.

Launch shapes fall into three warp counts. From 256 tokens, the bandwidth-bound
launch uses 4 warps (one per SIMD): each lane holds a wide register tile, so
loads stay in flight with no cross-warp reduction traffic. Decode grids use a
few WGPs and each token's workgroup is VALU-bound: 8 warps up to 16 tokens or
4 snapshots, and 16 warps for larger tiles at larger batches. Startup prefill
warmups and decode graph captures compile all three.

### gfx950 mHC pre-mapping

The operation accepts BF16 residual streams shaped `[..., 4, hidden_size]`,
FP32 projection weights shaped `[24, 4 * hidden_size]`, three FP32 scales,
24 FP32 biases, normalization epsilons, and a Sinkhorn iteration count. It returns
a BF16 layer input
`[..., hidden_size]`, FP32 post coefficients `[..., 4, 1]`, and an FP32
combination matrix `[..., 4, 4]`. Optional output RMS normalization takes a
weight vector and its epsilon together.

The kernel flattens and projects the four streams with FP32 accumulation,
while their squared values provide the residual RMS normalization factor, and
then sums the projection partials. Sigmoid transforms produce the pre/post
coefficients. A stable softmax followed by alternating Sinkhorn row and column
normalization produces the combination matrix. The pre coefficients mix the
four residual streams into the layer input, which is rounded to BF16 before
optional output RMS normalization. Staged projection weights are reused across
token rows, and the final projection tile is masked for arbitrary token counts.

#### Decode batches (GLM-5.3-Flash)

`gluon_mhc_pre_decode_gfx950` serves up to 256 tokens (`H` a multiple of 128,
at most 8192) in two launches. The first is the split-K mixes projection of
the next section (`gluon_mhc_mixes_project_gfx950`, exact FP32 products from
three BF16 MFMA terms) with at most 128 K splits up to 128 tokens: fewer
partials to sum per token beat a wider projection grid. The second,
`gluon_mhc_pre_decode_gfx950`, runs one CTA per token: it loads the token's
four streams and the norm weight while it sums the projection partials in
split order, forms the coefficients, mixes the streams, rounds to BF16,
applies the RMSNorm and stores the layer input, and only then runs the
Sinkhorn chain (hardware reciprocal, about 1 ulp per step) so that it overlaps
the stores. It replaces a projection, a reduction and a separate RMSNorm
launch. A grid barrier that joined both phases in one launch measured slower
on MI355X than the kernel boundary.

`gluon_mhc_pre_decode_fp8_group128_gfx950` (`mhc_pre_fp8_group128`, called
through `try_mhc_pre_quantize_fp8`) also writes the normalized layer input's
E4M3 codes `[T, H]` and FP32 scales `[T, H / 128]` for a block-FP8
projection. They are bit-identical to the token-group quantizer's reciprocal
form (`max(amax, 1e-10) / 448`, codes `clamp(x * (1 / scale))`), which the
block-scale GEMMs' own BF16 prologue also computes.

Against the FP32 reference the layer input differs by at most two BF16 ulps
(the projection's summation order can move the collapse and the normalized
value each across a rounding boundary; about 1 in 10^4 values differ) and the
coefficients by FP32 rounding. Token counts and split counts are runtime
arguments. All offsets are 32-bit: the streams hold fewer than 2^31 elements.

### gfx950 mHC mixes, post-mapping and stream collapse

DeepSeek V4.1 splits the hc=4 mHC into three registered operations:
`mhc_mixes` derives the coefficients from the full residual, `mhc_apply_pre`
collapses the streams with the previous sublayer's pre coefficients (with an
optional fused RMSNorm), and `mhc_post` applies the post/combination update.
All three stream the `[T, 4, H]` BF16 residual from HBM, so they are sized
against bandwidth rather than math.

#### Contract

- `mhc_mixes` takes a contiguous BF16 residual `[T, 4, H]` (`4 * H` divisible
  by 64), FP32 weights `[24, 4 * H]`, scales `[3]` and biases `[24]`, and
  returns FP32 pre `[T, 4]`, post `[T, 4]` and combination `[T, 4, 4]`
  indexed [input stream, output stream]. Results are at least as accurate as
  the portable kernel (absolute error near 1e-6 against FP64 at 8192 tokens).
- `mhc_apply_pre` returns the BF16 layer input. The plain collapse rounds each
  product like the portable kernel and matches it bit for bit; with a norm
  weight, the stream sum is rounded to BF16 before RMSNorm, and only the
  RMS reduction order differs (a rare one-ulp BF16 difference).
- `mhc_post` returns the updated BF16 streams, bit-identical to the portable
  kernel.
- All offsets are 32-bit buffer offsets, so the residual holds fewer than
  2^31 elements. Token counts are runtime arguments; the mixes kernel has two
  compile-time block buckets (64 rows up to 1024 tokens, 256 rows above).

#### Algorithm

The mixes projection is one pass over the residual. Each CTA owns a row block
and a K split and loads residual tiles straight into BF16 MFMA operand
registers. Because the K reduction is order-free, the logical MFMA K index is
permuted so every lane reads one contiguous 32-byte run per row. The FP32
weights are split exactly into three BF16 terms (two 8-bit truncations and a
remainder) once per CTA, shared through LDS, and accumulated with three
`16x16x32` BF16 MFMAs, which reproduces FP32-weight products without the
FP32 MFMA rate limit. The squared row sums for the RMS factor come from the
same registers. Split partials go to a small FP32 buffer; a reduction kernel
assigns sixteen lanes to a token's 4x4 matrix, sums the splits over
registers (and lanes or waves when decode uses many splits), and runs the
sigmoid, softmax and Sinkhorn steps with lane-local row and column sums. The
Sinkhorn divisions use the hardware reciprocal (about one ulp).

The post and collapse kernels move eight contiguous BF16 values per lane.
Post runs one token per CTA so its twenty coefficients are scalar loads that
never wait behind the vector stores. Large post calls (prefill chunks) stream
far more than the caches hold, so above 2048 tokens adjacent CTAs take
adjacent hidden blocks of one token and all vector accesses are non-temporal:
the CTAs in flight cover contiguous rows, and the post neither caches its dead
inputs nor evicts the dirty lines earlier kernels left behind. Smaller calls
keep ordinary caching so the next pre-mapping can read the new streams from
cache. The collapse runs one token per CTA so the optional RMSNorm reduces the
whole row once.

### gfx950 shifted mHC boundary

`mhc_shifted_post_pre_norm` and `mhc_shifted_post_pre_norm_quantize_fp8` run
DeepSeek V4.1's whole hc=4 sublayer boundary for decode- and prefill-sized
batches: the
post-mapping, the collapse of the new streams with the previous pre-mix and
its RMSNorm, and the next sublayer's pre/post/combination coefficients. The
unfused operations above read the new residual three times; this reads x and
the old residual once.

#### Contract

- The gfx950 kernels take the mixer as two BF16 terms `[2, 24, 4 * H]` from
  `prepare_mhc_shifted_weight` (the rounded weight and the rounded remainder,
  16 significant bits of each FP32 weight; the unfused mixes keep all 24).
  That signature selects them; the FP32 mixer selects the CUDA kernels.
- Inputs: contiguous BF16 x `[T, H]` and residual `[T, 4, H]`, FP32 pre and
  post `[T, 4]` and combination `[T, 4, 4]`, `H % 128 == 0`, fewer than 2^31
  residual elements. Outputs: the new BF16 residual, the normalized BF16
  input, FP32 next pre, post and combination; the quantized variant adds
  group-32 E4M3 codes `[T, H]` and uint8 UE8M0 scales `[T, H / 32]`, rounded
  like `mhc_apply_pre_fp8_group32`.
- More than `SHIFTED_DECODE_MAX_TOKENS` (1536) and fewer than
  `SHIFTED_MIN_TOKENS` (4096) rows return `None`: there the unfused path,
  which can overlap its mixes with the sublayer, is faster.
- The new residual and the collapse round like `mhc_post` and
  `mhc_apply_pre` (only the RMS reduction order differs, a rare one-ulp BF16
  difference); the coefficients are within 1e-4 of the unfused mixes.

#### Algorithm

`gluon_mhc_shifted_post_pre_norm_gfx950` gives a CTA 32 rows and one split of
the hidden columns of all four streams (splits keep at least 1024 CTAs and an
even tile count). Each 64-column K tile loads x and the four streams in a
blocked layout with 128-byte row segments, prefetching the next tile; the
MFMA operand layout scatters each row's accesses and streams far slower. It
writes the four new streams and the BF16 collapse, keeps the squared sums per
lane (one cross-lane reduction at the end), and converts each new stream to
the MFMA operand layout right after forming it for the 24-output projection.
The weight terms are copied asynchronously into a double LDS buffer, so they
never occupy registers; the loop runs tile pairs so the buffer indices stay
static. MFMA warps are 2 x 2, which leaves one blocked-layout row a lane (232
VGPRs, two waves a SIMD). Above 2048 rows x and the residual use streaming
(`.cs`) accesses, which leave the collapse in cache for the finish.
`gluon_mhc_shifted_post_pre_norm_finish_gfx950` sums the split partials, forms
the gates and Sinkhorn coefficients (the mixes reduction's arithmetic) and
applies the collapse RMSNorm in place, four tokens a CTA, with the optional
group-32 codes.

Decode-sized batches are latency bound. Up to 768 rows with H = 5120 on a
256-CU device, `gluon_mega_mhc_gfx950` (mega_mhc) runs the whole boundary in
one launch of distributed split tiles. The 16-token blocks are split
over H, and CTA b runs on XCD b % 8, so a block's splits exchange partials
through one L2. Each split publishes its partials, counts itself in on a
per-block arrival counter, and waits (device-scope polls) until all are in;
every split of a block must be resident at once. Split s then runs the gates
and Sinkhorn of some of the block's tokens, and the splits normalize their
columns (with PAIR, the gate splits stage their collapse and a partner split
normalizes it). The prepared weight holds the two BF16 terms and a copy packed
as MFMA operands. The configurations per row range (splits, waves, column
chunks, PAIR, the residual's cache policy) differ with and without codes.

From 769 to 1536 rows, each CTA of the main kernel takes one K tile
(`SINGLE_TILE`, no pair loop), and `gluon_mhc_shifted_finish_decode_gfx950`
finishes one token a CTA: it reads the whole collapse row and sums its squares
itself.

### gfx1151 Qwen4 hyper-connection mix

`gluon_hyperconnection_mix_gfx1151` handles 1 to 16 BF16 rows, four branches
of width 2048, and rank 256. It requires contiguous, 16-byte aligned inputs.
The down projection, optional inject output, projection scale and SiLU keep
the portable implementation. One wave expands 16 features for all four
branches and directly accumulates the gated residual streams. The up
projection rounds to BF16 before the sigmoid, as in the separate GEMM.
The four gates stay in registers. The original up weight is used as stored.
Deterministic mode and larger batches retain the portable path. Forcing
the gfx1151 kernel by name in either case raises an error.

### gfx950 Qwen4 hyper-connection mix

`gluon_hyperconnection_mix_gfx950` serves `gated_residual_mix` for HC4
streams (registered for H2048 / H2560 and R256 / R320) at every row count.
Decode batches run as two Gluon launches: a split-K down projection
and an up projection whose epilogue applies the gate. A batch of up to 192
rows (`MAX_ROWS`) takes this path. A batch of 193 to 256 rows
(`MAX_SPLIT_K_ROWS`) takes it when its down launch has at most 640
workgroups. The row maximum is thus 256 rows at H2048 / R256 and 192 rows at
H2560 / R320. 256 rows are 64 requests with three speculative tokens each.
Larger batches run the down projection as a
dense GEMM followed by `gluon_hyperconnection_mix_up_prefill_gfx950`, which
fuses the up projection with the gated branch sum so the `[rows, 4 * H]` gate
never reaches memory.

#### Contract

- Contiguous FP16/BF16 `normalized [rows, 4 * H]`, fused down/inject weight
  `[R (+ 4), 4 * H]` and up weight `[4 * H, R]`. Decode batches need
  `4 * H` divisible by 1024 (one split per K slice: 512 deep for the
  small-row tiles at `4 * H <= 8192`, 1024 deep for the remaining tiles) and
  `R` a
  power-of-two head of 32 to 256 (the largest power of two not above `R`,
  capped at 256) plus an optional power-of-two tail of at least 32, so each
  part fills whole 32-deep MFMA K steps: for example 128, 160, 256, 288, 320, 512.
  Prefill batches need `H` divisible by 256 and `R` divisible by 32 and at
  least 96. Returns the mixed `[rows, H]` and the inject logits `[rows, 4]`
  (or `None`) in the input dtype.
- Numerics follow the GEMM-plus-epilogue path: both projections accumulate in
  FP32 and are rounded to the input dtype before the scale/SiLU and the
  sigmoid gate, so only the accumulation order differs (at most one ulp).
  Split partials are summed in split order, so results are deterministic.
- Row counts are runtime arguments within the decode tile buckets (down
  projection at `4 * H <= 8192`: up to 128, 192, and 256 rows, otherwise up to
  32 and 256; up projection at a single 256 head: up to 32, 64, 128, 192, and
  256 rows, with a tail: up to 16, 32, 48, 96, 128, 192, and 256) and one
  prefill tile. The workgroup bound is where the
  split-K pair stops beating the GEMM path (cold cache, rows 193 to 256 at
  H2048 / R256: about 25 us against 30 us; 256 rows at H2560 / R320: 1 to 2 us
  slower; both break even near 400 rows at H2048 / R256): the down projection
  grows by about 0.03 us per row, since each extra 64-row tile adds
  `n_tiles * split_k` workgroups that each stream 128 KB of activation. Per-bucket
  workspaces are sized from the bucket's largest row count.
- `MAX_ROWS` keeps its value of 192: every supported shape accepts each row
  count up to it, so a caller can select by `rows <= MAX_ROWS` alone.
  `supports_gluon_hyperconnection_mix_gfx950` also gives the bound past it.
- The split-K workspace (FP32 partials and self-resetting arrival counters)
  is shared per device and tiling, so launches must be ordered on one stream.
  It is allocated in the region registered for cached scratch, so it survives
  a memory release.

#### Algorithm

The down projection splits `K = 4 * H` into slices, one per workgroup, with
16-wide weight tiles. At `4 * H <= 8192` (H2048 / R256) up to 128 rows
use 512-deep slices of 16 rows, one wave each (`17 * 16` workgroups per 16
rows; 192 rows use four-wave 64-row tiles, 256 rows two-wave 32-row tiles of
1024-deep slices); at H2560 / R320 the 20 slices of 512 lose beyond 48 rows,
so it keeps 1024-deep slices (`4 * H / 1024` splits of `ceil((R + 4) / 16)`
tiles: 210 workgroups at H2560 / R320 at 33 to 64 rows). The kernel is
bound by its chain of memory round trips, not by CU count: after the loads
(about 2.6 us cold) each split's wait for the tile's other partials is a
store, its acknowledgement, an atomic, and a reload (about 2 us). Operands are
loaded with 16-byte coalesced loads, all issued before the first MFMA; the
conversion to the MFMA operand layout broadcasts a shared operand through LDS
rather than re-reading it per wave (loading in the MFMA layout directly costs
1 to 5 us: 64-byte row segments per load instruction). Each split writes an
FP32 partial through to memory and bumps a per-tile counter; the last split
sums the partials, applies scale and SiLU, and writes the activation (and
inject logits). The tile counters sit 64 bytes apart: arrivals on one line
serialize in the memory-side atomic unit, and packed counters (34 per line
at 8 rows) cost about 0.9 us per launch at 8 rows and 0.4 us at 32.

The up projection gives each workgroup 16 hidden columns (32 for the wide
buckets) of all four branches as one MFMA tile, one branch per wave, with
the rank loaded as a power-of-two head and tail (256 + 64 for R320, a single
256 head for R256) so every load is in flight at once. A single 256 head
uses about 256 workgroups (16-row tiles up to 32 rows, 32-row tiles to 64,
then 32 x 32 or 32 x 16 tiles, 64 x 32 from 193 rows); a rank with a tail
uses fewer, wider tiles. The epilogue
multiplies `sigmoid(gate)` with the matching normalized branch and sums the
four branches across waves, so the gate tensor never reaches memory.

The prefill up projection tiles 128 rows by 32 hidden columns of all four
branches, streaming the rank in 32-deep slices through three LDS
stages while the normalized branches load into registers in a layout that
holds every branch of eight columns in one lane, so the branch sum needs no
cross-lane traffic. Three four-wave programs share a CU, so one program's
epilogue overlaps the others' loads; each XCD owns a contiguous range of
hidden tiles and reads its weight slice once. Row offsets step the base
pointers in 64-bit once per tile.

### RDNA4 Qwen4 hyper-connection mix

`triton_hyperconnection_mix_gfx120x` serves `gated_residual_mix` for
Qwen4-35B-A3B (HC4, H2048, R256) on gfx1201 at every row count.

#### Contract

- Contiguous BF16 `normalized [rows, 4 * H]`, fused down/inject weight
  `[R (+ 4), 4 * H]` and up weight `[4 * H, R]`; padding rows of the fused
  weight are never read. Returns the BF16 mixed `[rows, H]` and the inject
  logits `[rows, 4]` (or `None`).
- Both projections accumulate in FP32 and round to BF16 where the
  GEMM-plus-epilogue path does, so only the summation order differs. The split
  sums are added in order: results are deterministic, and a row does not depend
  on the rest of the batch.
- The row count is a runtime argument: no row count recompiles a kernel. No
  workspace outlives the call.

#### Algorithm

Up to about 64 rows the cost is reading the two 4 MB weights, which are cold
at every call. The down projection has only 260 columns, too few tiles to read
its weight at full rate, so each tile is split into four K slices whose FP32
sums a second launch adds before the BF16 rounding, the scale, the SiLU and
the inject logits. The up projection computes 32 hidden columns of every
branch per program and stores the mean of the gated branches, so the
`[rows, 4 * H]` gate never reaches memory.

All launches use 32-row tiles at every row count. Against the
GEMM-plus-epilogue path on cold weights a call takes about 24 us instead of 65
to 70 us up to 64 rows, 46 instead of 88 us at 256 and 260 instead of 333 us
at 2048.

### gfx1250 mHC mixes projection

`gluon_mhc_mixes_gfx1250` computes the hc=4 prenorm mixing coefficients for
BF16 residual streams in two kernels: the projection `x @ fn.T` with its row
sums of squares, and the reduction that runs normalization and the Sinkhorn
iterations. `gluon_mhc_pre_gfx1250` runs the same two kernels for `mhc_pre`
at every token count, then collapses the streams with the portable kernel,
or with the gfx1250 kernel below when RMSNorm is fused.

#### Contract

- `x` is contiguous BF16 `[T, K]` (the four flattened streams) and `fn` is
  contiguous FP32 `[24, K]`. The projection writes FP32 partials
  `[splits, T, 24]` and `[splits, T]`.
- The WMMA projection runs when `K` splits into at least four 64-wide K
  tiles; other `K` uses the portable Triton projection.
- Results are deterministic; the split partials are summed in split order.

#### Algorithm

The FP32 weight tile splits into two 8-bit truncations and a remainder of at
most 8 significant bits, three BF16 terms that sum back to it exactly. BF16
products are exact in FP32, so three BF16 WMMAs give the FP32 projection up
to accumulation order. The split masks the FP32 bits: widening BF16 back to
FP32 lowers to VOPD pairs that rematerialize their mask in an SGPR, a scalar
stall per pair that made the VALU-bound tile 20% slower.

Each program covers a row tile and a K partition and pipelines 64-wide K
tiles through four TDM buffers. Decode (up to 128 tokens) uses 16-row tiles
with one wave per 16-wide mix tile, so no wave splits weights for rows that
do not exist. Larger batches use 64-row (up to 2048 tokens) or 128-row tiles
with four waves over the rows; each wave splits a quarter of the weight tile
and the BF16 terms are shared through LDS. The partition count is the
smallest divisor of the K tiles that gives 512 programs, capped at four
tiles per partition (80 for DeepSeek V4.1 and 64 for GLM-5.3 decode, 8 for
8192-token prefill chunks). The token count and tiles per partition are
runtime arguments.

The reduction gives four lanes a token's 4x4 matrix, one row of four
contiguous FP32 per lane, so each split is one 16-byte load and the Sinkhorn
row sums stay in registers (column sums are two-step lane reductions).
Prefill keeps up to eight splits in registers; more splits also spread over
lane groups, and decode spreads them over every wave so a single pass loads
all of them.

### gfx1250 mHC stream collapse and post-mapping

`gluon_mhc_apply_pre_gfx1250` serves `mhc_apply_pre` with a fused RMSNorm,
and also `mhc_apply_pre_fp8_group32` for DeepSeek V4.1, where it also writes
the group-32 FP8 input of the next projection. `gluon_mhc_post_gfx1250`
serves `mhc_post` above 256 tokens; the portable kernel's smaller tiles are
faster for decode.

#### Contract

- Contiguous BF16 residual `[T, 4, H]` with fewer than 2^31 elements, FP32
  pre coefficients `[T, 4]` and a BF16 or FP32 norm weight `[H]` (`H`
  divisible by 32 to quantize).
- The collapse returns the BF16 layer input `[T, H]`: the plain collapse
  rounds each product like the portable kernel; with RMSNorm, the stream sum
  is rounded to BF16 first and only the RMS reduction order differs (a rare
  one-ulp difference). E4M3 codes `[T, H]` and uint8 UE8M0 scales
  `[T, H / 32]` are bit-identical to
  `gluon_quantize_fp8_group32_ue8m0_gfx1250` reading the BF16 output.
- Post returns the updated BF16 streams, bit-identical to the portable
  kernel.

#### Algorithm

Every lane moves eight contiguous BF16 values (16-byte accesses). The
collapse runs one four-wave CTA per token, so RMSNorm reduces the row once,
and four lanes hold one quantization group; the BF16-rounded result is
quantized from registers (the power-of-two scale is applied as an exact
reciprocal), which saves the quantizer's launch and its re-read of the row.
Post runs one token per CTA so its twenty coefficients are scalar loads;
above 2048 tokens adjacent CTAs take adjacent hidden blocks of one token and
all vector accesses are non-temporal.

## Quantization

### gfx950 row-major block-scaled expert GEMM

`moe/block_scaled.py` consumes checkpoint-order expert rows and grouped route
indices. It reconstructs NVFP4 (group-16 E4M3 scales) or MXFP8 (group-32
UE8M0 scales) tiles as BF16, accumulates native BF16 MFMA products in FP32,
and stores BF16 route rows. NVFP4 row/expert outer factors apply after the
complete dot reduction. This is not the CDNA4-swizzled MXFP4 scale layout.

Only the expert GEMMs differ: routing, quantization, capped SwiGLU and the
BF16 boundaries use the shared portable pipeline, and each route keeps its
flattened token/top-k slot, so the EP reduction and slot-fold order are
unchanged. The quantizers also store the exact BF16 values of their codes,
which the GEMMs read as activations instead of decoding the codes for every
output tile.

MXFP8 prefill calls (1024 rows or more) take the codes instead. The kernel
gathers E4M3 codes and UE8M0 scales of both operands and feeds them to scaled
16x16x128 MFMA, four groups of 32 per operand, with K blocks in order. No
operand is upcast, so the FP32 sums can differ from the BF16 MFMA path and
are not bit-identical to it. Partial K blocks use zero codes and unit scales.
This path loads registers directly and does not use the LDS ring below.

Whole tiles (every model shape) stream through an LDS ring. Direct-to-LDS
copies bring each K block's weights, group scales and activation rows ahead
of the MFMA. They hold no registers, so a program keeps more bytes in flight
than register loads allow. That matters at decode, where each program walks
one tile's K blocks back to back. Each lane reads its weights in the MFMA
B-operand order and upcasts them in registers:

- NVFP4: int32 words, a word of 8 values a lane and K step.
  `v_cvt_scalef32_pk_f32_fp4` upcasts each byte to an FP32 pair, the E4M3
  group scale multiplies in FP32, and one rounding gives BF16. The ring has
  up to 4 stages.
- MXFP8: 8 E4M3 bytes a lane and K step (one 8-byte LDS read). Each value
  converts to FP32, multiplies by its UE8M0 scale `2^(e - 127)` as the
  masked loop does, and rounds once to BF16. The ring has 2 stages, so two
  programs fit a CU at every tile: deeper rings measured slower. A stage's
  scales fill only half the lanes of one 4-byte copy, so the copy repeats
  the tile's rows into rows that are never read.

Both upcasts are exact, so the values, and the K order of the 16x16x32
MFMAs, equal the masked loop's: results are bit-identical. Rows past an
expert's count are not copied and feed only MFMA rows that are never stored.
Ragged shapes keep the masked register loop.

Prefill uses 64-row tiles, so each weight tile is upcast once per 64 route
rows. A 2048-token chunk routes about 43 rows to an expert at top-8 over 384
experts. The ring shortens both expert GEMMs at decode sizes and at a
2048-token prefill chunk. MXFP8 batches of 512 to 1023 tokens keep BF16
activations on 32x128 output tiles with 128-wide K blocks. The results are
bit-identical to the 16x64 decode tiles, and at 848 tokens over 256 experts
both expert GEMMs take 0.53 ms instead of 0.76 ms.

#### Row-range kernels for one MXFP8 bank

A tiled MXFP8 bank of 256 experts, 6144 hidden and 256 intermediate columns at
top-8 takes two more kernels in the row ranges where they were timed. Other
banks keep the kernel above.

- `gluon_mxfp8_moe_routes_prefill_mm_gfx950` (down from 2048 tokens, gate/up
  from 4096) uses 128-row scaled MFMA tiles and issues each K block's loads
  one block ahead. The down projection has two K blocks: its activation tile
  stays in registers for six output tiles. Gate/up has only four output tiles
  an expert, so each XCD takes a run of consecutive tiles and the row blocks
  of one expert read its weights from one L2.
- `gluon_mxfp8_moe_routes_decode_mm_gfx950` (down from 4 to 256 tokens,
  gate/up from 12) keeps the BF16 activations of 16 routes in LDS for a strip
  of output tiles: twelve for the down projection, four for gate/up. Weights
  stream through three LDS slots, one in use, one ready and one refilling.
  `scaled_upcast` turns their codes and exponents into BF16.

The GEMMs and the quantizers around them change variants with the row count.
During startup, the caller compiles every variant for each bank, up to the
largest row count that startup runs.

Both kernels take whole tiles only and run two programs per CU. The prefill
kernel needs 248 of the 256 VGPRs that this allows. It spills with 1024
experts, so a new bank shape needs a register check and a time measurement
before the selection may include it.

### gfx950 group-32 UE8M0 FP8 activations

#### Contract

The kernel quantizes `[M, K]` BF16 or FP16 rows (contiguous K divisible by
32, any row stride) to E4M3 with one UE8M0 scale byte per 32 values. Rounding
is the DeepSeek V4.1 reference: the group amax is floored at `1e-4`,
multiplied by `1/448`, and rounded up to a power of two through its FP32
bits. The output is bit-identical to `triton_quantize_fp8_group32_ue8m0`.

#### Algorithm

Four lanes share a group, each loading one 16-byte vector, and a CTA covers
256 groups so large batches keep many vectors in flight. Groups flatten rows,
so any K and ragged M fill whole CTAs. A power-of-two scale has an exact
reciprocal, so one multiply per value rounds exactly like the reference
division; infinite inputs keep the `x / inf` behavior through `1 / inf`.

### gfx950 SwiGLU with group-128 FP8 activations

`gluon_silu_and_mul_fp8_group128_gfx950` serves
`silu_and_mul_quantize_fp8_group128`: the input of a [128, 128] block-FP8
down projection in one launch instead of a SwiGLU and a quantization launch.

#### Contract

The kernel takes BF16 `[M, 2 * I]` gate/up rows (contiguous columns, any row
stride, `I` a multiple of 128) and an optional positive clamp. It computes
`silu(min(gate, limit)) * clamp(up, -limit, limit)` rounded to BF16 exactly as
the Triton `silu_and_mul` kernel does, then quantizes each row's 128-column
groups in the token-group quantizer's reciprocal form: FP32 scale
`max(amax, 1e-10) / 448` and E4M3 codes `clamp(x * (1 / scale))`. Codes
`[M, I]` and scales `[M, I / 128]` are bit-identical to the two separate
kernels, and are the rows the block-scale GEMMs read (`GroupFp8Rows`). Row
bases are 64-bit; the row count and stride are runtime arguments.

#### Algorithm

One wave per CTA covers 512 output columns of one row, eight contiguous
values (16-byte loads) per lane, so each 128-column group reduces its maximum
over 16 lanes.

### gfx1250 group-32 FP8 activation quantization

`gluon_quantize_fp8_group32_ue8m0_gfx1250` quantizes activations for DeepSeek
V4.1 FP8 and MXFP8 projections.

#### Contract

- Input is BF16 or FP16 `[M, K]` with a unit column stride and `K` divisible by
  32; padded row strides are accepted.
- Output is contiguous E4M3 codes `[M, K]` and row-major uint8 UE8M0 biased
  exponents `[M, K/32]`, bit-identical to `triton_quantize_fp8_group32_ue8m0`.

#### Algorithm

A group's scale is `2 ** ceil(log2(max(amax, 1e-4) / 448))`, taken from the
FP32 bits of the quotient, and its codes are the correctly rounded
`x / scale` cast to E4M3. Each program covers consecutive groups, with four
threads per group and eight elements per thread: 32 groups and four warps
below 49,152 groups, and 256 groups and eight warps from there.

## Layernorm

### gfx950 QK RMSNorm and SSMax query fusion

Query normalization can be fused with position-dependent SSMax scaling while
preserving the rounding of the separate operations. The positional scale
applies only to queries; keys retain ordinary RMS normalization.

## Monokernels

A decode monokernel runs one decoder layer's decode step as one persistent
launch. The layer's stages run as tasks on fixed CTAs and exchange values
through tagged mailbox pairs in a scratch buffer. For the invariants, see the
[monokernel design](../../../../docs/design/monokernel.md). For the ops API and
steps to add a model, see the
[Qwen4-Exp monokernel guide](../../../../tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/README.md).

### gfx950 decode monokernels

`ops/gfx950/monokernel/` holds the building blocks: the plan, the device
schedule, the mailboxes, the MXFP4 GEMV and the trace. Each model has its
stages and layer kernels in a subdirectory.
[`gfx950/monokernel/README.md`](gfx950/monokernel/README.md) describes the
building blocks, the rules for writing a stage and the ISA checklist. Each
model directory has a README for its layer kernels.

#### Contract

- The host passes the layer's plan as one compile-time string, so a kernel
  compiles once for each row count and chain length. Every per-step value is
  a runtime argument.
- All CTAs of the launch must be resident at the same time: one CTA per CU,
  no spills, and no other kernel on the GPU during the launch.
- The caller owns the mailbox scratch buffer and a device step counter, and
  every layer of a step uses them. Nothing clears the buffer. The tag of a
  launch comes from the step and the layer.
- The kernels read and write the regular path's caches and layouts. A
  speculative verify writes only the verify buffers.

#### Algorithm

Each CTA walks the stages in plan order and runs its tasks for each stage. A
stage reads only regions written by earlier stages; because every CTA runs its
tasks in plan order and all CTAs are resident, the launch cannot deadlock.
Each task issues its weight loads before polling its inputs, allowing weight
transfers to overlap earlier computation.

## gfx950 MXFP8 experts with generalized SwiGLU

`gfx950/moe/mxfp8.py` consumes row-major E4M3 weights and activations with
per-32 UE8M0 scales. The existing device aligner groups packed token/slot IDs
by expert. Gate/up and down share the registered
`gluon_mxfp8_precomputed_moe_apply_gfx950` projection kernel, using native
scaled MFMAs with FP32 accumulation. Gate/up applies
`min(gate, limit) * sigmoid(alpha * min(gate, limit)) *
(clamp(up, -limit, limit) + beta)`, then rounds to BF16. The caller quantizes
that intermediate to MXFP8 for down projection. The combine companion sums
FP32 down outputs in route-slot order and rounds once to BF16.

The provider uses a fixed 16-row, 64-column, 512-reduction tile for both
projections. The aligner pads each expert to the same 16-row granularity.
This configuration improves all measured TP4/TP8 projection shapes without
specializing on live batch counts. The launcher accepts explicit tile
dimensions for kernel tuning; they are static throughout serving.

Dimensions are multiples of 32; column/reduction tile tails are masked.
Token counts remain runtime values. Expert and route offsets are widened
before multiplication. Invalid routes produce zero, and duplicate experts
keep independent slots. The caller owns all intermediates; these kernels
retain no persistent allocation or external-library state.
