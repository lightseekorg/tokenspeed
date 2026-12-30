# GEMM weight preparation

TRT-LLM's DeepSeek V3 fused-A projection and cuBLASLt NVFP4 GEMM provider are
built into tokenspeed-kernel's CUDA extension, adapted from TensorRT-LLM.

## BF16 projection-add3

`kimi3_latent_projection_add3` selects `cute_dsl` automatically for Blackwell
BF16 inputs with the TMA-required alignment. Explicit `solution="cute_dsl"`
selects the same implementation. `thirdparty/cute_dsl/linear_add3.py` launches
a CUTLASS-based projection with two residual additions, using the MLA GEMM+gate
pipeline as its foundation.
The projection rounds to BF16 before FP32 residual additions and the BF16 store.
The launcher selects tiles and residual loads from the row count and GEMM aspect
ratio. Startup kernel warmup compiles and loads the finite configurations for
each model weight; row counts and strides remain runtime arguments. The launcher
honors the process PDL setting.

## Blackwell block-FP8 automatic selection

For standard FP32-scaled 128x128 block-FP8 GEMM on SM10x, automatic selection
prefers TRT-LLM CuTe DSL when the activation matrix has `M > 16` rows. At
`M <= 16`, FlashInfer keeps precedence. Its `17 <= M <= 32` exclusion
still applies; if CuTe DSL is ineligible in that interval, selection falls back
to the next compatible backend.

The CuTe DSL route requires contiguous E4M3 operands, 16-byte-aligned operand
and scale pointers, BF16 output, a contiguous 16-byte-aligned output buffer when supplied,
`alpha=None`, and N/K divisible by 128. Other
requests retain compatible fallback selection. Both CuTe DSL registrations
call the same implementation; the low-priority registration keeps explicit
`solution="trtllm_cutedsl"` available for small M. Plugin priorities remain above
both built-in backends.

Backend selection and tile tuning are separate. Once CuTe DSL is selected,
startup autotuning searches its tile, cluster and 2-CTA configurations and
persists the winning choice per shape bucket in the shared autotune cache.
See the [adapter contract](../../thirdparty/trtllm_blockwise/README.md) for
search and fallback behavior. M is the actual GEMM row count, which
can differ from serving concurrency after batching or tensor-parallel gathers.
The PR #1639 comparison shapes use M=C for DEP16 and M=4C for TP4, so their
cutovers are C=17 and C=5 respectively. In a powers-of-two concurrency sweep,
the first samples above those cutovers remain C=32 and C=8.

## Block-FP8 layout compatibility

The CuTe DSL, FlashInfer CUTLASS, Triton, and Hopper DeepGEMM block-FP8 paths
require contiguous A and B. Their registrations declare these constraints so
automatic selection excludes incompatible layouts before launching a kernel.
For the standard FP32-scaled block format, non-contiguous operands can use the
Torch reference fallback, which prioritizes correctness over performance.
Explicit `solution=` requests with incompatible layouts fail during selection.
For BF16/FP16 inputs using online FP32 group-scale quantization, selection uses
the contiguous FP8 layout produced by the quantizer. A strided dense activation
therefore remains eligible for optimized GEMM; prequantized strided FP8 operands
still require a compatible fallback.
The same applies to UE8M0 group-32 online quantization when the dense input
has unit inner stride; that quantizer supports row strides and emits contiguous
FP8 values. A kernel with the `a16_activations` feature takes the 16-bit rows
instead and `mm` skips the quantizer: on gfx950 the FP32-scaled block GEMM
(`gluon_mm_fp8_blockscale_gfx950`) quantizes them itself, bitwise as the
token-group quantizer does, in its decode kernel at the shapes where that
measured faster. For more information, see the
[AMD operations documentation](../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md).

Output and scale constraints differ by backend. CuTe DSL and DeepGEMM require
a contiguous output. CuTe DSL also requires 16-byte alignment. Triton writes
with 64-bit output row offsets. FlashInfer can copy a temporary result into a
strided or unaligned output. The common `mm` API still requires
the output's innermost stride to be one. DeepGEMM also requires contiguous
weight scales; FlashInfer normalizes its scale layouts internally.
For 128x128 block FP8, both CuTe DSL and FlashInfer require 16-byte-aligned A/B
pointers. A contiguous offset view that breaks this alignment falls back to
Triton. CuTe DSL selection also requires aligned scale pointers; an unaligned
scale view falls back to FlashInfer where its M range permits, or Triton.
This scale check is conservative even when a layout copy would align the view.
Online quantization supplies freshly allocated, aligned activations and scales.

The portable Triton block-scale GEMM and the gfx950 skinny MXFP8 GEMM require
`alpha` to be absent. The Torch block-scale reference supports `alpha`.

Activation-scale storage is part of selection. CuTe DSL reads MN-major scales
(`stride(0) == 1`) in place and FlashInfer reads K-major ones; each registration
declares this as `a_scales_layout`, and `mm` derives the trait from `A_scales`.
A one-row or one-column tensor fits both. Callers that quantize first ask
`mm_activation_scale_layout` which layout the selected kernel reads, so neither
the quantizer nor the GEMM copies scales into another layout. Online
quantization writes K-major scales and transposes them explicitly when the
selected kernel reads MN-major.

## Dense FP32 output

For BF16 or FP16 inputs, `mm(..., out_dtype=torch.float32)` stores the FP32
accumulator directly. It must not widen a result already rounded to the input
dtype. Scaling and bias operate on that FP32 result, including when the caller
supplies a strided output buffer. On gfx950, `gluon_mm_bf16_fp32_gfx950` serves
measured BF16 projections. For its shapes and reductions, see the
[AMD operations documentation](../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md);
they need not match a vendor GEMM bit for bit.

## Small dense projections

`mv` selects the registered small-row projection implementation. Its dispatcher
and registry both use the `("gemm", "mv")` operation. The gfx950 row-CTA GEMV
declares its minimum N and K through the shared shape traits, and takes more
than one row only for measured shapes, through its `mnk_problem_filter`.

`mv` and `mm`'s `mv` branch take contiguous activations, and row-strided ones
(unit inner stride, rows a multiple of 16 elements apart and the furthest
element within 2^30, such as a column slice of a wider projection's rows)
only on a kernel whose registration declares the `x_row_strided` trait: such
an `x` takes the kernel a contiguous `x` of its shape would select when that
kernel declares it, and otherwise the path it took before. The gfx950 decode
GEMV (`gluon_gemv_a16w16_gfx950`) declares it; its row stride is a runtime
argument, and a stride that is a multiple of 16 keeps a contiguous `K`'s
specialization, so no stride compiles a binary of its own.

On CDNA4, ordinary GEMM dispatch admits the measured single-row
`[1,8192] @ [4608,8192].T` projection alongside the multirow cases.
The gfx950 skinny GEMM, `gluon_mm_a16w16_skinny_gfx950`, is an `mv` kernel
too: its `mnk_problem_filter` admits only the weight shapes and row counts it
was measured on, and a row's bits there do not depend on the other rows of the
batch. It needs 16-byte-aligned operands and output and declares the
`operands_aligned_16` and `out_aligned_16` traits, which `mv` and `mm`'s `mv`
branch supply: an offset view selects what it would without this kernel.
Supplying them reads tensor addresses only on a platform that registers a
kernel declaring them; other CUDA platforms and CPU read none.
Like every `mv` kernel it is selected by the row count alone, in any forward.
Startup kernel warmup compiles its binaries from any `mm` call that meets
such a weight (`warm_gluon_mm_a16w16_skinny`, beside the TGV warm hook), so
the row counts it takes need not run before serving; outside warmup the
hooks cost `mm` one `is_warming_up()` check. The gfx950 pipelined GEMM,
`gluon_mm_a16w16_pipelined_gfx950`, is an `mv` kernel of the same kind (row
ranges per weight shape, alignment traits, `warm_gluon_mm_a16w16_pipelined`);
it ranks ahead of the decode GEMM and behind the GEMVs.
`warm_gluon_mm_a16w16_decode`
does the same for the gfx950 decode GEMM: it compiles every config the weight
has, measured or derived from its shape, whose row buckets a startup may not
all reach, and `warm_gluon_gemv_a16w16` for the gfx950 GEMV: every row count
its selection filter admits for the weight. These hooks
fire on `mm`'s plain BF16 path only: a startup that reaches the weight no
other way than through a direct `mv`, a `plan`, `solution`, or `override`, or
a GEMM outside `mm` compiles the missed binaries at their first launch,
unless it runs a row count that selects them. For the kernel's contract, see the
[AMD operations documentation](../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md).
Callers that publish directly into a collective buffer pass that buffer as
`out` to the same `mv` operation.

After weight loading, the runtime warms the gfx950 MXFP8 decode GEMM for
each canonical dense linear layout. It runs the linear's normal dispatch at
one row count per configuration in each decode bucket, including split-K
changes within a bucket. BF16 and FP16 calls also warm activation quantization.
The warmup also covers prequantized row slices when they can change scale
alignment. It uses temporary split-K scratch outside the weights region.

`mv_fp8_weight` projects 16-bit rows through a weight-only FP8 weight: E4M3
with one FP32 scale per output channel, as a 16-bit checkpoint quantizes at
load. Activations stay 16-bit, so the only roundings past the weight's are
the FP32 sums' and the output's. The `("gemm", "mv_fp8_weight")` operation
takes up to `MV_FP8_WEIGHT_MAX_M` rows a launch, larger calls run in chunks of
that many, and the Torch reference upcasts the weight a chunk at a time.
`mv_fp8_weight_supported` holds for up to that many rows where a dedicated
kernel serves them. A caller that also keeps the 16-bit weight projects
through that one elsewhere. The cutoff is fixed, not measured per shape: on
gfx950 a 248320 x 5120 head took 342 us at 32 rows and 572 us at 33, against
about 485 us in BF16. The portable reference upcasts the weight in chunks.

`mv_weightless_rmsnorm_gated_sigmoid` normalizes, gates and projects one row
through the `("gemm", "mv_weightless_rmsnorm_gated_sigmoid")` operation. A
registered kernel serves it only where the separate gated norm and `mv` select
the kernels it reproduces bit for bit; otherwise callers keep the two calls.

`mv_rmsnorm_gated_sigmoid` is its multi-row decode form, through the
`("gemm", "mv_rmsnorm_gated_sigmoid")` operation: the GEMV's prologue runs the
per-head `rmsnorm_gated_sigmoid` on 2 to 8 rows, each wave's K step one whole
head. It stands in only where `mm` selects the GEMV it reproduces bit for bit
on the normed rows; `mv_rmsnorm_gated_sigmoid_supported` tells callers when to
keep the gated norm and `mm` as two calls.

`mv_gate_rmsnorm_gated_sigmoid` is the other way round: the gate of
`rmsnorm_gated_sigmoid` is itself a projection (a KDA output gate's
up-projection), and the `("gemm", "mv_gate_rmsnorm_gated_sigmoid")` operation
projects it and normalizes and gates the rows in one launch. Each program takes
the decode GEMV's own MFMA tile of 2 to 16 rows for its gate columns, inside
one 128-wide head, and the head's inverse RMS in the Triton gated norm's order,
so it stands in bit for bit only where `mm` selects that GEMV for the gate
input; `mv_gate_rmsnorm_gated_sigmoid_supported` tells callers when to keep
`mm` and the gated norm as two calls.

On SM107, BF16 projections run FlashInfer's CuTe DSL low-latency GEMM at
M <= 32, as on SM100 and SM103, when `_sm107_cute_dsl_bf16_admits` admits the
weight: K a multiple of 128, and either at most 8192 output columns or
K >= 2048 and at most 96 MiB. CuTe DSL is pinned there as the measured winner;
other weights, such as an LM head or a wide projection with a short K, keep
cuBLASLt, which measured faster on them at 16 to 32 rows. Startup tuning
covers M=1/2/4/8/16/32. The kernels accumulate in FP32 and return BF16;
reduction order can change rounding relative to the original GEMM.

## Decode GEMMs on small weights

On SM100, SM103 and SM107, `mm` runs a BF16 GEMM on one pinned FlashInfer TGV
tile instead of cuBLASLt when all of these hold:

- No bias, BF16 output, and no plan, `solution`, override, scales, or `alpha`
- `TGV_DECODE_MIN_M < M <= TGV_DECODE_MAX_M` (32 < M <= 512). Up to 32 rows
  (`BF16_GEMM_MAX_M`), `mm` takes FlashInfer's joint BF16
  GEMM (`flashinfer_bf16_gemm`) instead, in which FlashInfer's tuner chooses
  among its TGV and CuTe DSL tactics (CuTe DSL only on SM107, as described
  earlier).
- `K >= TGV_DECODE_MIN_K` (2048), and this rank's weight fits in L2.
- `select_tgv_decode_tile` finds a tile for the GEMM under the following rules.
- PDL is enabled (`pdl_enabled()`, which the server's `--disable-pdl` turns
  off).
- The operands meet the joint BF16 contract (`flashinfer_joint_bf16_supported`):
  contiguous, 32-byte aligned, K a multiple of 8 (of 128 on SM107, where the
  joint path pins CuTe DSL), and, on SM107, N <= 8192 or a weight of at most
  96 MiB.
- Serving has not started (`is_serving()`).

`kimi3_qkvfab_projection`, K3's KDA input projection, sends the rows its own
dispatch leaves to cuBLASLt through the same route.

Under PDL, TGV loads weight tiles while the producer kernel still runs and
waits only before loading activations; cuBLASLt starts loading after the
producer finishes. FlashInfer's tactic profiling times each GEMM alone and
cannot see that overlap, so `select_tgv_decode_tile` chooses the tile itself.
The choice depends only on M, N, K, the weight size, the SM count, the shared
memory each TGV CTA launches with, the L2 size and the PDL setting:

- The tiles are 2-CTA tiles of 128 weight rows by 16, 32, 64 or 128
  activation rows (`tgv_decode_tiles`), each with as many stages as the
  shared memory holds: 12, 11, 9 and 7 in 227 KiB (SM100, SM103), and 18,
  16, 13 and 10 in 327 KiB (SM107). A stage holds 128 K-columns of the CTA's
  64 weight rows and of half the activation rows.
- TGV has no split-K and gives each CTA a whole SM. While the producer runs,
  each CTA stages the first `stages * 128` columns of its weight rows. When
  the deepest tile stages at least half of K (K <= 3072 on SM100 and SM103,
  K <= 4608 on SM107), the first of the 16-, 32- and 64-row tiles whose grid
  fits in one wave and holds at most `TGV_DECODE_STAGED_BYTES` (36 MiB) of
  pipelines wins: up to one wave on SM100 and SM103, 112 CTAs on a 212-SM
  GPU.
- Otherwise most of K streams after the producer, each weight tile's K on
  one CTA. Weights of fewer than `TGV_DECODE_MIN_ROWS_PER_SM` (10) rows per
  SM keep cuBLASLt. Others take the first of the four tiles within the same
  pipeline bound; weights of at least twice as many rows may take the
  one-wave tile whose grid has the fewest CTAs.

A GEMM for which none fits keeps cuBLASLt, and so does every GEMM without
PDL, which has no overlap to gain.

The bounds are measured in a captured PDL chain of an RMSNorm and the GEMM on
a weight cold in L2. On GB300, TGV beat cuBLASLt on most shapes with
2048 <= K <= 3072 and weights up to 16 MiB, by up to 1.30x. It lost on many
shapes at K of 512 to 1024, on some at K = 1536 (down to 0.92x), and at
K >= 4096 with few weight rows, down to 0.73x at K = 7168 with 160 rows.
There the rule routes the same GEMMs to the same tiles as the window it
replaced; it adds weights above 16 MiB, and K above 3072 for weights of at
least 10 rows per SM, which GB300 has not measured.

On a 212-SM GPU the chain covered 92 weights, N = 64 to 12288 and K = 512 to
8192, at M = 48 to 512. Over these 736 GEMMs the rule took 5.6% less time
than cuBLASLt, against 1.9% for the window it replaced (K <= 6144, at most
32 MiB and at least 512 rows, grids of half the SMs). Grids beyond the
pipeline bound lost up to 26% when K was half staged (512 x 2560 at 384
rows). Weights of fewer than 10 rows per SM lost up to 30% at K >= 6144,
and a weight larger than L2 (12288 x 7168) lost too. K3.1's KDA input
projection shard at TP8 (6288 x 7168, 86 MiB) takes the 64-row tile up to 64
rows and the 128-row tile from 65 to 256 rows: 12.6 against 15.6 us at 128
rows, 14.7 against 16.7 at 192 and 15.2 against 17.9 at 256. At 384 and 512
rows no tile fits in one wave, and cuBLASLt, faster there, stays.

These are bounds on shape, not a list of layers. On a quantized checkpoint,
the BF16 GEMMs that reach them are the projections the checkpoint leaves
unquantized. On a BF16 checkpoint they also admit dense projection shards
under tensor parallelism: at TP4, a model with hidden size 3072 and 8 KV
heads of 128 has a 7.5 MiB fused QKV shard (K = 3072), routed up to M = 448
on 148 SMs, while its output projection shard (K = 768) keeps cuBLASLt.

The serving gate has a different reason than the joint path's, which
compiles once per row count. TGV compiles once per tile, but the route was
measured only inside CUDA graphs. So graphs captured at startup, decode graphs
and prefill graphs of 33 to 512 tokens alike, keep the TGV launches they
recorded, and eager calls while serving keep cuBLASLt. The gate also keeps
TGV compilation out of serving when startup compiled no tile, as under
pipeline parallelism without CUDA graphs.

A TGV tactic id is a position in FlashInfer's tactic table, so
`resolve_tgv_tactics` finds the tiles by shape. If the installed FlashInfer
lacks one of them or its TGV launcher, a warning is logged once and these
GEMMs keep cuBLASLt. TGV compiles once per tile, PDL setting, and operand
layout, never per shape. `kernel_warmup` compiles the four tiles at startup.
Pipeline parallelism skips kernel warmup; there, the eager passes before each
graph capture compile the tiles that graph uses. Either way, no tile compiles
per row count, during capture, or while serving.

Like the joint path, the route is a shortcut in `mm` ahead of registry
selection, not a registered kernel: for the GEMMs it routes, it precedes every
registered BF16 `gemm.mm` kernel, plugins included.

TGV accumulates in FP32 and rounds once to BF16. Its reduction order differs
from cuBLASLt's, so its results are not bitwise identical to cuBLASLt's: a
decode batch replayed from a captured graph and an eager call of the same
shape after serving starts can differ in the last bits. Repeated TGV calls on
the same inputs, eager or replayed, agree bit for bit.

## Startup tuning of cuBLASLt projections (NVIDIA)

Set `TOKENSPEED_CUBLASLT_TUNED=1` to tune a merged, unquantized BF16 GDN
input projection on SM107 during startup. The normal warmup forward supplies
the layer and its layout. A rank searches only 160 and 192 rows present in its
decode graph plan. These rows were measured at K=2560 and N=16480. At 128
rows the default remains in use.
`--enforce-eager` and `--disable-autotune` both skip this warmup.

Each key requests up to eight cuBLASLt heuristics, with at most six iterations
and 30 ms per candidate. After warmup, Torch only looks up exact GEMM keys.
Other shapes keep the default implementation. The tuner stores its choices in
CPU memory. They apply to matching GEMMs in this rank regardless of caller.
There is no tuning file. An externally configured PyTorch TunableOp takes
precedence, including disabled tuning and a default results file.

### Read-only 288-row GDN projection profile (SM107)

For single-GPU serving on CUDA device 0, the kernel package includes an
opt-in PyTorch TunableOp profile for the merged BF16 projection with 288
rows, 2560 input features and 16480 output features. For example, a verify
graph with 72 request slots and four query rows per slot has this shape.
The profile selects a 192 × 160 cuBLASLt tile for the measured contiguous
input and transposed weight layout.

Set these variables in the worker environment before launching the service:

```bash
kernel_dir=$(python -c 'from importlib.util import find_spec; print(next(iter(find_spec("tokenspeed_kernel").submodule_search_locations)))')
export PYTORCH_TUNABLEOP_FILENAME="$kernel_dir/ops/gemm/_cublaslt/configs/sm107-gdn%d.csv"
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0
```

PyTorch substitutes the device ordinal for `%d` and validates the device,
PyTorch version (2.14.0) and cuBLASLt version (13.8.1) in the file. This
profile contains one GEMM key. With tuning disabled, other GEMMs use the
PyTorch default. Selecting this external profile also skips TokenSpeed's
160/192-row startup search. If the worker already uses a TunableOp file,
keep that configuration and add the GEMM row only when all validators match.

To qualify another PyTorch release, use the validators from that build and
check the 288-row BF16 output, the kernel dispatched during graph replay,
and the timing against its default before publishing a profile for it.

## Offline-tuned BLAS solutions with TunableOp (ROCm)

Dense BF16/FP16 projections that no registered kernel claims run `torch.mm`,
which on ROCm takes hipBLASLt's heuristic solution. For skinny row counts, such
as speculative-decoding verify steps, a measured solution can be much faster.
TunableOp times both hipBLASLt and rocBLAS solutions, so a tuned file can list
either kind (rocBLAS ones are named `Gemm_Rocblas_*`).

`hipblaslt.py` is the runtime entry point; the loader, the stack check and the
tuning tool are in `_hipblaslt/tuning.py`. Tuned files are committed in
`_hipblaslt/configs/`, one per GPU architecture:
`gcn_arch=`*`architecture`*`.csv` serves every GPU whose `gcnArchName` equals
the file's `GCN_ARCH_NAME` stamp. A file has one section per software stack:
the `Validator` rows TunableOp writes (PyTorch, HIP, hipBLASLt and rocBLAS
builds, and the architecture), then the GEMM rows tuned on that stack, so the
ROCm 7.2 and TheRock builds each keep their own rows. TunableOp checks
solutions against the stamp, and the file is chosen by the architecture stamp
alone, never by `torch.cuda.get_device_name()`, which some drivers report as a
generic `AMD Radeon Graphics`. Every GPU model of an architecture
loads the same solution rows. A row may change result
bits against the default solution, within BF16 rounding, but it must be
correct on every GPU model of the architecture and not slower than the
default on any of them.

Serving loads its GPU's architecture file (`find_hipblaslt_tuned_file`)
automatically, through `hipblaslt.py`, once per process and before graph
capture, and replays the section of the running stack read-only through
PyTorch TunableOp. GEMMs the section does not list keep the default solution. Serving never rewrites the file, and
tunes only with the following opt-in switch. An architecture without a file logs a
warning that its GEMMs run untuned and keeps the defaults.

A section is valid only for the PyTorch, HIP, hipBLASLt and rocBLAS versions
and the GPU architecture stamped in its `Validator` rows. When no section
matches the running stack, the file is ignored with one warning and every GEMM
keeps the default. Tune a section for each serving stack, on an idle GPU of
the serving type, for each weight shape `N x K` and each row count to cover
(captured verify or decode token counts):

```bash
python -m tokenspeed_kernel.ops.gemm._hipblaslt.tuning --dtype bfloat16 \
    --shapes 14336x5120,5120x6144,16480x5120,34816x5120,5120x17408 \
    --rows 64,128,192,256,384,512
```

Without `--out`, the tool writes the architecture file of the GPU it runs on
in `_hipblaslt/configs/`. If the file has a section with the running stack's
stamp, its GEMMs are kept and only new ones are timed; otherwise the tool adds
a section. Sections of other stacks are kept as they are; delete a section to
re-tune its GEMMs. Before committing new rows,
check each on every GPU model of the architecture: drop a row that is slower
than the default on any of them. Tuning rotates weight copies through
`--cold-bytes`, so each timing reads the weight from HBM as a serving step
does. Another solution can sum K in another order, so
results differ from the default within BF16 rounding.

To cover GEMMs the file does not list without regenerating it, such as a new
model or a new stack, set `TOKENSPEED_HIPBLASLT_AUTOTUNE=1` (off by default).
During kernel warmup, before graph capture, serving then runs one eager
decode step per captured batch size inside `hipblaslt_online_tuning()`:
TunableOp times every solution of each GEMM it has no entry for, with the
same rotating cold-weight buffer as the tool (512 MiB), and keeps the
fastest. GEMMs the loaded section lists are not re-timed, and a file with no section
for the running stack is still ignored, so then every GEMM of those steps is
tuned. Tuning stops
before capture; the picks stay in the process and nothing is written, the
committed file included. The cost is startup time on every start and every
rank, and picks may differ between starts and ranks within BF16 rounding;
commit the file with the tuning tool described earlier to fix them.

## Per-token/per-channel FP8

Per-channel FP8 projections use FP8 E4M3 weights with FP32 scales per output
channel and dynamically quantize activations per token. This scale format is
distinct from block scaling. Native FP8 matrix arithmetic uses FP32
accumulators but need not match sequential FP32 arithmetic.
The small-row Triton and PyTorch rowwise GEMMs support NVIDIA SM100 and newer.

`mm(x, w.t(), B_scales=s, quant="fp8")` with 16-bit `x` quantizes the rows
per token (`quantize_fp8(granularity="token")`) and then runs the selected
FP8 GEMM, which receives the `a_online_fp8` trait. A kernel with the
`a16_activations` feature takes the 16-bit rows instead and multiplies them
as they are. On gfx950 that is the FP8-weight decode GEMV
(`gluon_mm_fp8_channel_gemv_gfx950`) at the decode rows where it measured
faster: there the weight read sets the time, so quantizing the activations
would only add a launch and a rounding. The result is the weight-only FP8
product (more precise than the W8A8 one, not bit-identical to it); a decode
row and a prefill row of the same token can therefore differ in the last
bits, as they already can between any two GEMMs. Past those rows, the skinny
FP8 GEMM, the Triton row-wise GEMM or, for prefill rows of the measured
shapes, the Gluon per-channel GEMM (`gluon_mm_fp8_channel_gfx950`) run on the
quantized rows. The AMD ops README documents these kernels and their shapes.

## Startup tuning coverage

During `ops.tuning.autotune`, FlashInfer MXFP8, per-tensor FP8, CUTLASS NVFP4,
SM100/103 W4A16, and fused NVFP4 GEMMs cover the shared token budget, including
larger observed inputs and the enclosing native bucket. Native mappers,
constraints, and caches are preserved. Explicit buckets and disabled profiling
retain their semantics; small-M BF16 keeps its bound.

## Decode-size BF16 projections

`triton_skinny.skinny_mm` computes `x @ w.T` for up to 32 BF16 rows on NVIDIA,
streaming the weight once. Its module docstring records the split-K fold, which
keeps a row's result independent of the batch, and its PDL order.

## Block-FP8 DeepGEMM

`solution="deepgemm"` selects the appropriate block-FP8 kernel for the GPU.
Explicit overrides are `deepgemm_mm_fp8_blockscale` on SM90 and
`deepgemm_mm_fp8_blockscale_packed` on SM100/SM103/SM107. Serving can opt in with
`--dense-gemm-backend deepgemm` for standard block-FP8 dense linears. The
default `auto` route remains unchanged; routed experts use their own backend.

This optional DeepGEMM integration supports SM90, SM100, SM103 and SM107, contiguous
E4M3 operands A[M,K]/B[N,K], BF16 output, N divisible by 64, and K divisible
by 128. On Hopper it converts canonical FP32 1x128 activation and 128x128
weight scales to the required layout without UE8M0 rounding. Conversion is part of each call,
including graph capture; no persistent weight cache is created. Unsupported
forced calls fail explicitly. It does not claim batch-invariant numerics.

On SM100/SM103/SM107, dense FP8 layers configured for DeepGEMM call
`prepare_deepgemm_fp8_weight` after loading. It requantizes weights onto
power-of-two scales and packs them once. The layer pins DeepGEMM for forward.
Activations use the registered `packed_ue8m0` quantizer,
which directly writes TMA-aligned int32 scales with initialized padding.
GEMM consumes these packed scales without per-call copies or packing.
The quantizer and DeepGEMM follow the global PDL setting and work in CUDA
Graphs and on auxiliary streams. Default FP32-scale dispatch is unchanged.

## Grouped BF16 projection

`grouped_bf16_projection` returns contiguous `[tokens, groups, rows]` output
so the next projection can flatten the last two dimensions without a copy.
On gfx950 with a HIP 7.2 PyTorch build, writing a batched product into the
transposed output can put values in the wrong rows. The PyTorch implementation
uses a temporary contiguous batch when that view is strided, then copies
the result into the requested layout. Single-token and single-group products
still write directly to the output, as do other architectures and HIP builds.

## Grouped FP8 projection

`grouped_fp8_projection` computes `einsum('tgk,gnk->tgn')` from E4M3
activations and weights that both carry one UE8M0 scale per 32 K channels
(DeepSeek V4.1's grouped `wo_a`). `prepare_grouped_fp8_projection` re-lays the
canonical `[groups * N, K / 32]` weight scales out once for the serving kernel
and returns None where no kernel serves the weights, so callers keep their
dequantized BF16 path. `has_grouped_fp8_projection` answers the same question
from the device and shape alone, before any weight is loaded. The DeepGEMM
kernel (SM100/SM103/SM107) takes activation scales packed four per int32, MN-major
and TMA-aligned, which is what `dsv41.rope_quantize_fp8_grouped` writes.
`grouped_fp8_projection_quantize_fp8` instead writes E4M3 codes of the
BF16-rounded result with packed scales in that same layout, which
`fp8_projection` (a dense E4M3 GEMM, `prepare_fp8_projection` for its weight
scales) reads directly, so no quantization kernel runs between the two.

On Ascend 950, preparation exposes the canonical UE8M0 bytes as int16
pairs. V4.1 stores MN-major copies for its grouped and dense output GEMMs
at weight load and refreshes them in place after weight updates. After
inverse RoPE, CANN quantizes
32-channel activation blocks. The grouped FP8 einsum writes E4M3 output and
int16 scales directly to the dense FP8 GEMM. The dense projection returns
BF16. For V4.1 Flash decode, a full 32-core Ascend partition can execute
both projections and the intermediate cast in one DeepGEMM launch. The native
ABI supports eight 4096-wide groups, rank 1024, and hidden size 5120. It uses
the same MN-major weight scales and the packed activation scales returned
by MegaAttn. The two projections share the scale layout through
`prepare_fp8_projection(..., upstream_scales=...)`. This path exercises the
one-token and maximum-token shapes at warmup. Standalone V4.1 dense
projections use the same registered operation. A BF16 input is quantized
in 32-channel groups, while a prequantized input passes its scale
bytes. Main and index Q can share one GEMM when both consume the same
normalized query rows. The main Q linear prepares its own MN-major scale
buffer under head TP 1, including on layers without an indexer. Its weight
update copies the new exponents into the same buffer. Once both linears are
ready, the combined projection keeps their checkpoint weights in adjacent
rows and refreshes a separate MN-major scale buffer at its original address.
A reload that changes a prepared joint projection's scale format requires a
new model instance.

On SM100/SM103/SM107, DeepGEMM picks a tile configuration from the token count (one per 16 tokens)
and JIT-compiles each on first use. `warmup_fp8_projections` launches every
configuration up to a token bound at startup so serving never compiles.

## MXFP8 (1x32 UE8M0) startup warmup

`flashinfer_mm_mxfp8` uses FlashInfer's CuTe DSL runner, which compiles each
tactic, and its cluster probe, on first execution. When startup loads a
persisted autotune cache or runs without autotuning, only the warmup batch's
row count runs. During `kernel_warmup(enabled=True)`, each new
`(device, N, K, dtype, out_dtype)` shape also runs FlashInfer's hybrid token
buckets up to `max(M, get_autotune_max_num_tokens())` under lookup-only
`autotune(tune_mode=False, ...)`. Every cached or default serving tactic then
compiles before serving starts, without profiling; its scratch rows are freed
when the call returns.

## Small-N BF16 Split-K policy

`flashinfer_mm_bf16_small_n_splitk` uses FlashInfer's cached CuTe DSL Split-K
launcher with tile `(64, 8)`, four K splits and six pipeline stages. Automatic
SM107 dispatch admits the measured `(M,N,K) = (4,640,2560)` projection with
PDL, contiguous BF16 operands/output and 32-byte pointer alignment. This is a
measured performance policy, not the implementation's shape contract. Other
shapes and unaligned views keep the GEMM selection; explicit overrides
remain authoritative. FlashInfer validates the callable's wider tile support.
The small-N policy takes precedence over the startup BF16 shortcuts so CUDA
graphs capture the registered projection. The registry still checks layout
and alignment before selecting the kernel.

The ordinary `mm` wrapper applies bias. The kernel preserves a supplied output
and rejects unsupported scale arguments. Its cached callable uses runtime row
counts, so changing M does not add specializations. The provider is optional;
builds without this FlashInfer module retain the registered kernels.

## Cluster split-K projection

On SM107, `cute_dsl_splitk_projection` serves two Kimi K3 MoE front
projections at decode widths above the K3 decode chain: the routed latent
shard, written straight into the multicast mailbox's strided rows, and the
shared-expert gate/up. It runs the K3 decode chain's vendored cluster split-K
with every TMA descriptor a kernel parameter, so it keeps no device state. Each
cluster reduces its K slices through DSMEM and stores once, every BF16 pair as
one 32-bit word, so the mailbox's 32-bit Lamport poll never sees half a word.
`splitk_projection_tactic` derives the tactic from the shape and the GPU: four
token tiles (rows per tile rounded up to 16), one 64-row weight tile per CTA,
the deepest K split in {4, 2, 1} whose grid fits half the SMs (the two
projections run beside each other on two streams), and the deepest pipeline
the shared memory holds. On that budget the shared gate/up's 24 weight tiles
run unsplit (whole-K); only the latent's 7 tiles split K.

Each caller passes the rows at which the split-K beat cuBLASLt's pick. The
latent serves 65 to 192 rows: there cuBLASLt runs a split-K GEMM plus a
`splitKreduce` kernel that writes the multicast mailbox, 7.0 + 5.0 us against
6.4 us at 128 rows in a TP8 profile of the served model (one rank, SM107), and
the two projections started together on one GPU took 12.0 us against 15.3 us
at 192 rows. At 256 rows the latent alone was faster in situ (10.6 us against
7.0 + 5.9 us) but started the routed experts 5.3 us later beside cuBLASLt's
whole-K shared gate/up, so it keeps cuBLASLt there. Rechecked beside the
split-K shared gate/up, cuBLASLt's latent GEMM and reduce (8.4 us from their
start) still end before the split-K latent would (at least 9.5 us). The shared
gate/up serves 65 to 512 rows. To 128 rows it is faster: 7.5 + 3.1 us against
9.5 us at 128 rows. Past 128 rows it is slower alone (10.0 against 8.8 us at
256 rows, 15.9 against 9.9 us at 512) but holds half the SMs. It runs on the
fork's branch beside the latent's reduce, Lamport gather and MXFP8
quantize/route. cuBLASLt's pick there puts one 255-register, 256-thread CTA on
each of 192 SMs, so those main-stream kernels get the other 20 SMs; the
split-K's 96 CTAs leave them 116. Where cuBLASLt runs whole-K (256, 448 and 512
rows), the two outputs are bitwise equal.

Other rows keep cuBLASLt, and weights wider than 1536 rows were not measured.

Once serving, a tactic startup did not compile is declined, so no batch shape
compiles on the forward thread.

Each output is the FP32 sum of the same products in another order, rounded once
to BF16.

Outside the row range of the router logit partials below, the router keeps
cuBLASLt for its whole projection: its FP32 logits choose the top-16 experts,
and another summation order changes the choice on near-ties (7 of 268,800
tokens with real router weights). Within that range the partials deliberately
take another summation order, for the speed measured there.

## Router logit partials

`router_logit_partials(hidden_states, weight)` (operation
`gemm/router_logit_partials`) projects BF16 router logits as
`RouterLogitPartials`: contiguous FP32 `[slices, M, N]` sums over consecutive
K slices, from one cuBLAS batched GEMM over strided views of the operands. A
sigmoid-bias top-k kernel declaring the `logit_partials` feature adds a row's
partials in slice order as it loads it (see the MoE README), so the router GEMM
needs no split-K reduce kernel ahead of the top-k.

`router_logit_slices` picks the most slices whose `ceil(M / 128) * ceil(N /
128) * slices` output tiles fit the device's SMs, among splits into whole
128-wide K tiles at least 1536 wide. Where none fits it returns 1 and the
caller projects the logits whole. `kimi3_router_logit_partials` applies this
where `kimi3_router_projection` would take cuBLAS (the two share that
decision); the rows its `ll_bf16` and `cuda` kernels serve keep them. For K3's
router (7168 to 896) on a 212-SM GPU that is four slices from 33 to 896 rows
and two from 897 to 1920.

Router GEMM plus top-k, us, CUDA-graph replay with L2 flushed between
iterations, random weights:

| Rows | 48 | 64 | 128 | 256 | 384 | 512 | 768 | 1024 | 1536 | 1920 |
|---|---|---|---|---|---|---|---|---|---|---|
| Whole projection | 10.8 | 10.3 | 10.5 | 14.0 | 19.9 | 21.4 | 20.8 | 22.8 | 26.6 | 27.8 |
| Partials | 9.3 | 9.3 | 10.7 | 13.0 | 17.5 | 18.5 | 19.0 | 21.4 | 21.9 | 25.5 |

The GEMM alone drops from 10.3 to 6.0 us at 256 rows and from 11.4 to 7.8 us at
512; the partials add 0.5 to 1.6 us to the top-k, which K3 runs beside the
next GEMM on another stream. From 256 to 1024 rows, 1024- and 896-wide slices
of the 7168 reduction ran no faster than 1792-wide ones, which sets the 1536
floor. The slice-order sum is another summation order than the whole
projection's, so near-tie expert choices can differ from it; against an FP64
reference the logits' relative error at 512 rows is 1.8e-6 with four slices
and 3.8e-6 whole.

## Weight-only block FP8 with BF16 activations

`plan_w8a16_fp8_block_mm` binds the `gemm/w8a16_fp8_block_mm` operation
once for a layer's input/output dimensions and numerical envelope. Its leaf
accepts contiguous E4M3 `[N, K]` codes, FP32 `[ceil(N/128), ceil(K/128)]`
scales and BF16 `[M, K]` input rows, and writes BF16 `[M, N]` output.
It must compute with weights rounded as `BF16(FP32(code) * scale)` and
preserve the selected envelope, without quantizing activations or retaining
a decoded weight copy. A fused provider may use a different reduction order
from a dense BF16 GEMM; bitwise equality across providers is not required.
A provider declaring `batch_invariant` must preserve each row's result when
the batch changes.

The leaf calling convention is positional: `leaf(x_contiguous, codes, scales,
out)`. All four tensors are contiguous with 16-byte-aligned base pointers;
`out` is a preallocated BF16 `[M, N]` tensor that the leaf must write in place.
Its return value is ignored. The wrapper skips the leaf for `M == 0` and
returns an empty output. Optional bias
is added in place by the wrapper after the projection and is never passed to
the leaf; the wrapper returns the same output storage.

The `operands_aligned_16`, `scales_aligned_16` and `out_aligned_16` traits
guarantee base-pointer alignment only. A provider requiring aligned row starts
must constrain the static `n`/`k` traits so its row byte widths, including
`4 * ceil(K / 128)` for scales, satisfy that requirement.

The fixed plan includes operand, scale and output base-pointer alignment. For
fused dispatch, canonical codes and scales must already have 16-byte-aligned
base pointers. The runtime validates this when processing loaded weights so
misaligned storage fails before serving. Loading and dispatch share
`validate_w8a16_fused_weight_alignment` from this kernel module.
The wrapper also rejects unaligned
weight views instead of copying the full weight on every forward. It normalizes
only activation rows into aligned contiguous storage and validates the actual
pointers before dispatch.
Already aligned contiguous inputs pass through without a copy. The composite
decoder keeps accepting unaligned weight views.

Providers declare hardware, alignment and batch-invariance requirements in
the registry. When no fused leaf supports the layer, the planner retains
the block decoder plus planned BF16 GEMM, including partial blocks.
This compatibility choice does not depend on the serving batch size; an
explicit unavailable kernel override still fails. Both paths read canonical
codes and scales on every forward, including after in-place weight updates.

### Low-row MXFP8 grouped output projection

Blackwell uses split-K for grouped projections with BF16 or quantized output
for up to 64 rows, 2,048 total output channels and 65,536 output elements.
This admits 64 rows at 1,024 channels and 32 rows at 2,048 channels.
K is 4,096. Read-only weights and packed 32-channel scales must have the
prepared DeepGEMM layout. Each CTA computes 128 output channels over one
of 16 slices of 256 input channels. Both outputs use the same FP32 sum
of partials rounded to BF16. The FP8 epilogue quantizes that BF16 result
and packs its UE8M0 scales. The per-call temporary
has one FP32 entry per split and output in the rounded row bucket.
The different FP32 addition order can change rounding near an FP8 boundary.

### Fused Blackwell MXFP8 grouped output projection

On SM100/SM103 GPUs with an even SM count and sufficient opt-in shared memory,
`deepgemm_grouped_fp8_output_projection` registers DeepGEMM's experimental
`v41f_wv_o_proj` kernel under `("gemm", "grouped_fp8_output_projection")` for
the DeepSeek V4.1 output geometry (`groups=8`, `rank=1024`, `width=4096`,
`hidden=5120`). The kernel fuses `wo_a`, the per-32 UE8M0 FP8 cast, and `wo_b`
into a single launch, avoiding the intermediate FP8 global-memory round-trip.

`grouped_fp8_output_projection_eligible_rows` and
`grouped_fp8_output_projection_eligible` gate dispatch to contiguous E4M3
activations and MN-major int32 scales for row counts in `1..2048`
(`0 < num_tokens <= GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS`), and the
registered wrapper validates the same contract. On GB300 across 40 DeepSeek
V4.1 layers, measured latencies beat separate `wo_a + wo_b` across 1,024 to
2,048 rows (56.8&nbsp;microseconds vs. 137.4&nbsp;microseconds per layer at
1,024 rows; 70.3&nbsp;microseconds vs. 119.6&nbsp;microseconds at 1,152 rows;
71.0&nbsp;microseconds vs. 113.4&nbsp;microseconds at 1,280 rows). Above
2,048 rows, callers fall back to the separate two-kernel sequence.

`v41f_wv_o_proj` compiles per 256-token `num_m_blocks` bucket and allocates a
per-`(device, stream, num_m_blocks)` ready buffer on its first launch.
`warmup_grouped_fp8_output_projection` runs every reachable 256-token bucket
up to `GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS` at startup so serving never
JIT-compiles, and the wrapper allocates the ready buffer under
`persistent_workspace_region()` so memory release leaves zero bytes in
ordinary CUDA allocator segments. Exact-numerics (bitwise) envelopes retain
the separate path.
