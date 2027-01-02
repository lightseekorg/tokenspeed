# GDN kernels

## Decode workspace

FlashInfer caches two index arrays for each batch size and device in its
pretransposed decode path. The audited host adapter allocates these arrays
in the registered persistent workspace region, including batch sizes seen
after warmup. Only these cached arrays need to survive release and resume.
The output and other temporary tensors retain their usual allocator.

## Indexed prefill state

`gdn_chunk_prefill` accepts `GdnPrefillStatePages` when the selected scan
supports separate read and write indices. It reads the K-last state pool and
writes final states back through those indices. A read index of `-1` starts
from zero and a write index of `-1` skips the store. Several sequences can
read the same prefix page. Each working page that is written belongs to one
sequence in the scan. CUDA Graph replay refreshes the indices at fixed
addresses. An unused request slot repeats the preceding token offset and
sets both indices to `-1`. The scan skips the slot, so a full token bucket
can be replayed with fewer active requests. The indexed checkpoint scratch
uses the pool dtype.

## Triton prefill KKT

Accumulate `K @ K.T` before applying the row-wise beta scaling. This avoids
the Hopper WGMMA shared-buffer lifetime bug triggered when a loaded K tile
also feeds a separate register-side beta multiplication. Applying beta after
the FP32 accumulation also avoids rounding beta-scaled K back to its storage
dtype before the dot product.

## Gated DeltaProduct (GDP)

Every runtime-facing GDN op (`gdn_chunk_prefill`, `gdn_decode_step`,
`gdn_decode_mtp`, `gdn_chain_verify`, `gdn_replay_commit`, and their support
queries) takes explicit keyword-only `num_householder` and `decay_lower_bound`
parameters with no defaults (GDN callers pass `1` and `None`).

Per real token `t`, GDP applies one log-decay
`g_t = max(-exp(A_log) * softplus(a_t + dt_bias), decay_lower_bound)` in FP32
(`S *= exp(g_t)`), then `n = num_householder` rank-1 delta updates with
head-major `k [..., H, n, K]`, `v [..., HV, n, V]`, and `b [..., HV, n]`
(L2-normalized `k`, FP32 `sigmoid(b)`), followed by one L2-normalized query
readout `o_t = scale * S q_t`. `decay_lower_bound` must be nonpositive (a
log-decay floor of at most 0): the support queries and ops reject a positive
one, which chunked prefill could not honor.

- **Triton decode / MTP / replay commit**: decay once, apply all `n` updates
  with the state tile in registers, then read out once per real token.
- **Triton prefill**: keeps 64-sub-step chunks (`n = 3` maps 64 real tokens to
  3 chunks so 64/128-token checkpoints stay aligned on chunk boundaries),
  expands per-token decays inside `chunk_local_cumsum`, and uses
  `chunk_fwd_kernel_o_gdp` so `chunk_o` reads only real-token `q` rows and
  writes only real-token `o` rows. Global offset products across `_triton/*`
  advance base pointers in int64 before adding tile offsets.

## CuTe DSL WY verification

`gdn_decode_mtp` selects the output-only TF32 MMA kernel for ReplaySSM through
the normal registry. It accepts BF16/FP16 Q/K/V with `K=128`, `V in {64, 128}`,
`num_householder in {1, 3}`, an optional nonpositive runtime
`decay_lower_bound` (a log-decay floor), grouped value heads, BF16/FP16/FP32
K-last initial states, and 1–16 tokens. For
`num_householder > 1`, warps back-propagate each output query through the `n`
sub-steps of every ancestor token before multiplying `H0` and `V` via TF32 MMA.
Chains and trees share the same WY computation; the facade's tree workspace
contract restricts its output-only trees to 8–16 nodes.

The registration constrains platform, dtype, head dimensions, token count and
output-only execution; its specialized priority wins over general recurrence
on supported NVIDIA geometry, for both BF16 and FP32 state. Tree support is a
trait, so chain-only kernels are excluded without forcing a solution. Explicit
`solution` and `override` requests still apply. Cache-pool capability queries
use the same execution traits and state dtype when checking for packed
projection views. Output-only chains use this same registry entry, including
the Triton chunked-chain candidate described in [Chain verification](#chain-verification).

Automatic BF16 state-writing verify and ordinary decode require the
`padding_safe` trait, so the selected kernel preserves the reserved null page.
The operator owns this policy; runtime code supplies no solution choice.
Explicit solutions retain their documented padding contract. Page-strided input
or output pools require the `strided_state` trait. The portable recurrence
uses separate runtime strides for its source and destination pools, including
tree-parent reloads and per-token scatter. Rows themselves remain dense in
K-last order; the row index is widened before multiplying by the stride. Read-only verify
uses normal selection, including fallback kernels for
unsupported WY geometry. It may read the reserved null page for padding, but
never writes it; padded outputs are ignored.

Decode and verify registrations for Triton, CuTe DSL, Gluon and FlashInfer
accept `strided_state=True` within their execution contracts. The
operator derives this trait from both state pools, and runtime capability
queries include the bound input pool's layout. Decode benchmark generators
allocate contiguous state rows and select with `strided_state=False`, matching
the operator's dispatch for those inputs. FlashInfer uses native
4D pool indexing for padded FP32 state, including final-state writeback and
per-token scatter; its BF16 MTP path also preserves padded pool strides.
The CuTe DSL WY leaf remains output-only, and FlashInfer MTP still writes
within its input pool rather than accepting a separate output pool.
Far-page GPU tests cover BF16/FP32 MTP reads, writeback, per-token scatter,
tree verification and direct chain verification beyond 2^31 elements. They
compare outputs and live states with dense pools and preserve guard regions
around every state row without traversing the large gaps.

The leaf reads the committed state once per value tile, forms the small WY
output transform and computes every token's output without writing the state
pool or materializing node states. An optional payload receives exact raw
`[k | v | a | b]` rows for the replay commit. State-writing options
are rejected. Q/K/V and gates may be strided; state-pool rows may have padding.

Products use native `mma.sync.m16n8k8` with FP32 accumulation. FP32 operands
round to TF32; expanded BF16/FP16 state values already fit TF32 exactly and
preserve their bits. Normalization uses native FP32 reciprocal square root,
and gates and WY coefficients stay FP32. For four tokens, backward query propagation
produces the same initial-state coefficient
and value weights without forming Gram matrices or running a triangular solve.
Tests compare against an independent FP64 token recurrence at atol=1e-4,
rtol=2^-7, including strong path gates and unit-scale states. This leaf makes
no bitwise-numerics claim.

Token bounds are bucketed to 4/8/16; MMA reductions use at least eight elements.
Short windows transpose the products to put values along the 16-row MMA axis.
Their Q/K/V workspaces store eight token rows. Eight-token windows form the
two 8-by-8 Gram matrices together as `[K; Q] @ K.T` in one warp, while two
other warps compute segment decays. Their coefficient workspaces contain only
the eight useful rows; larger windows retain 16-row workspaces.
Value tiles use 64 or 128 columns according to window length, state dtype and
the coarse number of request/head pairs. Eight-token windows with at most 64
request/head pairs interleave two FP32 accumulators within each 128-element
TF32 reduction. Other shapes retain one accumulator. This bounded choice is
part of the compilation key; batch and token counts themselves are runtime.
Actual batch size, token count, strides and scale remain runtime arguments.
Warm each selected bucket/dtype/model geometry before CUDA Graph capture;
replays consume updated inputs, parameters, state rows and ancestor masks.
The kernel supports PDL and keeps PDL compilation variants separate.

Aligned Q/K/V tiles load through TMA into raw shared-memory buffers before
FP32 normalization and value staging. This requires unit inner strides,
16-byte-aligned base addresses and outer byte strides divisible by 16.
Other layouts retain four-element vector reads when each physical row has
unit inner stride and eight-byte alignment, with scalar reads otherwise.
Normalization and raw payload stores reuse the loaded values. Four-token
64-value tiles issue gate and parameter reads before Q/K normalization.

Checkpoint tiles retain their source dtype and padded K-last shared layout.
Aligned pools with a 16-byte-aligned physical row stride use TMA. The transfer
box includes row padding. Intermediate chunks can reread keys within the row,
and TMA zero-fills beyond K=128. Odd pool strides and unaligned bases retain the
per-row 16-byte asynchronous or scalar copies. Negative indices zero-fill
the tile in either transport. Checkpoint completion is independent of Q/K/V
completion, so coefficient preparation overlaps the state transfer.

Eight-token buckets with V128 and FP32 state use two transfer buffers when
both Q/K/V and the checkpoint support TMA and there are more than two
request/head pairs per SM. The smaller shared-memory footprint allows more
wide FP32 CTAs to reside on an SM. Q/K/V transfers split the token bucket in
half, and checkpoint transfers split K=128 into four K32 chunks. The first
two chunks are prefetched before normalization. After every state product,
all warps finish reading the current buffer before TMA refills that buffer two
chunks ahead. The next state product and the value product overlap these
transfers. Each buffer has an independent completion barrier whose phase
changes on reuse. Output fragments
stay in registers across the four chunks, so no checkpoint chunk is reread
for a second value fragment. Q/K/V storage stays the same size, while the
checkpoint buffers together hold roughly half the original full-K tile.
Stage count and K chunk size are bounded compilation choices, warmed for every
transport. Request lengths, offsets and tensor strides remain runtime values.

In sixteen-token buckets TMA copies each Q/K/V tile in one transfer. The
output MMA reads the padded V tile directly from shared memory in its input
dtype, eliminating the separate FP32 copy. With aligned state and projection
tiles, V128 handles an entire value head per CTA once the batch has at least one
request/head pair per SM. A wide FP32 tile reads all 128 keys at up to two
pairs per SM. Beyond that threshold it streams two K64 chunks through one
buffer to improve SM residency. After the first state product, the value
product overlaps the second state load. The CTA synchronizes before the
buffer is reused, and each reader waits on the TMA completion barrier.
Launches with less shared memory use V64 for FP32 state.

BF16 four-token windows with 256–1024 request/head pairs stream the checkpoint
through one shared buffer in two 64-key stages. This reduces shared-memory
use without shrinking the 128-value output tile. The second transfer overlaps
the value product, and the second state product continues the first stage's
accumulator. A CTA barrier protects buffer reuse, and each transfer has its
own completion phase. TMA row padding rereads eight keys in the first stage
and zero-fills beyond the final stage; other tiers stage all 128 keys at once.

Warmup compiles all four combinations of Q/K/V and checkpoint transport.
Graph capture can therefore refresh to a different supported alignment or
stride without compiling inside capture. Descriptor extents and strides stay
runtime values; the transport choices are bounded compilation variants.
Host descriptor construction and warmup are outside the GPU kernel timing.

TF32 products share one accumulation loop for both one- and two-accumulator
variants, preserving their reduction order. Four-token windows allocate only
the backward-propagation workspace; larger windows initialize the Gram tiles
directly through MMA.

Performance validation on SM103 compares the output-only leaf with the
chunked Triton chain leaf for Qwen3.8-Flash-Next TP1 (H/HV=16/48) and
Qwen3.8-27B TP4 (H/HV=4/12), with BF16 inputs/state, B=1–512 and T=3/4/8.
The 64 conditions cover warm/cold state pools and PDL on/off. CUDA Graph
measurements exclude host descriptor construction, convolution and replay
commit; they measure the leaf rather than end-to-end model latency.

## FlashInfer PDL adapters

The FlashInfer adapter retains the upstream launch geometry and runtime ABI,
while wrapping device bodies with PDL synchronization. Adapted functions and
in-memory compilation caches live in private namespaces.

Shared CuTe adaptation lives in `thirdparty/flashinfer/gdn_pdl.py`; vendor
adapters do not import the op registration package. This keeps direct adapter
imports independent of the registry's initialization order.

Because the adapters inline upstream device bodies, they accept only the audited
FlashInfer sources: `thirdparty/flashinfer/gdn_compat.py` pins the SHA-256 of
each module they adapt or copy a function from (`source_error`), and a PDL
adapter raises on any other source or a module without a pin.
On SM107 the Rubin prefill and decode fall back to the portable kernels when
their own pins do not match, with one warning naming the reason.

The MTP registration declares K=V=128, the geometry supported by both its BF16
and FP32 state paths. Other value widths use portable verification. Direct
BF16-state calls outside that geometry are rejected before the FP32-only
adapter. Runtime tests cover non-square states, padding and accepted-prefix
commit; WY tests cover 4/8/16-token wide value tiles with BF16 and FP16 state.

Decode and prefill explicitly select FlashInfer's CuTe backend. FlashInfer
0.7.0's automatic backend selection can use Cake GDN for supported shapes,
which bypasses the PDL-wrapped device bodies. Regression tests cover both
power-of-two and other head groupings and reject calls into that alternate path.

FlashInfer 0.7.0 also persists CuTe DSL kernels to disk. PDL artifacts use a
separate `tokenspeed_pdl_` module namespace so an ordinary kernel can't satisfy
a PDL cache lookup, or vice versa. Cache invalidation includes all upstream
source files plus the local PDL and GDN adapter sources. Installed upstream kernel functions and shared compilation caches remain
untouched. Reapplying the API decorator registers the private entry point with
FlashInfer's normal trace metadata.

GPU regression tests cover persistent cache hits after clearing the in-memory
cache, invalidation after source changes, and both launch orders. Runtime GDN
tests additionally check CUDA Graph dependency edges and exact replay results
for decode, MTP, BF16 state, and prefill.

## Rubin FlashInfer

The audited FlashInfer Python/cubin release for these adapters is `0.7.8`.
Registrations live in `flashinfer.py`; the explicit `flashinfer_rubin` decode
solution requires the audited release.

The Rubin adapters check the release version, API parameters, and SHA256 of
the upstream sources before registration. Source checks cover the decode CTA
mapping used by the padding guard and the prefill dispatch/decorator contract.
Missing or modified sources leave the portable kernels available; a direct
adapter call reports the compatibility error. Updating the accepted sources
requires reviewing these contracts and repeating GPU validation.

SM107 prefill uses FlashInfer's Rubin chunked implementation when it is
installed. The K-last state, device sequence bounds, and in-forward
checkpoint contracts are unchanged. The PDL adapter wraps the upstream
variant table and reapplies the public API decorator, retaining logging, tensor
dumps, trace generation and the input validation inside the API body.

On SM107, dense FP32 scans that return a final state and write
caller-supplied checkpoints use identity read and write indices when the
state fits in one eighth of V's bytes. The comparison includes graph padding.
This selects FlashInfer's checkpoint cursor without changing row order or
checkpoint layout. The final state starts as a copy of the restored input
because indexed writes skip empty rows. Startup warms both reachable variants
on one scratch chunk, even when the largest captured graph is too small.

For BF16 V and 128-wide keys the budget is 2,048 tokens per physical row.
On SM107 (16 query heads, 48 value heads, interval 256) paired scan timings
including index creation and the copy saved 10–14, 23–31 and 49–64 µs per
layer at 1,024, 2,048 and 4,096 tokens per row. These are median savings
across one and four rows, eager and graph replay, with PDL on and off.
Including output normalization and stores in a four-row eager run, the
1,024-token saving (5 µs) was below repeat variation (15 µs), while 2,048
saved 24 µs. Other architectures keep dense addressing pending measurements.

`flashinfer_rubin_gdn_decode_step` (`flashinfer_rubin`) calls the installed
PR6604 T=1 kernel for BF16 input/state and K=V=128. It reads aligned projection
and page-strided state views directly. Unaligned input views are copied to
meet the upstream DLPack boundary's 32-byte base alignment. The upstream kernel
redirects negative indices to row 0; TokenSpeed must preserve that null state, so a uniform CTA
guard skips negative read or write rows before entering the upstream body.
PDL waits precede those index reads and every CTA signals, including padding.
Masked and PDL variants have independent memory and disk compilation caches.
No upstream kernel source or separate state pool is copied into TokenSpeed.

Automatic decode and state-writing verify selection includes the bound state
dtype. The generic FlashInfer BF16 path is excluded there because its padding
writes the null page; the masked Rubin decode and portable verify retain the
ordinary cache arena. Read-only verifies may still select the generic BF16
path, which only reads the null page for padding (see the padding policy
described earlier). Explicit legacy `solution="flashinfer"` calls retain their
documented padding semantics; other named solutions still validate the supplied state
dtype for state-writing calls.
Missing Rubin APIs leave the portable implementations
available. The unmerged Rubin MTP implementation and uGPU-localized allocations
are not part of this adapter.

To compare the paths in the same environment, use the normal registry overrides:
`TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_GDN_CHUNK_PREFILL=triton_gdn_chunk_prefill`
and `TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_GDN_DECODE_STEP=triton_gdn_decode_step`
select the portable baseline. Choose `flashinfer_gdn_chunk_prefill` and
`flashinfer_rubin_gdn_decode_step` respectively to force the Rubin pair.

The decode and MTP benchmark generators require an explicit `state_dtype`
(`float32` or `bfloat16`) alongside the BF16 input `dtype`. The selected state
dtype is used for dispatch, pool allocation, and the recorded parameters; use
the same value for both sides of a comparison. Rubin T=1 decode requires
`state_dtype="bfloat16"`; requesting FP32 with `solution="flashinfer_rubin"`
is rejected as not applicable during preparation. Prefill benchmarks retain
their FP32 state contract.

Prefill implementations have different intermediate rounding. Both normalize
Q/K through the same FP32 reduction and round them to their input dtype before
the scan. Triton applies the output scale after the intra-chunk product;
FlashInfer scales the QK scores before storing their low-precision intermediate.
Even a single token with zero initial state can therefore differ bitwise.
Compare full outputs and recurrent states against an independent recurrence;
matching one implementation is not a substitute for that check. Kernel-level
tolerances do not establish equivalent generated sequences or model quality.

## Chain verification

A ReplaySSM chain verify reads the committed state and writes none. The runtime
always calls `gdn_decode_mtp`, passing `tree_ancestors=None` for a chain and the
actual ancestor masks for a tree. `select_kernel` ranks CuTe WY, Triton's
chunked-chain candidate and the general MTP kernels under that one contract.
Explicit `solution` and `override` requests use the same selection.

The `chunked_chain` trait describes the Triton candidate's supported input:
an output-only 2–16-token Blackwell chain, BF16 state, equal power-of-two head
dimensions from 64, contiguous heads and request-major rows. Packed projection
views satisfy that layout; arbitrary inner strides do not. A replay payload
destination excludes this candidate. CuTe WY has higher priority for its
supported 128-by-128 geometry; unsupported inputs retain normal fallback.
State-writing and tree verifies never select the chain candidate.

The general Triton fallback may use its tree computation with a cached
one-path mask for 13–16-token chains with at least 24 states. This policy and
the constant masks belong to the kernel package. The direct `gdn_chain_verify`
API remains available for callers explicitly requesting its chain contract.

On gfx950, the tree-chunked kernel takes a BF16 state, with BF16 q and k, as raw
MMA operands: q, k and the state rows enter the four Gram and state products
unconverted with fp32 accumulation, and the l2norm and scale factors multiply
the fp32 products. The whole K row loads in one chunk, with one wave per
64-wide value tile (32-wide while the programs do not fill the CUs). FP32 and
FP16 states, the retained-history verify and other platforms, other AMD
architectures included, keep the IEEE fp32 products.

The chain form computes a request's whole window from the committed state in
one program per (value tile, request, value head), without materializing a
state: the chain case of the tree-chunked kernel. With
`D[t, s] = exp(g_{s+1} + ... + g_t)`, the updates solve
`(I + b D_strict k k^T) U = b (v - exp(G) k h0)` and row t's output is
`exp(G_t) q_t h0 + sum_{s<=t} D[t, s] (q_t . k_s) U_s`. Its rows come in a
power-of-two bucket of the chain's length (at least 4); the products with the
state and the key/query Gram matrices run on tensor cores in the state dtype,
with the normalized key's rounding residual folded back in; the window algebra
stays fp32 (dot products for 8 or more rows, explicit outer products below 8 rows) and
decays sum each segment's gates directly. Outputs round differently from the step kernels; the
pool is never written. The row count and the gates' layout (alignment, row
stride) are not specialized, and the launch (value tile, key splits, warps,
pipeline stages) follows three measured tiers of request-heads per row bucket
(`_CHAIN_VERIFY_LAUNCH_TIERS`), so the kernel compiles once per bucket and
tier. During the normal startup forward under
`ops.tuning.kernel_warmup(enabled=True)`, the selected implementation compiles
its reachable variants. CuTe prepares its launch buckets and transports;
Triton uses JIT warmup for its launch tiers with the actual operand types,
alignments and strides. The general fallback prepares both step and tree forms
when a chain can cross their batch-size threshold, including when startup warms
only the largest batch. These additional variants are compiled without
launching on caller buffers. Runtime workspace allocation performs no
kernel-specific warmup, and serving calls reuse the prepared kernels.
Tests cover automatic selection, explicit overrides, exact accepted-prefix
commit under graph replay and no compilation at serving batch sizes.

## Variable prefill lengths

The Triton L2-normalization fallback uses a runtime token count. The launch
grid and masked block pointers cover the exact rows, while head width and tile
size stay compile-time parameters. Consecutive turns therefore reuse
one compiled kernel across different token counts instead of compiling a new
variant for each length. Tests compare irregular lengths around the usual
prefill graph buckets against an independent PyTorch result.

Compilation guards warm these kernels, then sweep token counts (and PLE
request counts) without allowing new Triton specializations. PLE covers
transitions between single-request, uniform multi-request, and ragged indexing
within one compiled kernel. Those selections use runtime values so startup
warmup also covers batch layouts first seen during serving.

The Triton chunked scan caches its chunk plans (and GDP's sub-step offsets)
by the identity of the `cu_seqlens` tensor, so every layer of a forward shares
them. A caller that rewrites a `cu_seqlens` tensor in place for a new forward
must call `clear_chunk_plan_cache()` (`gdn/triton.py`) first;
`MambaAttnBackend` does so whenever it plans a forward, and its
`release_forward_caches` drops the plans before memory release.

## Accepted-prefix replay

`triton_gdn_replay_commit` commits accepted prefixes for all layers in one
portable Gluon launch. Each CTA owns a layer, request, value head, and V tile.
Keys and gates are prepared in fixed chunks, with K/V staged in shared memory.

State updates stay in FP32 until the final write, and rejected tokens are
masked during loading. Aligned state accesses are vectorized, with fallbacks
for unaligned rows and arbitrary row strides. Batch size, window length, and
payload layer stride remain runtime scalars, so serving shape changes reuse
the compiled kernel.

On NVIDIA, a pipelined variant takes over for BF16 payloads and states with
K = 128, V divisible by 64, and at most 8 tokens per window, when the caller
reports 16-byte aligned pool rows (`rows_aligned`, known from its host-side
pool tables) and the payload is 16-byte aligned too. One CTA per layer,
request, and key head streams its value heads' state tiles through a
two-stage cp.async shared-memory ring, loading the next tile while the
current one replays. It keeps the per-tile arithmetic, so results match the
per-tile kernel bitwise.

## Deferred accepted-prefix replay

On supported NVIDIA BF16 K128/V128 four-token chains, the next verify
can replay the previous accepted prefix while it reads the recurrent
state. The kernel writes the accepted state as BF16 and uses its FP32
value for the current outputs. This can differ from rounding the state
before a separate WY call.

Pass `pending_replay` explicitly to `gdn_decode_mtp`. The descriptor
references two batch payload banks, their accepted counts and page
indices, and the previous row for each live request. Pass `None` to
read committed state. The selected kernel must support the descriptor.
For rows that leave the batch, pass the device request mask to
`gdn_replay_commit`. Masked replay compacts selected rows before
reading their state.

A scheduler-requested exit looks up the requested slot records directly.
It verifies ownership before selecting the bank rows to write back or
invalidating replay for a discarded request. The replay kernels use the
selected row counts on device, so an empty selection does no State I/O.

The banked WY kernel uses V32 tiles. It splits the tiles across CTAs for
small batches and streams them through three shared-memory stages per CTA
for larger batches. It waits for a TMA writeback to read its shared source
before reusing that stage. The terminal writebacks can overlap and complete
before the CTA exits. The rolling path can fetch adjacent Q and K views
from the same allocation with one TMA copy. For aligned checkpoint pages
whose pitch fits a signed TMA tile coordinate, one two-dimensional map
serves all pages and value heads. The ordinary tensor map handles other
page pitches. With a prepared prefix and one resident wave, each replay
warp keeps its four packed key fragments in registers across the value tiles.

The banked chain convolution waits for the previous payload and state
snapshot before releasing its successor. WY uses a completion dependency
on that convolution, including for eager warmup and multi-wave graphs.
Other pending callers retain PDL when enabled. Startup warms the small-batch,
unpacked and packed layouts. A prepared prefix also warms the packed layout
that retains replay keys across value tiles.
Batch sizes, page strides, accepted lengths and bank indices are runtime
values. State rows are dense K-last and 16-byte aligned, with room for
padding between rows.
The launcher also accepts strided Q/K/V inputs through a variant with
scalar input loads and the same replay-before-verify contract.

The verify warp projects each checkpoint tile against the accepted keys,
current keys and current queries. Power-of-two scaling keeps the packed
operands in BF16. The gate warp supplies the decay factors while the verify
warp projects the checkpoint. The producer uses those factors and the packed
keys to form the forward Gram. Warp shuffles arrange the projected columns
in registers for the FP32 causal solve. The verify warp reads the current V
operands into registers before handing the tile to replay. The replay warps
can then update the checkpoint during the current-token solve. They weight
each accepted correction by the corresponding key gain and suffix decay,
then split it into BF16 high and residual terms. A K8 MMA accumulates both
terms in FP32 against the same packed keys used for verification.

`benchmarks/nvidia/bench_gdn_deferred.py` measures a continuous sequence
at the layer count and dimensions read from a checkpoint config. It
includes pending metadata and conv commit. The serving benchmark
`benchmarks/nvidia/bench_gdn_deferred_serving.py` measures native
streaming requests after running requests, queued requests and active
KV pages from warmup drain. Pass the engine's metrics endpoint through
`--metrics-url` and use identical prefill capture settings for both runs.

See the [runtime contract](../../../../../../docs/design/unified_path.md#deferred-gdn-accepted-state)
for state ownership and the boundaries that require materialization.

### History across verify rounds

`GdnRetainedReplay` gives the chain verify a layer's FP32 record arena.
Each record stores a normalized key per key head and a correction and log
decay per value head. Replay scales the base by all accepted decays and
adds each saved outer product weighted by the decays after it. Verify
applies these updates to the current query and key products, then the WY
solve writes the next candidates into the same arena. The caller reserves
a full window and publishes the accepted count after every layer completes.
A negative checkpoint index marks a padded row with zero verify output.
Only live rows write candidate records.

On the Blackwell chain kernel, the first 16 history records share the
normalized Q/K blocks read for the checkpoint products. Subsequent tiles
continue in order from those corrected products. The compiler omits the
remaining-tile loop for arenas of at most 16 records. The live record count
is a device input, so batches with different history lengths within an arena
use the same compiled kernel and CUDA graph.

For FP32 checkpoints, the Blackwell retained chain uses the four-row solve
for two to four tokens with dense rows and equal power-of-two head dimensions
from 64. Splitting each normalization scale into a power of two and an FP32
gain keeps the scaled 16-bit Q/K significands exact in TF32. Only the FP32
checkpoint and history keys need a residual term for these projections.
The history correction uses residuals for both operands. All products
accumulate in FP32. Other FP32 shapes use the general chunked verify.

For Blackwell BF16 and FP32 checkpoints with `K = V = 128`, `2 <= T <= 8`,
history capacity at most 32, dense chain rows, 16-byte-aligned state rows, and
8-byte-aligned Q/K rows, `cute_dsl_gdn_decode_mtp_retained` handles the
retained verify path through the registry. Compile-time static buckets
`max_tokens in {4, 8}` (`T <= 4` vs `5 <= T <= 8`) and `max_hist in {16, 32}`
(`cap <= 16` vs `17 <= cap <= 32`) specialize the MMA column groups, shared
memory buffers, history tile count, and causal WY solve without specializing on
runtime `T` or `length`. Both state dtypes prefetch Q/K in parallel with
request metadata and stream `BV = 128` checkpoint slabs through a 32–64 KiB
shared-memory TMA slab ring (`<= 44 KiB` total shared memory for the `bk = 32`
tiers, zero local spills) so occupancy is not capped by a monolithic 64 KiB
FP32 tile:
- For BF16 checkpoints, up to six CTAs/SM of work (`B * HV <= 6 * sm_count`
  for `max_tokens = 4, max_hist = 16`, or `5 * sm_count` for larger static buckets)
  uses `heads_per_cta = 1` with four 8 KiB `K = 32` (`K_SW64`) stages; larger
  batches use `heads_per_cta = HV // H` with a two-stage 16 KiB `K = 64`
  (`K_SW128`) ring that overlaps the next value head's checkpoint TMA with the
  current head's remaining products and WY solve while reusing normalized Q/K,
  Gram, and split-K prior-key projections.
- For FP32 checkpoints, up to three CTAs/SM of work (`B * HV <= 3 * sm_count`)
  uses `heads_per_cta = 1` with two 32 KiB `K = 64` stages; between three and
  five CTAs/SM (`B * HV <= 5 * sm_count`) uses `heads_per_cta = 1` with the
  two-stage 16 KiB `K = 32` (`K_SW128`) ring at five resident CTAs/SM; larger
  batches use `heads_per_cta = HV // H` on the same 16 KiB `K = 32` TF32×2
  ring (vs three CTAs/SM for a 64 KiB full-head tile). On SM107 every FP32
  batch uses the `K = 64` tier: the FP32 `K = 32` ring returns wrong products
  there for the first two slabs of a head.
Startup warmup compiles every reachable launch tier for the active `(max_tokens, max_hist)`
bucket so serving batch or runtime token/history changes within the bucket
trigger no recompilation. Other head dimensions, capacities above 32, and
non-dense/unaligned layouts fall back to the portable Triton chain kernel
(`triton_gdn_decode_mtp_retained`).

Power-of-two scales fold exponent scaling into packed BF16 query and key rows
while keeping the remaining gains and the direct causal WY solve in FP32. Both
CuTe DSL kernels project retained keys per 16-record tile with separate high
and residual products (BF16×2 for BF16 checkpoints, TF32×2 for FP32 checkpoints)
before applying weighted corrections in eight-record chunks with compensated
contractions and FP32 accumulation. On the portable Triton BF16 chain kernel,
histories with up to four live records apply weighted corrections directly in
FP32, while multi-tile BF16 histories use the general causal solve.

`gdn_retained_commit` uses the same replay arithmetic when the runtime
folds a prefix. It writes the final state directly to the selected destination
pages, rounding to the pool dtype. The same operation copies a dense base
on a page move with no records to fold.
Each CTA works on one layer and reuses its state address and stride. When
the history capacity fits in one tile, each CTA prepares the rank-one
updates before loading the dense checkpoint and folds them without a
history loop.
The NVIDIA BF16 dot path uses a wider value tile in this case.

A retained round updates the dense state when the next window would
overflow the arena, a page moves or a request ends. `triton_gdn_retained_round`
runs a two-stage compact work-stealing launch instead of a sparse
`(batch, layers, splits)` grid:

1. `gdn_retained_round_select_kernel` updates per-row prepared metadata (or
   `slot_state` on `ACCEPT=True`) and compacts only rows requiring a dense
   fold (`overflow | (source != dest)` on prepare; ended requests on commit)
   into either caller-provided `round_scratch`/`round_count` buffers or the
   shared Triton workspace. The optional device count `actual_bs_dev` masks
   both stages to the live prefix. Prepare can copy `source_slots` into
   `slots` in the same launch, clearing padded slots, lengths and heads.
   Set `mask_zero_counts=True` to skip publication for nonpositive acceptance
   counts regardless of how the live batch size is supplied. Legacy callers
   retain the minimum of one token per live row.
2. For single-tile FP32 prepares (`capacity <= 16`, `K <= 128`),
   `gdn_retained_round_head_fold_kernel` distributes `(selected_row, layer,
   value_head)` work evenly across all SMs (`num_warps=4` on NVIDIA), loads
   normalized keys and decay weights once per value head, and streams `BV = 16`
   state strips with `evict_first` (eliminating per-CTA serial tile loops and
   cross-rank wave quantization skew). Other shapes, dtypes, capacities, and
   `ACCEPT=True` commits with conv-tap writeback use
   `gdn_retained_round_compact_tile_kernel` over the same compacted row list
   (with a small `2 * sm_count` grid on `ACCEPT=True` so empty-exit launches
   complete quickly). When supported, all three stages chain via Programmatic
   Dependent Launch (PDL), and prepare callers may pass `fold_stream`,
   `fold_ready_event`, and `fold_done_event` to overlap the dense fold with
   independent full-attention, draft, and input preparation on the main stream.

Retained verify convolution shares the pre-convolution ring update with
KDA. GDN seeds an empty execution slot from the dense input page, then
writes candidate inputs to the ring. Acceptance advances the head by the
committed prefix length. State writeback copies the accepted ring's trailing
taps to the destination convolution page.

#### Publishing FlashInfer FP16 retained history

Both FlashInfer modes keep K/U/G history and cursors per execution slot.
`flashinfer` indexes the FP16 base by slot. `flashinfer_paged` addresses it
by physical page. For one State group with indices that fit in 31 bits,
the row buffer holds the page in the low bits and the slot above it.
Padding uses -1. Otherwise the unused row-order operand carries page IDs
and TMA coordinates shift by `page - slot`.

`prepare_fp16_history` seeds a fresh slot from BF16 or zeros and copies
a moving FP16 base unchanged. `publish_fp16_history` folds accepted entries
with FlashInfer's FP16 rounding and writes BF16 directly to the destination.
Each strip has one writer so the source and destination can be the same page.

`verify_fp16_history` compiles the installed FlashInfer Rubin kernel for
the Q/K/V token pitches of the convolution and the dynamic strides of the
projection gates. The batch and pool lengths stay dynamic. FlashInfer derives
the value heads per CTA from the batch size, so the first launch compiles
every such tier and later batch sizes select among them. It writes directly
into a caller-owned output, so sequential layers reuse the buffer after
their consumers finish. The adapter uses round-to-nearest and the
nonpersistent, single-device launch.
