# KDA kernels

Each physical checkpoint holds only a dense recurrent base. Each record slot
(keyed by execution slot in `1..max_bs`, with row `0` null and `max_bs + 1`
padding) holds every layer's FP32 correction U, normalized K and multiplicative
decay records plus one shared INT32 accepted count since the dense base. The
logical endpoint is the base followed by
`S = S * decay + outer(U, K)` in record order. The base follows
`--mamba-ssm-dtype` (FP32 or BF16). Accumulation and history remain FP32.
Materialization casts the result to the dense base dtype.

Each slot also keeps a per-layer pre-convolution ring (`KdaQkvRing`) of
`R = T + 3` raw QKV rows in `conv_state.dtype` with disjoint row/slot strides,
paired with an INT32 `[slots, 2]` retained slot state `(count, qkv_ring_state)` where
`qkv_ring_state == 0` means unseeded and `> 0` stores `head + 1`. Seeding fills
rows `0..2` from the source page's taps (`head = 3`); verify reads `(head - 3 +
i) mod R` and writes candidate `t` to `(head + t) mod R` without overlap.
Ongoing decode rounds never write page `conv_state`; the last 3 ring rows are
materialized into the live page only on request end, retraction fold, or
prefill continuation.

## CuTe prefill (`cutedsl_kda`)

On SM100, SM103 and SM107, the backend selects FlashInfer's ordinary or
persistent CuTe KDA scan, reading token-strided Q/K/V directly from
convolution output. Persistent prefill admits
BF16 gates, head counts divisible by eight and gate bounds in `[-5, 0)`, and is
selected when `2 * requests * heads > SM count`; smaller workloads retain the
ordinary decomposed scan. FP32 initial and final states are
separate; the runtime retains its LCM gather/writeback and checkpoint policy.
Live device boundaries build the scan plan (`build_kda_prefill_plan`) for
both eager execution and capacity-based CUDA graphs. Layers that scan the same
batch share one plan, each launch reading its own `plan_layer` handoff-flag
row; `refresh_kda_prefill_plan` rebuilds a retained plan in place before a
replay, and a call without a plan builds its own. Inputs beyond the live total
follow the runtime's zero-padding contract: native scans may load a full tile
at the tail. Persistent planning distributes 32-token chunks over resident
workers, with at most one exact FP32 handoff per request/head chain. Scratch
belongs to the plan, each invocation or its graph pool; only compiled code is
cached. The FlashInfer adapter owns the pinned native launch ABI, avoiding the
public wrapper's in-place state updates and persistent GPU scratch.

### Segment scan

The decomposed chain walks each sequence's 16-token chunks serially with one
CTA per head and value half, so a lone long prefill fills few SMs.
`cutedsl_kda_nvidia_segment_paged_prefill` ranks above it and splits a batch
when one such wave has room for at least three more scans than the unsplit
batch runs, one scan per sequence or segment walk (`kda_segment_slots`), and the
token extent is at least 2048. The plan refresh
splits the longest sequences at 128-token multiples into segments of at least
512 tokens, only where that shortens the longest segment. Exact-length calls
mirror that rule on their host boundaries (`kda_segment_scan_splits`) and run
exactly the serial chain's kernels when nothing would split; a capacity shape
replays other lengths, so it decides from its shape alone, and a replay that
does not split pays three small extra launches.

One chain launch scans every first segment from its real state and every later
segment twice: from zero state with the real values (`Psi`, outputs `O_z`) and
from identity state with zero values (the transition `Phi`, outputs `O_i`);
identity scans sit at rows past the value tensor's extent, which TMA reads as
zeros, and write their outputs past it in a twice-as-tall output buffer. Their
initial states are built on a side stream beside the prep kernel. One finish
launch chains <i>S</i><sub><i>j</i>+1</sub> = <i>S</i><sub><i>j</i></sub>
<i>Φ</i><sub><i>j</i></sub> + <i>Ψ</i><sub><i>j</i></sub> in TF32 and adds
<i>O</i><sub><i>i</i></sub> <i>S</i><sub><i>j</i></sub><sup>T</sup> (with
<i>S</i><sub><i>j</i></sub> in BF16, as the chain rounds S for its outputs) to
<i>O</i><sub><i>z</i></sub>. Its CTAs take work by
arrival ticket, so combine items are claimed before the fixup tiles that wait
on them whatever order CTAs start in; a fixup waits only for its own segment's
state, and a wait past two seconds traps. The ticket and ready counts live in
per-call scratch that the chain-input kernel zeroes, so replays need no host
reset. Summation order differs from the serial chain, so outputs and states
are close to it but not bitwise.

## Verify and publication

`KdaRetainedRecords` supplies the layer's pre-convolution ring, the retained
history, and packed request boundaries. For each batch row,
`live_state_indices` selects the private physical page and `record_slots`
selects the record storage, the ring rows and the count (`history.length`, the
count column of `retained_slot_state`). Record slot zero is
valid. Shared source pages hold dense checkpoints; the slot of a request
starting from one holds no accepted records. Each live destination may alias
only its own source.

All verify producers (CuTe fused step/window, Triton split conv, AMD Gluon)
read 3 taps from `(head - 3 + i) mod R` and store candidate `t` to `(head + t)
mod R` using the prepare-snapshotted `KdaQkvRing.heads` and compile-time
`R`. Padding rows (invalid source/live page or non-resident slot) read zero
history and never write any ring row (the window kernel redirects padding tap
loads to immutable conv weights and discards them to avoid predication
overhead). Split verify runs the conv producer with the ring, then calls verify
with `qkv_ring=None`.

With a verify window T and a history capacity C, a count H is fitting when
`0 <= H <= C - T`, overflowing when `C - T < H <= C` and invalid when `H < 0`
or `H > C`. Verify applies `eff` records to the live base: H when fitting, or
0 when overflowing (the prepare, below, folded its records into the live
base) or invalid. Each verify kernel derives `eff` itself, with one scalar select on its
compile-time capacity and window. It writes candidate U/K/decay into the
record slot after `eff` records and never changes the base or the count.
Rejected candidate suffixes need no clearing.

Commit is a single launch over the refreshed `[groups, batch]` page bank and
UINT64 `[layers, 13]` descriptors (ring/conv pointers, page count, ring/conv
strides, v-major recurrent pointer/strides, ring slot stride). Reading `(eff,
head)` from the shared read-only `prepared_round_state` snapshot (`[requests, 2]`):
the leading publisher programs (`cdiv(batch, 128)` on the CuTe DSL fast path;
`cdiv(batch, 256)` on the Triton and Gluon fallbacks) publish each carried slot's
`(eff + take, next_head + 1)` (or `(0, 0)` when `request_stopped[request_slot]`
is set), while the remaining end-processing programs run independently with no
cross-CTA wait, visiting only ended rows to fold records and copy the last 3
accepted ring rows into the live page's `conv_state`. Continuing requests write
no cache pages; uncarried rows stay untouched. On SM100, SM103, and SM107 with
`cutlass` and `quack` installed, `head_dim == 128`, `history_capacity <= 32`,
launch grids within CUDA limits, and records with unit last-dimension stride
plus 16-byte aligned base addresses and outer strides (including outer-strided
views that meet alignment), `resolve_kda_batched_retained_commit` dispatches to
a single-launch CuTe DSL fast path (`_cute_dsl/retained_fold.py`) using
`cdiv(batch, 128)` publisher CTAs plus `layers x heads` four-warp end CTAs
(compiled with `min_blocks_per_mp` launch-bounds hint 6 for
`history_capacity <= 16` and 4 for `17..32`). Each end CTA scans 128-row chunks
using a hardware CTA OR reduction (`bar.red.or`) to skip chunks with no ended
requests without stopping later chunk scans, collects per-warp ballots only for
non-empty chunks, stages `(u, k, d)` once per valid ended row and head in shared
memory, and folds ended rows in record order with per-thread 4x4 register
subtiles and explicit FP32 FMAs, casting to the state dtype only on the final
store. Other NVIDIA geometries, unaligned or
non-unit-last-stride records, and unsupported architectures fall back to the
Triton kernel (`layers x min(heads, 16)` end programs backed by the shared 2D
tiled helper `retained_fold_state_tile`, also accumulating in FP32 in record
order before the final cast); AMD uses its Gluon commit kernel with
`layers x min(heads, 16)` end programs.

## NVIDIA verification

The registry keeps the same split, one-token and multi-token producer choices:

| Kernel | Selection |
| --- | --- |
| `vllm_triton_kda_recoverssm_verify` | FP16/BF16 activations and generic head geometry |
| `cute_dsl_kda_recoverssm_verify` | SM100/103/107, BF16 activations, key dimensions aligned to 32 and at most 128, value dimensions aligned to 32, windows up to 16 |
| `cute_dsl_kda_fused_paged_verify_step` | SM100/103/107, BF16, 128-wide heads/gate rank, one-token windows |
| `cute_dsl_kda_fused_paged_verify_window` | The same fused producers for windows 2–8 at any batch size, and windows 9–16 when `batch_size * num_heads <= 192` |

`kda_fused_paged_verify_fuses_producers` resolves the fixed window and padded
batch geometry before the caller prepares projections. Split verification uses
the shared packed-boundary convolution producer and registry-selected core.
All choices store the same persistent FP32 normalized K/decay/U representation.
The CuTe fused kernels require unit-stride physical page indices, query
boundaries and correction channels. Record slot indices may be strided. Other strides use split producers and the stride-aware retained
verify core.

The one-token fused kernel projects the accepted history onto the current
query and key. For 1–16 accepted records, it scales the query and key by
the cumulative decay before multiplying them by the dense base. It adds
each retained U vector weighted by its key's two dot products. Its CTA has
eight warps, so two share an SM: four compute the convolution; the other
four compute the gate, from weights held as packed BF16 pairs, and then
apply the accepted decay factors to the retained keys. The checkpoint and
packed history have independent bulk-copy completion barriers. Strided
history uses its tensor strides. Once the gate and convolution are ready,
four warps project the checkpoint while the other four project the retained
records. Each history warp computes both products for up to four keys. It
combines the even and odd U contributions in FP32. Empty histories use only
the checkpoint products.
Longer histories replay in record order into a private FP32 state tile.
Count publication and end materialization use the common retained commit ABI. A
request that ended in the forward has its records folded and its ring window
written into its live page by the commit so the published page is a complete
dense checkpoint.

## Retained preparation

Verify reads convolution history from the slot's pre-convolution ring and
recurrent base from the live page, writing neither pages nor counts nor ring
states. Once per verify round before forward,
`resolve_kda_batched_retained_prepare` runs one cross-layer launch that reads
the shared count H and ring state:
- `0 <= H <= C - T` (`eff = H`): copies the source dense base when `live != source`, else no-op.
- `C - T < H <= C` (`eff = 0`): folds records `[0, H)` onto the source dense base into `live`.
- `H < 0` or `H > C` (`eff = 0`): writes the source dense base into `live` with no records applied.
A request whose ring state is 0 gets ring rows 0..2 of every layer it takes
part in seeded from its source page's three convolution taps (its verify starts
at ring head 3), and the launch writes each row's `prepared_round_state` `(eff, head)`.
Records overflow and page moves leave the ring alone. Padding rows keep their
pages and rings. Under the same SM100/103/107, `cutlass`/`quack`, geometry,
grid-limit, and 16-byte-aligned unit-last-stride record eligibility rules
(including outer-strided records whose base and outer strides are 16-byte
aligned), the launch dispatches to the single-launch CuTe DSL fast path on a
`[batch, splits, layers]` grid (4 warps per CTA, compiled with
`min_blocks_per_mp` launch-bounds hint 8 for `history_capacity <= 16` and 4 for
`17..32`, reusing the occupancy-based head `splits` policy). It shares the same per-thread 4x4 register-subtile FP32
FMA fold core (accumulating in record order and casting on the final store),
performs raw-bit page moves whenever `fold_count == 0`, and skips descriptor
page-count and query-boundary reads on seeded, in-place, non-overflowing rows
(source and live page indices are still read). Other geometries, unaligned or
non-unit-last-stride records, unsupported NVIDIA architectures, and AMD use the
shared Triton kernel backed by `retained_fold_state_tile` (likewise
accumulating in FP32 in record order before casting on store), preserving
baseline rounding semantics and AMD's launch policy.

The core CuTe window solver keeps main's chunked equations, compensated gate
prefix sums, value tiles and clustered producer sharing. Tiles that split a
head project the gate on CUDA cores from `f_b` rows staged in shared memory; a
non-TMA-gate whole-head (128-row) tile projects it on BF16 tensor cores from
`f_b` fragments held in registers, which keeps non-streaming paths at two CTAs per SM. Bounded windows with
`window * abs(lower_bound) <= 48` form pairwise products through factored rows;
other windows sum intermediate gates directly so a large early gate cannot
erase later decay. Runtime counts and arena strides remain runtime values in
compiled launch interfaces. For non-`tensor_product` FP32 tiles, the window and split cores load the live
page's base tile with one bulk copy, and non-TMEM 128-row value tiles with room
for retained records start loading the accepted records with the CTA and skip
the L2 prefetch. On 64-row value tiles with packed records, the fused
window kernel instead bulk-copies each record's key, decay and its tile's U
into shared memory when the grid holds at most one CTA per SM and the CTA's
footprint with the copy region fits the device's opt-in shared memory per
block. Tiles that use neither early loads nor the bulk copy -- including 32-row
tiles, unpacked records, 64-row tiles on larger grids where the copy region
could cost a CTA per SM, and 64-row tiles whose copy region exceeds the
shared-memory limit -- prefetch the accepted records into L2 instead. Like the
one-token kernel, both cores project the history instead of replaying it:
the base rows are scaled by the records' cumulative decay, each
record's key, weighted by the later decays, becomes a row that a separate pass
multiplies by the window's decayed keys and queries while the base copy lands,
and each value channel adds its records' U weighted by those rows' products.
Requests without records skip all of it.

For whole-head FP32 checkpoints with factored rows and windows of 4 to 8
tokens, the fused window uses `tensor_product` when the factored and history
rows fit in 32 lanes. Two TF32 tcgen05 MMA chains accumulate into TMEM: the
small chain multiplies the factored and history rows by M, and the base chain
multiplies the checkpoint by the records' decay-scaled M. Key and query norms,
coefficients, the records' contribution and the solve stay FP32 on CUDA cores.
TF32 rounding of the checkpoint and M can change outputs, corrections and
committed states relative to the CUDA-core product.

The fused window requires fewer than `2^31` checkpoint pages; larger pools
use split producers.

The two chains share two `[128, 32]` FP32 staging slots. Slot 0 holds the
small rows first, then K tiles 1 and 3. Slot 1 streams K tiles 0 and 2.
For a 16-byte aligned checkpoint base and page/head strides, `0 < pages < 2^31`
and both outer strides below `2^38` FP32 elements, 4D 128B-swizzled TMA
loads the four tiles with `evict_first`. Other supported layouts use four
`cp.async` tiles in the same order. Once the small chain finishes, the history
matrix D reuses the plain B buffer. To stay within 56 KiB of shared memory
per CTA, the kernel stages Q and gate in `columns` when needed, before writing
B. The low-concurrency grid bucket with a nonzero shared-memory floor retains
`f_b` prefetching.

On Blackwell (`sm_100` / `sm_103` / `sm_107`), whole-head (128-row) BF16 states with
`window >= 4` and 16-byte aligned base addresses and page/head strides
(`stride(0) % 8 == 0`, `stride(1) % 8 == 0`) stream the checkpoint state via
4D 128B-swizzled TMA (`cp.async.bulk.tensor`) and compute
`S_0 @ (diag(d_c) M)` with 3-term BF16 residual `tcgen05.mma` (FP32
accumulation in TMEM, preserving FP32 accuracy without relaxing tolerances)
while `FusedVerifyWindow` streams `f_b` via 3D 64B-swizzled TMA into
`tcgen05.mma` interleaved with QKV convolution and passes raw gate outputs in
registers. Odd-stride 8-byte aligned BF16 states (`stride % 8 == 4`), smaller
windows (`window < 4`), and FP32 tiles outside `tensor_product` keep their
previous staging paths.

## Output norm and prefill

`kda_fused_paged_verify` accepts explicit `output_norm: KdaOutputNorm | None`.
The CuTe fused producers and supported gfx950 retained producers apply gated
RMSNorm in their epilogue using the BF16 core output and return
`[tokens, heads * head_dim]`; other retained kernels apply the same norm after
attention. A missing norm returns ordinary attention output. The norm's FP32
math and rounding order follow `rmsnorm_gated_sigmoid`.

The gfx950 whole-head retained verify kernel assigns adjacent value rows to
the same lanes. Eight lanes still share each row's key reduction.
The verifier loads four taps together from contiguous convolution banks.
For sixteen heads with a four-token window and capacity sixteen, a zero
accepted count skips both the shared-memory writes and their replay.

For four-token gfx950 retained verify with eight V splits and inline gate
projection, each program reads its own V16 panel from shared memory and
loads its four convolution taps together when the tap bank is contiguous.

At gfx950 batches of four through sixteen with a four-token window, sixteen
128-channel heads and contiguous record channels, retained preparation
folds 32 value rows at a time. It applies two records per unrolled step to
limit register use. A seeded request that keeps its page and whose history
fits writes the snapshot and skips the page and packed-token bounds checks.

GLM-5.3-Flash's KDA layer supplies its output gate, RMSNorm weight and epsilon
through this descriptor. Its output projection consumes the backend's
normalized result, including when the selected kernel applies the norm after
attention.

Prefill keeps the capacity-aware scan, native state layout, prepared CuTe plans,
and cuDNN graph paths. Each layer's retained source is gathered and
reconstructed in FP32 from the rows' counts before its scan
(`kda_materialize_retained_state` on the gathered rows, either recurrent
layout), which also writes a seeded ring's last three inputs over the taps the
gather copied into the live page before the prefill convolution reads them (an
unseeded slot's page keeps the gathered taps). Every layer reads the same
counts and ring states, so `kda_reset_retained_length` clears them once in a
launch ordered after the last KDA layer's gather; it skips padding rows (a live
page at or below 0, or at or past the pool's `page_count`) as the gather does.
The next verify reseeds the ring from the page the prefill wrote.
Final/checkpoint dense stores use the selected base dtype. Before a retraction
stores its image or anything reads the endpoint it published,
`resolve_kda_batched_retained_materialize` folds every layer's victim records
and writes any seeded ring's last three inputs into the listed page in place in
one 2D tiled launch over CSR group slices of pages and execution slots, and
`kda_reset_retained_length` then clears the slots' counts and ring states once.

Both materialization entry points run asynchronously and skip out-of-range
record counts without modifying recurrent state (while still writing a seeded
ring's last three inputs when count is 0). Counts carry no generation stamp.
Records overflow (the prepare's fold) and page moves leave the ring as it is,
so retraction, prefill continuation and a request's end in the commit are the
only points that write a page's convolution state from the ring.

Retained tests cover accepted-prefix rounds, single-launch commit (publish +
ended-row fold/conv write), ring seeding/wrap/materialization, batched
retraction and prefill gathers, out-of-range skips, graph refresh, 64-bit
offsets, FP32/BF16 base, norm fusion, and compile reuse (plus backend ring
lifecycle in `test/runtime/test_kda_preconv_ring.py`). AMD follows the same
contract via Gluon kernels and the shared prepare.

The `kda_fused_paged_verify` and `kda_retained_commit` benchmarks accept
`history_capacity` (default 16, at least `draft_token_num`).
`kda_fused_paged_verify` also accepts `history_length` (default 0, up to
`history_capacity - draft_token_num`), so the candidate window fits beside
that prefix. Each measurement uses the same accepted records.
