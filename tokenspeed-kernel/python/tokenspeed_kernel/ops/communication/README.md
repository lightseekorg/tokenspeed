# Communication kernels

## Peer buffers across nodes

Native shared-buffer collectives and fused TP projections support cross-node
NVLink fabric. Call `gather_fabric_map()` during distributed setup. Shared buffers
use CUDA IPC locally and symmetric memory across nodes; release them collectively
only after all graphs and stream consumers finish.

Online expert exchange uses one fabric row per EP rank. Each pointer
descriptor lists the source and destination of every field in a processed
expert slot. The Triton copy kernel interleaves slots across peers, masking
the final tile of each field. It needs contiguous, 8-byte aligned slot
fields whose sizes are multiples of 8 bytes. The field sizes are fixed
at startup. Changing the number of transfers only changes the launch grid.

## Row reduce-scatter and multicast rows

`triton.row_reduce_scatter` sums a set of rows of every rank's BF16 partial,
held in a Triton RS/AG state's symmetric buffer, after a barrier over the
group: each listed row adds the ranks' rows in FP32 rank order from +0.0 and
rounds once. `triton.MulticastRows` is a symmetric buffer every rank
receives: a rank stores its rows through the multicast view, a barrier waits
for every rank's stores, and the local view reads them. Together they carry
a sequence-parallel layer: reduce a rank's share of the rows (plus the few
rows every rank needs), work on that share, and store the result to every
rank. Each uses channel 0 of its own buffer's signal pad for its barrier.

## Token all-gather and reduce-scatter

The NVIDIA token all-gather multicasts into three rotating buffers. Each CTA
copies its stripe into the caller's output and resets the consumed words.
The fused Add3 gather polls each word for arrival. A plain gather can carry
any bit pattern, so it waits for all writers before reading. Both signal
progress even on ranks with no rows. The next signal acknowledges the
previous copy, so reuse needs no layer index or caller lifetime tracking.

In Kimi attention DP, the shared down projection writes directly into the
TP group's reduce-scatter buffer in both eager execution and CUDA graphs.
Routed experts communicate on a separate EP group. Eager execution and
serial graphs combine Add3 with the routed up projection. When a graph
overlaps that projection with reduce-scatter, the gather performs Add3 in
FP32 and rounds once to BF16 before multicast. With PDL, the fused gather
and reduce-scatter trigger dependents at entry. The ordinary gather
completes before consumers that preload its result.

## Plain all-reduce through FlashInfer BT

`flashinfer_all_reduce` (`allreduce_fusion.py`, SM100 and newer) runs
FlashInfer's BT ("owner reduce") protocol without norm or residual: every rank
publishes each token's row to the token's owner rank, the owner sums the ranks
in order 0..7 in fp32, rounds once to BF16, and multicasts the sum, so every
rank holds the rank-ordered fp32 fold. It uses FlashInfer's GB300 TP8 H7168
presets (the first through 256 rows, the second above), so it is offered for
8 ranks at width 7168 only.

The workspace all-reduce (`trtllm_workspace_allreduce`) arms it beside the
mnnvl workspace, at the same row capacity, and sends a plain BF16 reduction
there when its payload is at least `PLAIN_ALL_REDUCE_MIN_BYTES` (1 MiB) per
rank; smaller payloads keep the Lamport one-shot and two-shot kernels, which
sum in BF16. The `fp32_acc` fold and early-release calls (`allreduce_sconv`,
which relies on the Lamport release point) stay on Lamport too.
The route reads only terms every rank shares, so a misaligned tensor raises
rather than sending one rank down the other protocol. Measured on 2
GB300 nodes (TP8 across one NVLink domain), BF16 [rows, 7168], CUDA graph of
20 back-to-back calls / with a 256 MB L2 flush before each call, us:

| Rows | Lamport one/two-shot | BT | NVLS `ld_reduce` prototype |
| ---: | ---: | ---: | ---: |
| 8    | 5.7 / 5.7            | 6.5 / 8.4   | 11.5 / 13.6 |
| 64   | 8.4 / 9.2            | 7.9 / 9.2   | 12.7 / 14.2 |
| 128  | 10.8 / 11.8          | 10.2 / 11.3 | 14.1 / 15.9 |
| 256  | 18.4 / 19.6          | 15.4 / 15.9 | 18.0 / 20.1 |
| 512  | 32.0 / 33.8          | 25.0 / 26.0 | 29.1 / 31.5 |
| 2048 | 106.7 / 107.5        | 83.9 / 83.9 | 90.8 / 96.6 |

The in-switch reduction (`multimem.ld_reduce` into every rank's buffer after a
cross-rank barrier, results received by polling) was prototyped and lost: its
barrier and load round trips cost about 6 us before any data moves, and on this
fabric `.acc::f32` did not give one rounding (14% of sums of exactly
representable inputs differed from the rounded exact sum). FlashInfer's own
in-switch protocol (HT, with a hand-picked tuning: FlashInfer publishes no TP8
H7168 HT preset) also trails BT here, both with the RMSNorm epilogue: 32.6
against 26.4 us at 512 rows.

The workspace holds about 176 MB of symmetric memory per rank at 2048 rows
(three Lamport generations of the publish and result mailboxes) and compiles
its kernels when it is armed, before graph capture.

## Routed all-reduce with RMSNorm

`flashinfer_allreduce_fusion` (`allreduce_fusion.py`, SM100 to SM107) sums
Kimi-K3's BF16 routed latent (width 3584, top-k 16) over 4, 8 or 16 ranks,
optionally finalizing deferred expert rows first, and applies the latent
RMSNorm. `allreduce_fusion_config` routes up to 32 rows to FlashInfer LL, up
to 1024 to BT, and more to the GB300 H3584 HT presets, except on SM107, where
BT serves every M above 32 and its finalize loads four elements per thread over
128 threads with all 16 expert rows in flight (two elements, 256 threads and
one row elsewhere). Measured on 2 nodes of 4 SM107 GPUs (TP8 across two NVLink
trays), CUDA graph of 10 back-to-back calls, us, deferred / finalized input:

| Rows | HT (GB300 presets) | BT |
| ---: | ---: | ---: |
| 1025 | 45.6 / 38.1        | 24.1 / 18.5 |
| 2048 | 64.5 / 56.7        | 44.2 / 33.4 |
| 4096 | 103.8 / 97.7       | 78.7 / 60.0 |
| 8192 | 188.2 / 182.9      | 138.4 / 105.9 |

The following table shows decode-width latency in microseconds for deferred
input, measured over a CUDA graph of 40 calls that each read a scaled copy of
the previous result, with the scaling kernel's time subtracted:

| Rows | LL | BT, two elements, one row | BT, SM107 tuning |
| ---: | ---: | ---: | ---: |
| 32   | 5.6  | 6.4                       | 6.2              |
| 64   | 7.4  | 6.8                       | 6.5              |
| 128  | 10.9 | 7.8                       | 7.1              |
| 256  | 17.7 | 10.1                      | 8.8              |
| 512  | 31.2 | 15.8                      | 12.7             |
| 1024 | 57.3 | 28.6                      | 23.3             |

From 1025 rows, TP4 on one tray orders HT and BT the same way. TP16 and more
than 8192 rows are unmeasured. BT keeps three Lamport generations of a publish and a
result mailbox, about 43 KB of symmetric memory per row of capacity against
14 KB for HT: at 8192 rows the SM107 workspace holds 352 MB per rank, against
117 MB for HT plus 44 MB for BT's 1024 rows elsewhere.

## Paged-row all-gather

`cute_dsl_paged_row_all_gather` (SM100 and SM103: GB200, GB300) all-gathers
rows of a paged cache plane with the row pack fused into the transfer: each
rank reads its own rows in `fetch_slots` order and stores them straight into
every rank's receive slot, through the NVLink multicast address of one
symmetric workspace (`multicast` mode) or with one store per peer (`peer`
mode). The rows a reader addresses are byte-identical to an all-gather of the
packed rows. The KVP prefix-history reads (`PrefixHistoryGather` in the
runtime) use it in place of a copy plus an NCCL all-gather.

### Launch configuration

A state launches the same number of CTAs every window, fixed by its mode and
group size when it is built; the grid is a launch argument, outside the
compile. In `multicast` mode a GPU's stores leave at about 40 GB/s per CTA on
GB300, and each GPU receives one share from every rank, saturating near
600 GB/s. The fewest CTAs that saturate the receive side therefore depend on
the group size alone: 8 CTAs for 2 ranks, 4 for 4, and 2 for 8. A window's
rows and the row width change how much moves, and the queries alongside change
the compute it overlaps; neither changes which side limits it: over 576-byte
rows from 512 to 32768 per rank, alone and overlapping a stand-in for the
Kimi-K3 prefix loops' compute with 128 or 2048 queries, no other count
measured (2 to 8 CTAs, and 16 at 2 ranks) shortens a window's device time by
more than 3 us. Fewer CTAs leave the receive side idle (at 4 ranks and
32768 rows per rank, 2 CTAs take 227 us and 4 take 127 us); more slow the
compute a window overlaps (at 8 ranks, 32768 rows per rank and 128 queries,
8 CTAs add 89 us a window to it, 2 add 13 us). `peer` mode keeps 24 CTAs at
every group size, which was not measured per size. The counts are calibrated
on GB300; other hardware needs measuring again.

### Layout

One symmetric allocation per group: `[slot 0 | slot 1 | flags]`. A slot holds
`degree * cap_bytes`, so the capacity is a byte count. Epoch `e` writes slot
`e & 1`; rank `p`'s rows start at row `p * send_rows`, and rows
`[owned, send_rows)` of each rank are never written. The flags block holds
per-peer credit, arrival, and header words, and a CTA counter; the kernel header
in `_cute_dsl/paged_row_all_gather.py` describes the protocol.

### Setup

`create_paged_row_all_gather_state` is collective. Every vote, and the
symmetric-memory rendezvous, runs on a CPU (gloo) group over the gather ranks:
the CUDA symmetric-memory backend (the default) exchanges handles through the
group's store, so setup starts no NCCL work on the device communicators. The
caller's own verdict (`eligible`), the platform, the group size, the fabric
(from the map `gather_fabric_map` gathers, as the server's distributed
initializer does; without it the group keeps its all-gather), the kernel
module's import, allocation, mapping, and compile are all voted on, so every
rank either gets a state or `None`. The state then runs one empty window
(epoch 1), which loads the module and checks every peer's flag words through
its unicast mapping, before it is returned. A failure inside the rendezvous or
that first window is fatal rather than voted; the first window waits at most
30 s, so a rank that fails before launching it makes the others trap within
that bound instead of after `timeout_ns`.

### Caller contract

- Every rank launches the same windows in the same order, with the same
  `send_rows` and header per window. The state numbers them: epoch 1 is its
  first window, and each launch returns its epoch.
- A launch makes `state.stream` wait for the current stream's work so far, so
  the cache rows and the reads of the slot's previous epoch (`e - 2`) are
  enqueued there first. Readers wait for the event the launch returns, which
  the launch of `e + 2` records again. At most one epoch per slot is in use:
  one reader at a time, at most two windows not yet released, and one
  consumer stream.
- Launches happen in eager mode only; a launch under graph capture raises.
- The plane is `[rows, *row]` of any dtype, contiguous, `row_bytes` per row,
  from a 16-byte aligned base; it and `fetch_slots` stay allocated and
  unwritten until the window's event completes.

### Failure behavior

Every wait is bounded by `timeout_ns`. A peer that does not reach the window
in time, a credit or arrival ahead of the epoch (the ranks launched different
windows), or a header mismatch claims the pinned error record
(`state.read_error()`), prints, and traps: the group is unusable afterwards,
as after an NCCL timeout. A rank stuck outside the kernel is not detected by
the kernel itself; the peers' kernels time out instead.

### Concurrency

Do not overlap a window with kernels that need (nearly) every SM resident and
wait across ranks inside the kernel (MegaMoE, fused DP projections, or DeepEP
low-latency): each side can occupy what the other waits on. The runtime keeps
the NCCL all-gather when one of them is configured.
Cross-rank kernels whose CTAs pair up by index across ranks — NCCL, one-shot
or two-shot multimem, and Lamport all-reduces, including the staged multimem
all-reduce — run alongside: they rely on CTAs being dispatched by index, as
NCCL's ring kernels already do, not on a CUDA guarantee.

### Memory order across synchronization domains

The state's stream runs the kernel in the CUDA remote memory-synchronization
domain, as NCCL runs its kernels, while the caller's kernels run in the
default domain. "Writes and fences are tagged with the ID, and a fence will
only order writes matching the fence's domain", so the compute kernels' fences
and kernel-end flushes stop waiting for this kernel's NVLink stores; in
exchange, "ordering or synchronization between distinct domains on the same
GPU requires system-scope fencing" (CUDA Programming Guide, memory
synchronization domains). Each hand-off:

- Rows to the consumer. A writer's payload stores (`multimem.st.relaxed.sys`
  or `st.global`) precede, through the CTA barrier and the `acq_rel.sys`
  counter atomic, the last CTA's `st.release.sys` of its arrival: base
  causality order is transitive, which makes the release cumulative over
  every payload store (PTX ISA memory consistency model). Each reader's
  kernel acquires every arrival with `ld.acquire.sys` before it ends. Stores,
  fences, flags, and acquires all run inside these kernels, in the remote
  domain on every GPU, at system scope, so the rows are at system scope before
  the reader's kernel ends. The consumer is a later kernel in the default
  domain, ordered by an event; kernel end, event record, and event wait
  synchronize and preserve proxies, which orders the multicast alias of the
  rows before the consumer's unicast reads. The kernels themselves never read
  the rows.
- The consumer of epoch `e - 2` to the stores of epoch `e` into the same slot.
  The reads are done when the consumer kernel ends; an event orders that
  before this kernel's `st.release.sys` of its credit, which every peer
  acquires (`sys`) before its first store into the slot.
- Cache rows and `fetch_slots` written by the caller's kernels to this
  kernel's loads: ordered by the ready event, in the other direction.
- The credit, arrival, and header words are zeroed at setup (ordered by a
  stream synchronize and the allocation vote) and afterwards accessed only by
  these kernels, at system scope. The CTA counter's reset is gpu-scope, enough
  for a local counter whose next use follows the kernel's completion.

The event hand-offs between the two domains rest on the programming guide's
implicit fences "to implement synchronizes-with relationships at task
boundaries", on the PTX ISA's statement of the kernel and event
synchronization (which names no domain), and on NCCL's remote-domain kernels
working "with no code changes needed in other components", which rely on the
same hand-offs for their buffers. Neither document says at which scope a
task-boundary fence orders writes across domains: that link is not documented,
and the evidence for it is empirical (byte-exact gathers over long runs with
concurrent compute and collectives, on GB300).

## Staged multimem all-reduce

`multimem.py` keeps one symmetric BF16 buffer per row width and group.
`multimem_stage` copies a tensor into it; a producer that can write in place
(the Kimi-K3 o-projection and shared-expert GEMMs) takes `multimem_view`
instead. `multimem_all_reduce_staged` then sums the rows in one Triton kernel:
each rank sums a contiguous share of the 16-byte vectors with
`multimem.ld_reduce` and stores the sum to every copy with `multimem.st`,
between two CTA barriers on the handle's signal pads. Up to 32 CTAs run it;
on 8 GB300s over two nodes a [8192, 7168] sum takes 260 us there and 291 us at
8 CTAs, where NCCL takes 364 us. The result lives in the buffer until the next
stage or view of that width.

## Fused GEMM + reduce-scatter

`cute_dsl_gemm_reduce_scatter` (SM100 and SM103) computes this rank's row
block of `reduce_scatter(x @ weight.T)` for BF16 operands in one persistent
kernel, NVIDIA CUTLASS's CuTe DSL example vendored under
`thirdparty/cute_dsl/gemm_reduce_scatter`. Each rank stores its BF16 partial
tiles in symmetric memory and signals the tile's owner; the owner sums all
ranks' tiles with `multimem.ld_reduce` (FP32 accumulation in the switch, one
rounding, ties possibly broken either way) while the remaining tiles compute.
`create_gemm_reduce_scatter_state` is collective and compiles once with dynamic
rows before graph capture; it needs NVLink multicast. Row blocks pad to the
128-row tile. A barrier before each call keeps a peer's exit-flag reset from
racing a call with another row count. The runtime's scatter projections use it
above the Lamport reduce-scatter's rows. Projecting 8192 rows of 2048 channels
per rank into 8192 outputs over four GB200s takes 229 us against 406 us for
the GEMM and NCCL's reduce-scatter.

## One-hop LL exchange

`cute_dsl_ll_all_gather` and `cute_dsl_ll_all_to_all` (SM100, SM103 and SM107)
move small payloads in one kernel without a flag or a fence: every rank stores each
16-byte unit as four 64-bit LL elements (a payload word in the low half, the
call's epoch in the high half) straight into the receiver's slot of one
symmetric workspace, through the multicast address for an all-gather and with
one store per peer otherwise; the receiver loads the elements until each
carries the epoch. An aligned 64-bit element is single-copy atomic, so any
payload bits pass and the output is byte-identical to NCCL's. Two parity slots
alternate between calls: a rank writes a slot again only after receiving its
peers' next call, which each sends after finishing the previous one. A 64-bit
call count in device memory picks the parity and derives each call's 32-bit
epoch, which skips 0, the zeroed workspace's, so an element no call wrote never
matches; CUDA graph replays need no host state.

`create_ll_exchange_state` is collective, votes every refusal (SM100, SM103 or SM107,
2, 4 or 8 ranks, a capacity that is a multiple of 16, a reachable fabric) and
reserves `4 * ranks * cap_bytes` of symmetric memory before the KV cache is
sized. Calls on a group run in the same order on every rank and never
overlap one another; every wait is bounded by the state's timeout and traps.
With PDL, each call waits before reading the shared counter and signals
dependents after writing the output, before updating the counter.
The runtime prepares one per KVP group (`prepare_small_exchange`), and
`AutoBackend` routes fitting `all_gather_single`, equal-split
`all_to_all_single` and `all_gather` calls to it (on a multicast group, an
`all_gather` the all-reduce workspace does not serve); the NCCL-only switch
keeps NCCL. On 8 GB300s over two nodes a
64 KiB per-rank all-gather takes 6.9 us against NCCL's 23.4 us and a 1 MiB
all-to-all 30 us against 37 us; NCCL wins from about 4 MiB.

`cute_dsl_ll_all_gather_floats` gathers float words (FP32, BF16 pairs, or E4M3
bytes) at half those bytes: each word travels as itself into a second
workspace whose slots start armed with `0xFFFFFFFF`. A sender stores that word
as `0x7FFFFFFF`, a NaN either way as one FP32, as a BF16 pair's high half, and
as an E4M3 byte, and the receiver polls each 16-byte unit until none of its
words is armed, then re-arms it. Its own call count and parity slots order its
calls as described earlier, and its workspace holds
`2 * ranks * float_cap_bytes`; a `float_cap_bytes` of 0 allocates none. A
gather of 256 KiB per rank or more runs on every SM, a smaller one on 64 CTAs.
`AutoBackend.all_gather_float_words_single` uses it for fitting payloads.
For DSA decode, `cute_dsl_ll_all_gather_with_query` reads separate scores
and query heads in the same push. It receives scores in rank order and
query heads in token order, so attention can use them directly. Both
variants share the float workspace, prepared only for DSA.
`AutoBackend.prepare_score_gather` splits a larger score gather and its query
rider into two such calls of whole rows, each landing its rows of the gathered
scores in place, up to 1.75 times the float capacity and
keeps NCCL past that: on 8 ranks of 212-SM GPUs over two nodes with an 8 MiB
capacity, 8.75 MiB per rank took 104 us against NCCL's 167 us (-38%), and two
calls lose from about 15 MiB. Past that bound, where the scores alone fit one call,
`score_gather_takes_rider` tells the caller to gather the rider on its own beside
the scoring (the owned DSA decode does it on its query-absorption stream). The
owned selection
(`dsa_select_owned_candidates`) registers on SM100, SM103 and SM107. A DSA
model under KVP reserves this workspace: 128 MiB per rank at KVP 8
(`2 * 8 * 8 MiB`), beside the 32 MiB byte workspace (`4 * 8 * 1 MiB`) its
exchanges use. On 8 GB300s over two nodes a
per-rank gather of 120 KiB takes 6.7 us (NCCL 23.6 us), 944 KiB 18.1 us
(46.3 us), 1.84 MiB 31.5 us (47.7 us), 3.69 MiB 59.4 us (72.2 us), and
7.38 MiB 124 us (137 us).

`cute_dsl_ll_broadcast` overwrites a tensor of whole 32-bit words on every
rank with one root rank's, in place, through the same LL units: the root stores
each unit into every peer's slot of the call's parity (one store through the
multicast address where it maps), and each peer polls its own slot. A final
unit of fewer than four words carries zeros past them. Since only the root
stores, nothing a peer sends tells the root it finished reading: each peer
acks the call (its count, released at system scope) into the root's workspace
once all its CTAs have read, and the root's call `n` waits for every peer's
ack of call `n - 1` after its stores, so call `n + 1` never overwrites a slot
a peer still reads, while the wait stays off the peers' critical path. The
state (`create_ll_broadcast_state`, using the same collective vote) holds its call
count, peer addresses and acks in the head of its own symmetric workspace of
`4 * cap_bytes` plus 128 bytes or more, and no other device memory.
`AutoBackend` prepares one for the attention TP group (`prepare_broadcast`),
sized for the sampler's packed verify outputs, and routes
`broadcast_from_first_rank` calls that fit it there; larger calls and partial
words keep the generic broadcast, as does the NCCL-only switch. On 8 GPUs over
two nodes (212-SM GPUs), a captured 4352-byte broadcast behind a 1 us
kernel takes about 4.2 us through multicast and 5.3 us with per-peer stores,
where NCCL's takes 14 to 17 us.

## BF16 TP projections

The column and row projection factories share a persistent BF16 GEMM on
SM100/SM103. Peer tuples, owner counts and control storage derive from the
projection group size. Both accept ordinary contiguous local inputs.
Ordinary projection outputs are independently owned; column intermediates may
borrow the owner's receive-buffer view until the next call. MLA/DSA and KDA use
this intermediate path for their QKV/gate projections. Every rank supplies
the same physical row counts, including empty owners. Calls are serialized on one
stream, and consumers must finish before that workspace is reused. Input
exchange runs inside the GEMM launch. Column input exchange uses NVLink multicast;
borrowed intermediates avoid the copy into an independently owned output.

`bf16_tp_projection.py` owns BF16 column/row buffers and preparation;
`bf16_tp_projection_kernel.py` contains their shared GEMM and fused launches.
`tp_projection_communication.py` holds shared publication and reduction methods.
The `fused_tp_projection.py` / `fused_tp_projection_kernel.py` pair serves FP8.

Native projections and TP collectives follow the process PDL policy, including
`--disable-pdl`. Independent setup precedes the wait on preceding results or
shared control state. Output writers signal dependent launches before workspace
cleanup.

Column projection multicasts input K groups while GEMM computes. Each group's
last sender publishes its ready epoch. Output subtiles go directly to each
token owner's receive buffer; a local-grid join and cross-rank exit barrier
complete its stores. Owner offsets align to 32 rows.

Row projection retains its input all-to-all, row buckets, producer-major
partial buffers and consumption acknowledgements. Each CTA enters the
reduction queue after its own GEMM tiles retire, so completed partials can be
reduced while other CTAs continue computing. BF16 partials are summed in FP32
in rank order and rounded to BF16. Negative zero is reserved for in-band
readiness; producers canonicalize zero values before publication.

A shape-derived wave rule picks the smallest token tile whose GEMM wave count
equals that of the largest candidate tile. Row projections that fit one wave
at width 256 consider widths up to 160, exposing partials earlier to reduction;
larger row GEMMs and column projections retain candidates up to width 256.
All reachable variants compile and warm during preparation. Runtime row counts
do not specialize the kernel.
Prepare before graph capture and close collectively after destroying graphs;
release/resume rebuilds the symmetric workspace through the communication
lifecycle.

### Six-route mHC input on MNNVL

Use `supports_allreduce_mhc_post_norm(..., routed_top_k=6)` before deferring
expert finalization. The routed input requires a one-shot MNNVL reduction
at width 5120 on 2, 4, 8 or 16 ranks. The four HC streams are independent
of the communication group size.

On 2 or 4 ranks the fused kernel can use the full 128-row scale tile when
the armed workspace has room for `rows * ranks * 5120 * 2` bytes per buffer.
It reuses capacity already reserved for two-shot reductions. On 8 or 16
ranks the ordinary traffic limit also applies (12 and 6 rows by default).
An explicit `TOKENSPEED_MNNVL_ONESHOT_BYTES` limit applies on every group.
Dense mHC and other reductions keep their usual one-shot/two-shot policy.

Pass the routed rows, weights, permutation and
optional shared contribution as `DeferredExpertRows` to the same
`allreduce_mhc_post_norm` operation that consumes a dense contribution.
The kernel sums routes in FP32, skips absent experts, adds the optional
shared result and rounds once to BF16 before the existing rank-order
exchange. The mHC post, shifted pre and RMSNorm use the same operations as
the ordinary boundary. Both variants return the updated residual and
normalized BF16 rows. When the following projection accepts F8_128x4
scales, supply `fp8_out=MXFP8Rows.empty_swizzled(rows, 5120, device)`.
The routed kernel then quantizes in registers and clears padding up to
128 rows. Omitting the destination skips quantization and scale writes.
Inputs and outputs belong to one forward or its captured graph.

## Muse Spark post-expert gather

The Iris gather can also write the input buffers of a following decode
monokernel. For each row it stores the rank's contiguous residual slice
and computes the row length from the request's end length and the chain
position. These side outputs leave the full residual and next input intact.

With a step counter from the preceding monokernels, the final gather
computes the head input and advances only the first counter word. The
ordinary affine RMSNorm assigns eight consecutive columns to each lane
of four waves, then repeats at offsets of 2048 columns. The gather uses
sixteen waves. Four copies of the four-wave layout reproduce the affine
sum of squares before the BF16 rounding. Using the intermediate layer's
sixteen-wave sum here can change the last bit of the head input.
