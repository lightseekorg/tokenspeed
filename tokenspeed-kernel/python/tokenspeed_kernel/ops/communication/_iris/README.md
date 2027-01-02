# Iris communication

## State and lifetime

Collectives share one process-wide Iris context and symmetric heap. Each
prepared operation retains its buffers; execution never searches for a suitable
state. Allocate in the same order on participating ranks before graph capture;
prepared capacities and addresses stay fixed.

The first preparation sizes the shared heap. Later states allocate from that
same heap; the `torch` allocator enforces its capacity, while `vmem_chunked`
rounds allocations up to powers of two and grows the heap on demand.

- **State:** the persistent buffers and references needed by an operation.
- **Epoch:** a GPU counter that distinguishes successive uses of synchronization
  flags, including graph replays. Epochs are 32-bit and wrap during long
  serving runs: compare them modulo 2**32 (`(seen - epoch) < 0` as int32), and
  derive slot indices from the unsigned value with a power-of-two slot count.
- **Scratch:** reusable buffers holding intermediate computation results.
- **Borrowed tensor:** a view, without a copy, into storage owned by the state.
  Another operation can overwrite its contents even while the view is alive.

Each implementation owns the synchronization and scratch it needs. Sharing is
explicit: K3 fusions reuse producer storage and pull scratch, with producers
finished and consumers ordered on one stream. Sharded activations are borrowed;
ordinary producer-direct reductions return results in independent storage.

## Generic operations

`IrisBackend` retains generic operations by group and dtype. Models prepare
additional fusion state before cache sizing and bind it to their callers.
Generic operations can also initialize during warmup. Calls select among
prepared variants using the shape and topology policies. Different
staging geometries have separate synchronization buffers because their workgroup
IDs cover different element ranges. Triton RSAG remains independent.

A generic state, which `IrisBackend` creates for a group the model did not
prepare, covers the group's window (`iris_all_reduce_max_bytes`) both staged
and producer-direct: 16 MiB at TP4 and TP8 on gfx950, where the pulls beat
RCCL at every measured size, and the 512 KiB staged / 1 MiB producer-direct
defaults elsewhere. That keeps decode verify rows and prefill chunks up to
2048 rows of 4096 on Iris. The state stays inside the heap's minimum size, so
the window costs no device memory; larger payloads take RCCL.

A model can also install its prepared `ProducerAllReduce` as a group's ordinary
all-reduce. The backend then reduces caller-owned BF16 tensors in place through
`reduce_ordinary`: Lamport windows directly, the TP4 push window with a copy
back, and other payloads up to a measured per-group-size limit through the
producer buffer and the generic pull. Past the limit they fall back to RCCL.
Results never borrow state storage, but ordinary reductions write the producer
buffer and pull scratch, so no borrowed producer-buffer or pull-scratch view,
nor the ready flags guarding it, may be live across an ordinary reduction on
the group.

Model preparation, dispatch, and fusions live in `kimi_k3/` and
`muse_spark/`. General collectives live in `all_reduce.py`,
`reduce_scatter.py`, `all_gather.py`, and `broadcast.py`. The all-gather module
also owns the width-parameterized RMSNorm/MXFP4 fusion, with a Lamport variant
that shares the BF16 reduction's mailbox. Exchanges with model-specific head
layouts, route packets, or normalization semantics stay in the model package,
along with dispatch and capacities.

## Lamport reductions and fused boundaries

Lamport reductions use data as the ready signal: peers push BF16 into
mailboxes holding an empty marker (negative zero, so payloads send it as zero),
and the receiver polls until no marker remains, restores the markers, and
advances a three-stage counter. Fusions sharing the one-shot mailbox keep its
per-512-element stage counters; the TP8 two-shot owns its mailboxes and
counters.
On gfx1250, generic BF16 all-reduces at TP2, TP4 and TP8 own such a mailbox,
sized from the prepared capacities up to 2688 KiB, the measured crossover with
RCCL. Staged and producer-direct payloads of whole 512-element tiles within it
reduce through Lamport, and larger producer-direct payloads keep the pull. The
choice depends only on the payload size, so every rank picks the same protocol.
The wave32 Lamport poll uses one wave per workgroup. The pull
reads peer memory, which is slow across trays, so for a group spanning trays
`AutoBackend` hands out producer-direct outputs only while the mailbox serves
the payload. Other payloads stay ordinary tensors and take the ordinary
all-reduce route, which is RCCL past the staged limit.

On gfx950, a TP4 group's BF16 state can also own a Lamport two-shot
(`IrisAllReduce.enable_lamport_two_shot`): a reduce-scatter and all-gather
through Lamport mailboxes, summing in FP32 in the two-shot pull's order. It
reads its input locally, so ordinary partials need no staging copy, and it can
fold a second partial and the hc=4 mHC post (bitwise `gluon_mhc_post_gfx950`)
into the same launch. It beats the pull at decode sizes: up to its capacity it
serves the producer-direct reductions (`all_reduce_symmetric`,
`all_reduce_symmetric_mhc_post`) and `all_reduce_mhc_post_local`, and larger
payloads keep the pull. Its mailboxes take 12 bytes of heap per element of
capacity, reserved before the heap exists, so models size it for decode
payloads only: DeepSeek-V4.1 through `prepare_v41_all_reduce_buffers`, and
models declaring `lamport_two_shot_capacities` (GLM-5.3-Flash) through the
runtime's `reserve_lamport_two_shot` and `prepare_lamport_two_shot` at
startup. It keeps the communication lifecycle, like the state's other buffers.

The TP8 two-shot's phases are device functions taking the stage, so a fused
kernel that produces the partials itself reuses its mailbox layout and
reduction. Muse's sliding attention tail does this: in one launch, attention
splits compute the rows, o_proj senders push straight into the
reduce-scatter slots, and other workgroups reduce, all-gather and finish the
attention boundary. The tail uses its own region, with each workgroup's epoch
as the stage.

Past the one-shot window, Muse can fuse the attention output all-reduce
with the residual update and normalization when each rank owns whole rows
and there is no post-norm weight. TP4 uses the full two-shot capacity.
TP8 uses up to 80 rows. Four sender workgroups per shard row push and
reduce the tiles in the plain two-shot's FP32 order (pairwise at TP4,
rank order at TP8). One finisher per output row reads the BF16 sum from
the all-gather slots and applies the boundary, avoiding a separate write
and read of the reduced tensor. The fused kernel has its own mailboxes
and per-sender and per-row stage counters.

For Muse's MLP boundary at TP8 (`gemv_all_gather_boundary`), each rank projects
only its 1,024-column shard of the replicated `[8192, 4096]` post-expert weight
and gathers the columns through the one-shot Lamport mailbox (sized by
`lamport_capacity`) fused with the residual update and normalization for up to
64 rows: 1-8 rows fuse the column GEMV into the senders, 9-32 rows run the
bitwise column-shard decode GEMM first, and 33-64 rows run `gemm.mm` on the
column shard (changing the GEMM summation order relative to the replicated
full-width projection).

Kimi K3 decode layers past the 32-row fused AttnRes path reduce the attention
output and mix AttnRes in one launch (`iris_k3attn_bank_twoshot`): the
partials reduce into the bank's own Lamport mailbox, and per-row finishers
wait for their row's reduced blocks, score the block snapshots, fold the mix
and apply the output norm, writing the residual and the MoE input. It serves
up to 288 rows, as far as the producer-direct heap allows, and stays off from
192 rows with ten or more valid blocks, where the separate reduce and mix are
faster. The gathered MoE tail's finishers likewise mix the next layer's
attention input over its snapshots and store the residual into the snapshot a
block-write layer owes, so that layer skips its own mix.

For the TP8 K3 decode two-shot, a wave sums the expert slots for
four routed shards together. Sixteen lanes per shard read eight BF16
elements each. After summing slots in order and rounding once, the
wave redistributes the results into the usual 32-bit mailbox words.
Peer polling, rank order and shared-expert reduce-scatter stay the same.

The K3 decode MoE gather projects a rank's output columns in 16-row
tiles. A group of senders reuses one set of projection weights across
up to three tiles. The gather distributes whole tiles evenly and puts
shorter runs first. With 150 rows the runs have 2, 2, 3 and 3 tiles.
The first two groups can publish their rows and free compute units for
the attention mix while the last two groups finish projecting. After
the RMS sum of squares, a sender prefetches the next tile's latent
while it scales and projects the current one.

A row-sharded Kimi K3 prefill MoE tail that projects its gathered AttnRes mix
by the next layer's column-sharded weight (the KDA input projection) gathers
the mix on a side stream by pulling (`iris_k3_pull_gather_rows`): the mix lands
in this rank's rows of the symmetric output, and every rank reads the other
owners' rows. Remote stores into a GPU slow the GEMMs running on it; remote
loads do not. Rows land in 256-row tiles counted from each owner's
first row, tile ``c`` of every owner before tile ``c + 1``, each with a local
arrival counter, and `gluon_mm_a16w16_prefill_wait_rows_gfx950` projects each
tile as it lands instead of after the whole gather. The calling stream zeroes
the counters before the gather, after every reader of the last gather's
counts, so each call's target is the gather's program count and a captured
graph replays it unchanged. An entry exchange orders each program's rows
before the peers' pulls of them, and an exit exchange ends every peer's reads
before the launch completes, so the next mix may overwrite the rows. The
attention mix's gather keeps the push: it lands before the MoE's sort and
gate/up kernels, which a pull's longer run slowed. So does the MoE tail's
gather for an MLA layer, whose replicated q_a/kv_a weight projects only this
rank's rows: no GEMM takes its gathered tiles as they land.

## Residual normalization and quantization

`residual_rmsnorm.py` reduces BF16 rows fused with the residual add and
RMSNorm, for callers that prepare it per group and width (draft layers). Each
row has an owner that receives the partials, reduces, and pushes the reduced
row to every rank. It owns its mailboxes and needs no stage counters: an owner
restores its scatter markers before it publishes the reduced row, and no rank
starts its next launch before it has every reduced row, so row counts may
change between launches.
The generic fused all-reduce + residual + RMSNorm
(`IrisAllReduceResidualRMSNorm`, behind `allreduce_residual_rmsnorm`) runs
it wherever it serves the group and width, one launch per window of up to
`MAX_ROWS` rows: each window is a complete exchange, so windows need nothing
between them, and the caller's partial is read in place, with no staging copy
or device barrier. A row's owner sums the partials in FP32 in rank order and
rounds once to BF16, as the unfused path does, then adds the residual and
normalizes before pushing the row. Other groups and widths keep the sentinel
mailbox for decode rows and the staged pull between two device barriers.

`run_moe_combine` (behind `moe_combine_allreduce_residual_rmsnorm`) is the
same exchange on a MoE layer's deferred route outputs: each chunk workgroup
computes its rank's partial as it reads it, the slot-sum finalize of a MoE
kernel declaring `deferred_finalize_is_slot_sum` (token-order BF16 route rows,
every row defined, times their FP32 weights, summed with FMAs in top-k slot
order and rounded, then the shared expert's row of the routed launch added),
so the partial is bitwise the kernel's own combine and no separate finalize
launch runs. GLM-5's DeepSeek-V3 layers defer their MoE finalize to the next
input norm (or the final norm) this way where the fused all-reduce runs.
Because every route row is defined, the folded finalize needs no expert ids to
mask dropped routes, so a workgroup issues its weight and route-row loads
together.

Both variants can also write the norm output quantized to FP8 for a
following block-scale FP8 GEMM (`fp8_out`, `fp8_scales_out` on
`allreduce_residual_rmsnorm` and `moe_combine_allreduce_residual_rmsnorm`):
E4M3 codes and an FP32 scale per row and 128-column group. The normalizing
workgroup quantizes the BF16 row it has just stored: each wave holds whole
groups, so the group max is a cross-lane reduction, and the arithmetic is
the standalone token-group quantizer's reciprocal form (`scale = max(amax,
1e-10) / 448`, `code = e4m3(clamp(y * (1 / scale), -448, 448))`), so codes
and scales are bitwise that quantizer's on the BF16 output, which is itself
unchanged. The epilogue uses no shared memory and replaces the quantizer's
separate launch. Routes without the row-owned kernel (the sentinel mailbox,
the staged pull, the symmetric-memory Triton fallback) run that quantizer
after their launches instead.

## Quantized prefill collectives

`quantized_residual_rmsnorm.py` is the same row-owned exchange for prefill
rows, where the fabric dominates, with quantized payloads in both halves
(behind `quantized_allreduce_residual_rmsnorm`, selected by the runtime's
`--allreduce-quantization` for rows past `--comm-fusion-max-num-tokens`).
Per 32 (or 128) elements a sender encodes INT8 or FP8 E4M3 codes and an FP32
scale, about 1.1 bytes per element instead of 2; the owner sums the decoded
peer partials and its own BF16 partial in FP32 rank order and encodes the sum
again, and every rank decodes the same codes, rounds them to BF16 and adds its
residual, so residual streams stay identical across ranks. Codes have no free
value for a Lamport marker, so each row carries a flag its sender sets to the
launch's epoch once the row's stores complete. Programs take rows from one
work counter per phase (send, reduce, normalize) instead of a fixed share:
the fabric serves CUs unevenly (with fixed shares the last program finished
the first phase well after the first), and a row moves on as soon as its
flags are set. Once some program has more than one slot to send, only the
first programs to start send (half of them; three quarters for the MoE
combine) and the rest normalize: fewer concurrent senders use the
links better, and the local normalization runs under the transfers instead
of after them. The flags of one launch order every mailbox reuse in the next,
so launches need no barrier and may change row counts. All state, including
mailboxes, flags, epochs, and counters, lives on the heap; callers
reserve its bytes before the heap exists.

At 128 rows the row-owned BF16 kernel is still faster than the quantized one.
Relative Frobenius error of the reduced rows against the FP32 sum, for TP4
partials of GLM-5.3's o_proj (real weights) and for heavy-tailed MoE-like
partials: BF16 rounding alone 3.0e-3 / 2.8e-3; int8 g32 7.5e-3 / 1.3e-2; int8
g128 8.9e-3 / 2.5e-2; fp8 g32 3.2e-2 / 8.6e-3; fp8 g128 3.4e-2 / 1.1e-2.
Against a residual stream three times the update's RMS the residual's
error is 1.4e-3 / 1.8e-3 for int8 g32 (BF16: 6.7e-4 / 4.4e-4).

A MoE layer's output can enter the quantized kernel unfinalized
(`run_moe_combine`, behind `quantized_moe_combine_allreduce_residual_rmsnorm`
and the runtime's deferred MoE combine): where phases 1 and 2 read a row of
the partial, they compute it from the row's top-k route rows, weights and
shared-expert row with `moe_finalize_add_shared`'s arithmetic, so the outputs
are bitwise those of the separate finalize followed by `run`. The kernel then
reads `top_k + 1` BF16 rows per partial row from local memory; that traffic
mostly hides under the fabric, so the folded launch measured faster than the
finalize and the reduction as two launches.

## Model-specific routing

Muse Spark prepares its collectives for TP4/EP4 or TP8/EP8 on gfx950; its own
ordinary all-reduces use the same `reduce_ordinary` policy. Its pre-expert
gather can also route the rows: the Lamport gather, RMSNorm and MXFP4 programs
share one launch with independent per-row top-k programs. TP4 decode batches of
33 to 96 rows fold the router and the pre-expert GEMM in as well
(`route_and_quantize`): one launch stores both kernels' split-K parts, and the
next one sums the GEMM's parts into the mailboxes and the router's parts ahead
of each row's top-k. The launch boundary between them completes the parts, so
no program waits for one, and the rows keep the separate launches' bits. Past 96
rows the router is hipBLASLt, which rounds differently. Both
topologies keep the same global token cutoffs for Lamport, push, pull, and
owned-row paths. Owned rows use ceil(global rows / world size), with padded
rows masked; QKVG exchange derives each rank's head widths from the group size.
The attention output returns to the token owners either as per-rank partial
projections reduce-scattered by row, or, with `all_to_all_heads_to_owners`, as
each rank's heads of the owner's rows, which the owner projects through the
whole output weight.
With expert TP8 (EP1), canonical routes use the owned-row route staging
once they exceed the Lamport two-shot window (from 44 rows). Column owners
complete up to 64 rows with the full TP8 heap. Larger batches below the
owned-row cutoff reduce-scatter each token's raw routes onto its owner,
normalize them there, and gather the 8x smaller sums through the Lamport
one-shot mailbox. With Muse's output-column-split down copy, owned-row batches
instead gather the sorted MXFP4 intermediate slices, and ranks add their FP32
partial sums of squares in rank order for the routed RMSNorm. Per-program flags
pair the same tokens on every rank in each phase. Each kernel's entry wait
passes only after every peer launched it, and so finished its earlier launches
and their reads. Owned-row decode layers use that as the reuse guard and skip
the exit waits of the attention and expert reduce-scatters and the MoE-input
and row gathers: no local write reaches the source a peer may still read
before the group's next collective enters (`MuseIrisState`, "Owned-row exit
waits", lists the regions; the state raises on a write that breaks it). The
residual boundary writes the next layer's input rows straight into the row
gather's pull scratch with write-through stores, so the gather skips its
staging copy and release. Startup compiles these exit-free variants
(`warmup_owned_rows`), since decode capture may not reach the owned-row
window. Prefill, the QKVG all-to-all rows, INT8 payloads, draft taps, the
column-split intermediate exchange and each forward's last gather keep their
exit waits.

On gfx950, the four-rank fused top-k gather takes priority for eligible
owned batches up to 512 rows. For other owned batches with prequantized
MXFP4 experts, `gluon_rmsnorm_mxfp4_packet_gfx950` normalizes
each owner's 4096 BF16 features and quantizes them directly into the Iris
packet. One workgroup writes 2048 E2M1 bytes, 128 E8M0 scales in group
order, eight int32 expert IDs and eight FP32 weights. It zeroes padding on
the last rank. Both producers use the same RMSNorm and MXFP4 quantizer.
The gather restores the CDNA4 scale layout at the destination.

The write-through producer saves a packing launch and a round trip through
local quantized tensors. The gather waits at entry. Its exit wait or the
following expert collective closes the packet before the post-expert
projection reuses its storage. Unquantized BF16 inputs keep the separate
packer.

The separate MoE input gather copies a 2048-byte packet tile with two 64-lane
subgroups at 16 bytes per lane on TP4 and for TP8 MXFP4. TP8 BF16 retains
four subgroups. Both launches use the same packet layout and peer waits.

Two launches fuse the row-local work of an owned-row layer with the gather
behind it, with the same bits as the separate kernels:

- **MoE input gather, four ranks with up to 128 rows a rank:** RMSNorm, MXFP4 quantization and
  top-k of the owned rows, then the packet gather.
- **MLP boundary and row gather, up to 64 rows a rank:** post-norm, gated
  residual and the next layer's pre-norm, then the gather of its input rows.

Each program writes its rows into a symmetric source, meets the same program
of every other rank, and reads the same rows from them: the MoE packet goes to
the producer's post-expert region, as in the separate MoE input gather, and the
MLP rows go to the pull scratch. Without exit waits each source must stay intact
until the next collective enters, as for the separate kernels. Larger batches
and TP8 keep the separate kernels.

The column-owned path completes routes in one launch with its own mailboxes
and per-(token, owner) stages. Rank q sums
the partials of columns [512q, 512q + 512) of every route and publishes them
with their partial sums of squares, then every rank normalizes, weights,
and sums all columns. The final BF16 sum preserves the sign of zero through
the two-shot window (up to 43 rows). Only a full two-shot heap serves larger
batches on this path. For rows 44 through 64, it converts negative zero to
positive zero to match the token-owner gather.

At TP4 with EP4 and TP8 with EP8, one launch normalizes and sums each token's
local routes and reduces the sums across the ranks with a Lamport two-shot. At
TP4 it serves rows past the one-shot window, from 44 through 256 in multiples
of 4 (at most 12 MiB of separate mailboxes per GPU); at TP8 it serves 24
through 64 rows in multiples of 8 (at most 3 MiB per GPU). Other counts keep
the one-shot or separate sum and all-reduce. It adds the ranks in the order of
the collective it replaces, so the result is the same bit for bit: in pairs
like the TP4 plain two-shot, or in rank order like the TP8 all-reduce and the
TP4 pull reduce-scatter for owned rows, except that a negative zero from the
pull becomes zero here. Owned-row TP4 layers (from 192 rows) run only the
reduce-scatter phase and ignore `exit_wait`. The launch pushes its sums
into the peers' mailboxes, so no peer reads its buffers. Every rank owns at
least one row and returns only after the parts of all its peers have arrived.
A peer sends its part after its earlier launches, so its reads of the MoE-input
packet have ended by then.

For TP4 prefill with BF16 exchanges and FP8 attention, Muse can offer a
return destination when all four ranks own the same number of rows.
The QKVG projection occupies the first 18,432 elements per owned row
of the producer buffer. The next contiguous region
holds all 8,192 head features per owned row, so gating can read the
projection's original gate columns. The QKVG transpose waits at entry and
exit before senders can reuse the return region. After write-through stores,
`iris_join_owner_heads` advances both epochs of the regular return exchange
before consumption. Startup gates one local row from the producer because
the Iris heap can select a different Triton specialization than the copied
gate and exchange output. The caller reads the result on the same stream and
consumes it before the next transpose. Unsupported schedules copy out the
gate and use the regular exchange. This placement requires eager execution.

The owned-row prefill collectives (the QKVG all-to-all and the attention and
expert reduce-scatters) take an explicit payload encoding. `bf16` pulls the
producer's rows; `int8-block16` first encodes them into INT8 codes with an
FP32 scale per 16 elements (`payload.py`), and the pulls decode every element
to BF16 before their unchanged arithmetic, at 1.25 bytes an element. Both
modes share each kernel; the int8 reduce-scatter runs a wider grid on its own
ready flags.

With the `bf16` payload and unit-scale FP8 KV, large cached TP4 prefills
on equal shards can instead exchange FP8 Q/K/V when returning heads to
token owners. Token owners normalize Q and K only and apply rotary
embeddings to them where configured. Q rounds through BF16 before the
FP8 cast. The packet borrows the return region until the exchange's exit
wait. Each head owner receives FP8 Q/K/V and writes K and V to its cache.

For TP4 decode post-expert tails (`moetail.py`), each rank projects only its
2,048-column shard of the replicated `[8192, 4096]` `post_expert_proj` weight
(16 MiB vs 64 MiB) and gathers columns through the existing one-shot
Lamport mailbox (`lamport_capacity = 327,680`, room for 160 rows, so no
extra heap) fused with `post_norm_residual_pre_norm`: 1-8 rows use
the fused column GEMV, 9-32 rows use the bitwise column-shard decode GEMM, and
33-152 rows run `launch_gluon_mm_a16w16_skinny_parts_gfx950` (`SPLIT_K=8`) into
`iris_parts_lamport_allgather_muse_moetail` (64-row sender blocks, <= 256 CTAs),
which can also write the next attention input's FP8 rows (`WRITE_FP8=True`,
bit-exact with `fp8_row_codes`). Short prompt chunks of these row counts take
the same path.
At 33-152 rows (more were slower) the column-shard `SPLIT_K=8` GEMM changes summation order
relative to the replicated full-width projection.

## Heap configuration

Configure the allocator and optional heap capacity on every rank before the
first preparation:

```python
from tokenspeed_kernel.ops.communication.iris import configure_iris

configure_iris(heap_size=None, allocator_type="torch")
```

`heap_size=None` sizes the heap automatically. `allocator_type=None` picks
`vmem_chunked` when the world spans hosts and Iris's `torch` default otherwise.
Names pass through to Iris; `IRIS_ALLOCATOR` takes precedence. A live context
cannot be reconfigured.

One owner can reserve the first buffer of the heap with
`reserve_iris_leading_buffer`. A heap of automatic size with the `torch`
allocator, whose ranks all begin at the same offset within 64 MiB of address
space, leaves a gap of less than 64 MiB before this buffer. The place of the
buffer within 64 MiB then does not depend on where the heap begins. Other heaps
leave no gap. If only the offsets of the ranks rule it out, a warning lists the
gaps they need.

The heap spans the world. `discover_iris_world()`, called once during
distributed initialization, decides whether one heap can map every rank: a
world on one host can, and across hosts only gfx1250 with every GPU in one
fabric domain. Hosts are told apart by boot id, and the hostnames Iris uses
must group ranks the same way. Context creation refuses a world it cannot map.
Across hosts in a mapped world, Iris serves all-reduces and their
producer-direct outputs. Column all-gathers stay off Iris there: they are
unvalidated across the gfx1250 fabric.

The heap is built on the caller's current GPU, not on Iris's rank % visible
GPUs, so ranks may start past GPU 0.
