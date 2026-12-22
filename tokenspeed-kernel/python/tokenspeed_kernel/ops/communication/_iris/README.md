# Iris communication

## State and lifetime

Collectives share one process-wide Iris context and symmetric heap. Each
prepared operation retains its buffers; execution never searches for a suitable
state. Allocate in the same order on participating ranks before graph capture;
prepared capacities and addresses stay fixed.

World discovery checks that ranks agree on the K3 row-shard threshold
and freezes it before sizing buffers. Peer bases and rank-local epochs use
the persistent workspace region; Iris owns the symmetric allocations.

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
On Wave32, a multi-wave readiness poll reduces across the workgroup, so
every wave participates in every retry. The generic all-reduce pull
reads peer memory, which is slow across trays, so for a group spanning trays
`AutoBackend` hands out producer-direct outputs only while the mailbox serves
the payload. Other payloads stay ordinary tensors and take the ordinary
all-reduce route, which is RCCL past the staged limit.
The TP8 two-shot's phases are device functions taking the stage, so a fused
kernel that produces the partials itself reuses its mailbox layout and
reduction. Muse's sliding attention tail does this: in one launch, attention
splits compute the rows, o_proj senders push straight into the
reduce-scatter slots, and other workgroups reduce, all-gather and finish the
attention boundary. The tail uses its own region, with each workgroup's epoch
as the stage.
Muse's TP4 attention boundary past the one-shot push's rows, up to the
two-shot's last row (whole rows a rank), takes the same route without the
attention part: one launch whose sender programs run the two-shot's tile steps
unchanged and whose last programs, one per row, wait for their reduced row in
the all-gather slots and apply the boundary. It is bitwise equivalent to the
two-shot followed by the Triton boundary, and uses its own region and
per-sender / per-row stage words, so the plain two-shot's counters stay
untouched.

K3 on gfx1250 supports the 16-row AttnRes push and the fused Lamport finish
through 32 rows. Its TP8 row scatter and gather use a replicated prefix,
whole groups of eight rows and 3584/7168-wide BF16 producers. The last
supported row count is 8192 (16384 on gfx950). The row scatter has its own
flags and can consume producer outputs beyond the generic mailbox window.
On gfx1250 the compiler drains stores from every wave before the workgroup
barrier and system-release publication. The write-through flag on gfx950
still requires an explicit drain and barrier. Join the gather before reusing
its output or scratch.

KVP pulls support groups of two to eight ranks. A larger mapped group
keeps its all-reduce state but neither reserves nor claims a pull buffer.
Only the first wave of program zero publishes readiness.
Every wave waits for all peers. On gfx1250 each wave also performs a system
acquire before loading peer payloads. The last program reports completion
and waits for peers before the next producer can reuse the borrowed input.

K3 and K3.1 prepare the shared heap before the multimodal encoder can
create it. The attention TP group claims the largest live target/draft KVP
reservation once, including eager decode above the capture ladder. On
gfx1250 only a matching KVP group can borrow this input for a score/query
gather or a separate query gather. A distinct group keeps ordinary
collectives. Ordinary DSA partials pack outside the lent buffer and still
use all-to-all. Neither this exchange nor the prefill top-k gather enables
generic column gather across trays.

Startup compiles the KVP pull grids and the gfx1250 MoE scatter and gather
variants from their launch policies. A dummy extend can skip decode or
fall outside the row-sharded window. In that case warmup uses the prepared
buffers to compile without exchanging data or advancing epochs.

At width 7168 BF16, 36 rows fit the 512 KiB staged window, 37 do not.
For paired MoE outputs the generic gfx1250 producer mailbox holds 128
rows. The row-tail minimum defaults to 129 (first whole group: 136) on
gfx1250 and 40 on gfx950. `TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS`
overrides the minimum on all ranks. A declined row-only producer must
reduce ordinary storage, not fall through to generic peer pull.

The gfx1250 SiTU producer writes finalized routed rows. K3 reduces the
paired outputs with its own one-shot mailbox through seven rows and its
two-shot mailbox for eligible even rows from eight. The sharded state on
both targets holds the gathered rows and DSA prefill selections. Only
gfx950 reserves packed MoE input views, next-layer MLA projection rows
and their flags, and the counters for publishing projection tiles.

On gfx950, Kimi K3 decode layers past the 32-row fused AttnRes path reduce the attention
output and mix AttnRes in one launch (`iris_k3attn_bank_twoshot`): the
partials reduce into the bank's own Lamport mailbox, and per-row finishers
wait for their row's reduced blocks, score the block snapshots, fold the mix
and apply the output norm, writing the residual and the MoE input. It serves
up to 288 rows, as far as the producer-direct heap allows, and stays off from
192 rows with ten or more valid blocks, where the separate reduce and mix are
faster. The gathered MoE tail's finishers likewise mix the next layer's
attention input over its snapshots and store the residual into the snapshot a
block-write layer owes, so that layer skips its own mix.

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
share one launch with independent per-row top-k programs. Both
topologies keep the same global token cutoffs for Lamport, push, pull, and
owned-row paths. Owned rows use ceil(global rows / world size), with padded
rows masked; QKVG exchange derives each rank's head widths from the group size.
The attention output returns to the token owners either as per-rank partial
projections reduce-scattered by row, or, with `all_to_all_heads_to_owners`, as
each rank's heads of the owner's rows, which the owner projects through the
whole output weight.
With expert TP8 (EP1), batches whose routes outgrow the Lamport two-shot
all-reduce (44 rows) and stay below the owned-row cutoff reduce-scatter each
token's raw routes onto its owner through the owned-row route staging,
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
(`warmup_owned_exit_free`), since decode capture may not reach the owned-row
window. Prefill, the QKVG all-to-all rows, INT8 payloads, draft taps, the
column-split intermediate exchange and each forward's last gather keep their
exit waits.

Batches below the reduce-scatter range complete their routes column-owned in
one launch, with its own mailboxes and per-(token, owner) stages: rank q sums
the partials of columns [512q, 512q + 512) of every route and publishes them
with their partial sums of squares, then every rank normalizes, weights,
and sums all columns.

The owned-row prefill collectives (the QKVG all-to-all and the attention and
expert reduce-scatters) take an explicit payload encoding. `bf16` pulls the
producer's rows; `int8-block16` first encodes them into INT8 codes with an
FP32 scale per 16 elements (`payload.py`), and the pulls decode every element
to BF16 before their unchanged arithmetic, at 1.25 bytes an element. Both
modes share each kernel; the int8 reduce-scatter runs a wider grid on its own
ready flags.

## Heap configuration

Configure the allocator and optional heap capacity on every rank before the
first preparation:

```python
from tokenspeed_kernel.ops.communication.iris import configure_iris

configure_iris(heap_size=None, allocator_type="torch")
```

`heap_size=None` sizes the heap automatically. `allocator_type=None` picks
`vmem_chunked` when the world spans hosts and Iris's `torch` default otherwise.
`IRIS_ALLOCATOR` takes precedence. Immediately before heap creation, ranks
must agree on the effective allocator and simulation mode. Across hosts only
`vmem_chunked` can map the world. A live context cannot be reconfigured.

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
