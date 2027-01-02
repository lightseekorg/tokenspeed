# Decode monokernels

A decode monokernel runs a whole decoder layer's decode step as one
persistent launch. Every stage of the layer (norms, projections, attention,
MoE) becomes a set of tasks placed on fixed CTAs. Stages hand values to each
other through tagged mailboxes in a scratch buffer, not through kernel
boundaries. Latency, not FLOPs, limits small-batch decode. One launch per
layer removes many kernel boundaries, and each stage can stream its weights
while earlier stages still compute.

## Where the pieces live

The following table summarizes each monokernel component's location and
contents:

| Layer | Path | Holds |
|---|---|---|
| Kernel boundary | `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/<model>/monokernel/` (see its `README.md`) | The ops that a model calls: `prepare_*` and `*_decode`, through `select_kernel`. `prepare_*` packs a layer once after loading and returns `None`, or raises, when no kernel serves the layer. The README gives the API, the steps to add a model, and links to each vendor's README. |
| Vendor kernels | The vendor's kernel package, under `ops/<arch>/monokernel/` | The building blocks that every model's kernels share (plans, mailboxes, GEMVs, trace), and one directory for each model's stages and layer kernels. Its README describes the files, the rules for writing a stage, and the performance workflow. |
| Runtime seam | `python/tokenspeed/runtime/models/monokernel.py`, and `<model>_monokernel.py` next to it | The shared part: the layer mixin that selects the launch or the regular layer's code, the state that all launches share (the scratch and the step counter), and the startup error. For each model: its monokernel layer classes (subclasses of the regular layers), the packing from the model's modules with the reasons of a layer that cannot be packed, and the launches. |

Model discovery imports the runtime seams on every platform. Keep GPU-only
communication imports guarded on Ascend, where Triton does not provide Gluon
dtypes, so discovery does not require an unused monokernel backend.

## Invariants

**A forward launches every layer or none.** A monokernel layer takes the
regular decoder layer's arguments and returns the layer's output with no
pending state. Startup packs every layer, and whether a layer launches depends
only on the forward (its mode and its rows), not on the layer. So within one
forward every layer launches or none does, and a launch gets the previous
launch's complete output, never a regular layer's pending state. Across
forwards, launches and regular forwards follow each other freely through the
shared caches (next rule). Each model's kernel README gives its boundary
tensors.

A model's boundary layers may keep the regular code in every forward, when
their hand-over to the embedding or the LM head differs from the other
layers'. The model's kernel README names them and why.
Such a layer may still launch the part before its experts when the regular
expert code takes that launch's complete output. Muse Spark does this in both
boundary layers, in steps of one request: both front launches run or neither,
so the launches' mailbox copies keep alternating from step to step.
In such a step the launch before the last layer hands over to the front as to
any other launch (the owned residual columns and, past one row, the QKV
projection), and the front returns the layer's complete output up to the
experts. In every other step the boundary layers run only regular code.
Every other layer follows the same all-or-none rule. The first launch after a
boundary layer takes that layer's complete output, and the last launch before
a regular layer returns the regular layer's boundary, so no pending state crosses
between a launch and a regular layer. A draft model that takes the switch
(see the following **One switch** rule) is a backbone of its own and follows
the same rule as the target: its layers, and its other launches (a context
write, a draft head), are all packed at startup or startup fails.

A model that runs some layers several times in a forward (a looped core:
each run is a visit with its own caches) launches every visit or none, and
each visit has its own launch tag. When a visit's regular forward computes
an input between its sublayers from state the launch does not hold, the
visit may run as two launches, its attention part and its MoE part, with
the regular path's ops computing the part's input before each (a looped
Inkling2 core's later passes gate the previous pass's message into the MoE
input, which mixes the attention output). A part's boundary is the
residual state and the part's output, as between two layers, so no
pending state crosses a part. The model's kernel README names the parts.

A model may launch one part of every layer, when the other part's regular
code computes the launched part's input and the launch returns the regular
layer's boundary: DeepSeek V4.1 launches each layer's FFN half from its
attention sublayer's unreduced output. A DeepSeek V4.1 layer with a BF16
`wo_a` and no KV parallelism runs as two launches instead: the attention
front (the projections, norms, and RoPE, and the step's SWA rows into
the shared SWA cache), then the FFN launch from the rotated query, which runs
the attention core and the output projections first. Its compressor and
indexer, when it has them, run between the launches with the regular code,
and the attention backend hands the core the regular path's window slots
and top-k selection. Every layer follows the same
all-or-none rule for its parts. GLM-5.3-Flash launches the FFN half of
each layer the same way, its three dense layers (0-2) as well as its MoE
layers (3-44): one plan whose dense MLP stages take the router's and the
experts' place, with the same seams and mailbox layout; past two rows both
hand the join their partials as zero-sentinel words (below). A launch before
another layer also computes that layer's attention mixes and input; before
a DSA layer it also runs that layer's attention front (the projections,
norms and indexer projections, the absorbed query, and the layer's MLA
cache and KPool writes), and the DSA layer runs its top-k selection, sparse
core and `o_proj` with the regular code between the launches, as DeepSeek
V4.1's indexer runs between its. Layer 0's attention starts from the
regular attention pre-mapping. A step launches 45 times, an odd count, so
its last launch and the next step's first take the same peer copy: the
regular collectives between them (the embedding's and the logits') keep
the ranks within one launch. The zero-sentinel words have one copy and
need no parity. Its launches serve steps of up to 12 rows:
past them the regular kernels' expert scheduling streams the weights
faster. A step's rows are whole requests of one token in plain decode or of
a verify's draft tokens under speculation (the text config's
`decode_tokens_per_request`, which `ModelConfig` sets from the speculative
algorithm: without one, `--speculative-num-draft-tokens` still holds a
default count). A row count a packed launch refuses (`refusals`: a DSA front
on one row) keeps the regular path, since a step launches every layer or
none.

A model whose regular layers already hand over a complete boundary that is
not a hidden state, such as a residual state of pending terms, may launch a
fixed subset of its layers in a forward: each launch takes exactly that
boundary from the layer before it and returns it for the layer after it, so a
launch never sees half of a regular layer, and the regular layers between two
launches only see the boundary. Which layers launch is fixed at startup and
depends on the forward alone, so every rank launches the same layers. The
model's kernel README names the subset, why the other layers keep the
regular code, and how the peer copies alternate when a step's count of
launches is odd (the regular layers' collectives between the last launch of
a step and the first of the next keep the ranks within one launch).

GLM-5.3 launches a fixed subset of parts this way. The boundary is a layer's
complete rows without the next norm, which the regular all-reduce also returns.
So a launch after a regular part needs no other kernel, and a regular part
after a launch starts with one RMSNorm. Two neighboring parts may be joined in
one launch, for the hand-over between them: it gives the results of the two
launches it replaces. Every kind of launch has launch state of its own, because
the number of a launch, which each CTA counts on the device, selects its copy of
the words. Only the kinds that some layer runs get state and binaries. A part
without a launch on so many ranks, or at a step's row count, keeps the regular
code; the kernels' table of row counts decides that before a layer is packed.
The model's kernel README names the parts, the joined launches and the launches
of the MTP draft. A draft whose steps no launch serves keeps the regular code.

**Same caches, same layouts.** A monokernel reads and writes the KV cache,
the recurrent state pages, and the other per-request caches exactly as the
regular decode path does. Prefill, the regular decode path, and the monokernel
can follow each other on one request. The current token's own values (such as
its k and v) reach later stages through mailboxes, not through the cache.
A cache write by another CTA in the same launch need not be visible yet (the
caches need not be coherent between CTAs).

**Same math; the same bits where the model promises them.** A monokernel
follows the regular path's numerics: the same activation quantization for each
projection, and rounding where the regular path's kernels round. Tests compare
each stage with a torch reference of TokenSpeed's math, with tight tolerances
per stage and looser ones per layer. A model's monokernel may go further and
equal the regular kernels bit for bit: each stage then reproduces the kernel it
replaces at that kernel's decode launch (its MFMA shapes and K orders, split
boundaries and partial-sum orders, reduction layouts, transcendental functions,
and FP contraction), and its test compares the two with `torch.equal`. Prefer
it: speculative decoding then accepts exactly the regular path's tokens, while
last-bit differences can flip greedy continuations that sit on near ties
(random-token benchmark prompts do) and move acceptance either way. Inkling2's
monokernel is bit-identical; Qwen4-Exp's follows the math only.

**One switch, monokernel layer classes.** `--decode-monokernel` is the one
switch for every model. With it, the model's `get_layer` builds each decoder
layer from its monokernel class (`decoder_layer_cls`), a subclass of the
regular layer class with the same parameters, so weight loading and cache
planning do not change. A monokernel layer runs a decode step that its plans
serve as one launch, and every other forward (prefill, larger steps) with the
regular layer's code. Startup fails when the checkpoint's architecture has
no monokernel (`DECODE_MONOKERNEL_ARCHITECTURES` in `server_args.py`), or
when a layer other than a boundary layer cannot be packed after loading. The
switch never serves such a layer without its kernel. A draft model with
monokernels of its own takes the switch too when its target is one they serve
(`DRAFT_MONOKERNEL_TARGETS` in `server_args.py`: the DFlash2 draft of a Muse
Spark target, the DSpark draft of a DeepSeek V4.1 target, the MTP drafts of
Qwen3.8, GLM Loop and GLM-5.3 targets) and follows the same rule: when a
piece of it cannot be packed, startup fails and names each piece and why.
Every other draft keeps the regular path. The model's layer loop is the same
with and without the switch.

The Muse Spark greedy target head can use the BF16 shard already tiled
for DFlash2. The sampler must need only IDs. The target's scale, rounding
and softcap still apply before resolving ties by token ID. The two heads
have independent launch counts, so each has its own tagged scratch.
For one or two whole verify blocks the head can return IDs directly,
leaving hidden-state capture to the logits processor. With a grammar,
the greedy verifier launches the head after the mask stream joins.
It indexes the mask by global token ID, including at unaligned shard
boundaries. Banned tokens become negative infinity before NaN handling.
Prompt scoring, full logits, NaN auditing and unsupported shapes keep
the regular projection and reduction.

Muse Spark refuses live weight updates with the switch on. Its launches,
and the graphs that captured them, read weights packed once after loading.

**Deadlock freedom comes from the plan.** Each stage reads only regions that
an earlier stage writes, and the plan checks this when it is constructed.
Every CTA runs its tasks in plan order, and all CTAs are resident at once. One
CTA per compute unit always is. More than one is allowed only if the waves, LDS
and registers of the compiled kernel let them share the unit, and a test checks
this for every plan that is served. So a poll waits only on work that some CTA reaches without
waiting on the poller. A task may issue loads for its own weights before it
polls, but it never blocks on a later stage. Consecutive stages may instead
hand out their tasks as tickets in plan order from a counter (a CTA draws the
next ticket when it finishes a task): a task then waits only on tickets drawn
before it, which CTAs run without waiting on it. The counter is 0 between
launches; the CTA that draws the last ticket resets it. A ticket's work must
not depend on the CTA that draws it: every CTA derives it from the same
published inputs with the same arithmetic (GLM-5.3-Flash's experts group the
routes into units this way, each CTA building the same table).

Two stages may also take turns on a CTA: GLM-5.3 runs the down projection of
the first experts between the up projections of later ones. The rule then
holds for the turns instead of the stages: every CTA runs the same list of
turns in the same order, and a turn waits only for results of earlier ones.

**Tags make scratch reuse safe.** A mailbox pair is `(payload, tag)`, and the
tag encodes the step and the layer. The kernel stores and loads each pair as
one single-copy-atomic 64-bit access that no non-coherent cache serves. The
step counter is a device tensor that changes once per forward, inside the
CUDA graph, after the forward's last fused layer. So a pair from an earlier
layer or step does not satisfy a poll. This needs two things from the launches
that share the buffer: they all use one region layout, and each region holds
pairs in all of them or plain words in all of them, since two plain words can
have the bits of a pair. A plan can declare which regions hold plain words
(`Plan.words`); a kernel that uses a region in the other format then does not
compile. All layers share the scratch buffer, and nothing
clears it but the stages that zero zero-sentinel words (below). The time of a
launch depends on where the scratch lies in the address space. Muse Spark
therefore takes it as the first buffer of the Iris heap. In a heap of automatic
size with the `torch` allocator, a gap before it puts it at a fixed place within
64 MiB, if the heaps of all ranks begin at the same offset within 64 MiB
(`reserve_iris_leading_buffer`).

A captured block draft can combine its length broadcast and KV slot
lookup with input preparation. The attention leaf must expose every
length buffer that this replaces. MHA writes the clamped block end
once per position and once per request, and the draft launches read the
contiguous request view. Both views must stay current on every replay.
Other backends keep their own updates unless they opt in.

The GLM-5.4 launches use a second scheme, which needs no host counter. Each
scratch buffer has one step counter per CTA. A CTA reads its counter at the
start of a launch and adds one to it in the same launch, and the tag always
uses layer slot 0. Every launch on the buffer runs the full grid, so all
counters agree, and each launch gets a new tag.

**A tensor-parallel group runs one plan.** In a plan of several ranks, every
rank runs the same stages, and a stage can put into another rank's copy of a
peer region. The deadlock rule then holds across ranks: the earliest
unfinished stage on any rank reads only regions that earlier stages on every
rank wrote, and all CTAs of all ranks are resident. The scratch lives on a
symmetric heap, so a region has the same offset on every rank. Each state
sizes its heap buffers and reserves them before the heap exists; the heap is
created once, with the reservations on top of its communication buffers and
headroom. A rank can start its next launch while another still reads this one,
but not two launches ahead, because finishing the next launch needs every
rank's part of it. So a peer region holds two copies, which the launches pick
by a parity that alternates on every rank. Puts and polls of a peer region use
system scope: another GPU's store does not update the local caches.

In a consecutive DFlash2 draft forward, each of the first four layer
launches also sends its unchanged output partial to the next input sum.
All `DRAFT_LAYERS` launches use the same scratch layout, width and step. The
put uses the next tag and peer copy. Only the first layer scatters its input.
The current layer cannot finish before receiving every rank's sum of
squares, which means all ranks have finished the previous launch and
released the copy being reused. An independent launch scatters its own
input and needs no predecessor.

**Bulk values go as plain words and one flag.** A tagged pair carries 32 bits
of payload in 64. A producer of many values per task may instead store them
as plain words past the caches, wait until its stores land, and then put one
tagged flag. The consumer polls the flag and then loads the words past the
caches. The tag still guards reuse: a word is read only after this launch's
flag. The choice is a stage's: plain words halve the bytes a consumer
reads, and the producer waits for its stores to land before the flag.

**A word can be its own flag.** A zero-sentinel word holds its 32-bit
value complemented, so a stored word is never 0 (all ones, a NaN, is
stored as another NaN). So it carries floating-point data, or integers
other than -1, which would read back as that NaN. The producer stores
the words past the caches and moves on: no wait for its stores and no
flag. The consumer polls the words themselves, in the same spin as its
tagged pairs, until none is 0, so the data comes back with the poll
instead of one round trip after a flag. Tags cannot guard these words,
so zeros do: one stage, which the plan names, zeroes each word between two
uses. It does so after the last reader in the same launch or, for words
that peers write and several tasks read, before the writers of the next
launch. The words live in a fixed region, at the same offset for every row
count. The rules for the stages that write, read and zero them are in one
place, "Zero-sentinel words" in the monokernel package's `README.md`, with
what the plan checks and what a stage's author must make sure of.

**With two copies, no stage has to zero the words.** The hand-offs of a GLM-5.3
launch are zero-sentinel words of 64 bits in regions of two copies. (Not those
inside the index selection, which their one reader zeroes after the read, nor
those of the draft's head, which are tagged.) A launch writes and reads one copy
and zeroes the other, which the launch before it used. Nothing waits for these
zeros: the last launch has ended on this rank, and no writer of the next one has
started, since a rank can be one launch ahead of another but not two. Only the
zeros of a peer region have an order: they land before this rank sends the part
that lets its peers finish the launch. One region needs none: the only reader of
the ranks' parts of an FFN's result zeroes the copy that it has just read, which
a peer writes again two launches later. The copy follows from a count of the
launches that each CTA keeps in device memory, so no host value enters it. The
launches that share a buffer therefore share its counters and its regions: a
launch with other regions, such as one half of a joined launch, has a buffer and
counters of its own.

**What a launch writes reaches its readers as words.** Plain cached loads merge
the reads of a value that many CTAs need, but no cache is coherent within a
launch: a CTA that loaded a line before the write keeps seeing the old bytes.
So no stage relies on a cached load for a value that the same launch writes,
such as a new key in the KV cache: the writer sends the value as a word, too. A
zero-sentinel word itself may be loaded through the caches, because it shows
when it was read too early: the reader then polls it past them.

**A step starts and ends in the model.** One step is one forward. The model
calls `start_step()` on its monokernel state before its layers and
`finish_step()` after them. The values that cross layers within a step live in
that state, not in the layers: whether a layer launched, the LM head input
when the last launch also runs the model's final norm or mixer, and a model's
own values (such as the verified lengths of a draft's first step).
`finish_step()` moves the step counter when a layer launched and no launch
moved it, so a step without launches adds no kernel. The regular path needs
none of this: its layers pass values in their return values and through
kernel boundaries.

**Polls throttle their loads.** Many threads spinning on poll loads can starve
the producers' stores. A poll issues all its loads, waits once, and retries
after a short sleep. A retry loads only the pairs whose tag differs, so a wide
poll sees its last pairs one round trip after they land.

Flag polls wait in one atomic poll instruction, with the same time bound and
fail-stop. They wait for the whole pair, `(tag << 32) | 1`, not the tag alone,
so the plan names its peer flag regions, and a host that stands in for absent
ranks (in a single-GPU bench) writes those pairs as raised flags. Such a host
also writes the absent ranks' words of a fixed peer region, and the plan names
those ranks, so that a stage that re-arms the region leaves their words. A
stage that waits for a flag together with data pairs keeps one tagged poll for
both: two polls in a row cost a round trip on its critical path.

**A stuck poll stops the process.** A poll stops the kernel with an error
after a bounded wait, which is far longer than a launch. A deadlock or a
missing producer then gives a GPU error and the process stops, instead of a
hang. The bound is time, not a retry count: in a tensor-parallel group, a rank
whose host submits a launch seconds late must only stall its peers. A cold
compile can be later than that, and the ranks' compile times differ, so no
launch may wait for one: every rank compiles a launch, then the ranks meet on
the host before the first one runs. GLM-5.3 does so before every launch of the
first step of a row count, as regular kernels compile between two launches of
that step, and again once the cache has another size, as the startup warms up
on a small cache before the served one and the binary depends on the size.
Those steps are the warm-up steps of the decode graphs, so only the row counts
of the graphs launch: a draft round after a prompt has one row for each prompt
that ended, and another count would compile while serving. A worker that only
prefills has no such graphs, and nothing launches there. With
`--enforce-eager` there are no graphs either: every row count that a kernel
serves then launches, and compiles at its first step. Given a stuck-poll record
buffer, a poll that gives up first writes what it waited for (the tag, the
pair, what it saw, the clocks) where the host can read it after the process
stops. A stall leaves records on every CTA downstream of it; the decoder groups
them by wait and prints the earliest stage in plan order first, which by the
deadlock rule is the one whose producer is missing.

**A launch first reads its own code.** A layer kernel's code can be larger
than the instruction cache, and the weights that stream through the caches
evict it during a launch. Each stage would then wait on its instructions
from memory, one stage after another on the critical path. So a launch's
first tasks may read its own code into the caches as data, and stages that
run once a launch keep compute-light loops rolled, not unrolled.

**Compile-time plans are canonical text.** A plan is a compile-time argument
of the kernel, and Triton's compile hooks serialize every compile-time
argument to JSON. So a kernel takes its plan as its canonical JSON text, never
as a Python object. One plan per row count is a static value, as the
compile-time parameter rule in `AGENTS.md` requires.

**Operands travel in bundles.** Each stage module declares bundles of the
operands its stages read. A kernel takes one argument per bundle and builds
the bundle at its top. The argument is empty when the plan has no stage that
reads the bundle. A bundle of per-row operands has a per-row view, as the
mailbox does. A new operand is a field of one bundle, not an argument threaded
through every helper.

**Rows are a parameter, not a mode.** One launch serves a small, fixed maximum
of token rows. Every region has one copy per row, and the mailbox has a
per-row view in which a stage's indices address that row. There are two kinds
of stage, and every row of a launch computes exactly what a launch of that row
alone does (tests compare them bit for bit):

- A stage that streams weights serves every row in each task, so the stage
  reads a weight once: the GEMV packs the rows into the matrix-unit rows.
  Where each row needs other weights (an expert per row), each row's chain
  runs as a one-row GEMV into its own rows of one accumulator. Such a stage
  keeps the rows as the leading dimension of its tensors (`[rows, ...]`). So
  a reduction, a layout conversion, an epilogue, or a put happens once for all
  rows, not once per row.
- A stage whose work is a request's own state (a recurrence, attention,
  a conv) runs one task per (row, task). Its code is the one-row code on that
  row's view and operands. Tasks past the grid run in rounds. Vector work that
  reads little weight also runs one task per (row, task). Spread over more
  CTAs, it finishes sooner than when batched in one task.

One launch shape is an exception. In a launch of requests of 8 rows, Muse
Spark's full layer gives each attention task two of a request's key splits,
one a key group, so its attention runs in one round of the grid. From
`WIDE_KEYS` cached keys a split is a contiguous range of keys and uses both
key groups, and the cached lengths decide which task runs it (the model's
gfx950 README). Each request's attention sums there differ in order from those
of a launch of fewer rows. They do not depend on the other request: a request
keeps its 128 splits when two share the launch. From `LONG_SPLIT_KEYS` cached
keys in an FP8 cache, a launch of one request already has contiguous splits.
It cuts its keys at other places than a launch of two, and adds in another
order. Its tests check those rows against the regular path's math, and against
the request's own launch, or against a launch of the request twice where the
orders differ (the model's gfx950 README).

**A speculative verify is a chain of rows, not a mode.** The plan's chain
length is the number of consecutive rows that are one request's tokens (1 in
decode, `k + 1` when the target verifies `k` draft tokens). So a verify is a
multi-row launch. Stages that only read their row stay as they are. A stage
that carries a request's state carries it from row to row. It runs a request's
tokens in order, and it reads every value that an earlier token of the launch
produced (for example its k and v) from that token's mailbox row, not from the
cache, since another CTA's cache write need not be visible.

A step whose rows narrow is two launches, not a mode of one. In a draft
model's first step, every verified row writes its cache entries, but only
the row that the draft samples runs the rest of the layer, as the regular
path's draft narrowing does. A prefix launch (a plan of the stages up to
the cache writes, tagged with a layer slot of its own) runs every row; the
regular path's narrowing gathers the sampled rows; an ordinary decode
launch runs them and reads the other rows from the caches, which the
kernel boundary makes visible. The sampled rows are runtime values.

A request's operands are passed once a request, not once a row: its
lengths, page tables, and state pages. A bundle's per-row view points at the
request of the row and adds the token's offset to the length. So a verify
needs no kernels to expand its operands to rows.

Where a step's state goes is an operand, not a branch. Decode passes the
state pages. A verify passes the buffers that TokenSpeed's backends already
own for their regular verify, and no state page changes before acceptance.
So the post-verify commit stays the same. Tests check that a verify of
`k + 1` tokens equals that many decode steps.

**Kernels read weights in place where the layout allows.** Where the regular
path's packed weights already have the tile order that the kernel's GEMV
reads, the kernel reads them in place. The packer copies only what does not
have that order. Each vendor README lists the layouts.

## Placement

Placement (each stage's first CTA) is the main tuning knob. A trace records
when each stage starts, has its inputs, has computed, and ends on each CTA.
Judge a placement change on that timeline and on CUDA-graph timings, not on
intuition. The general rule: a task issues the loads that need no mailbox
input before it polls. So put a stage that streams weights on CTAs that are
idle while other stages produce its inputs. Each vendor README gives its
tuning workflow.

<a id="adding-a-model"></a>
## Add a model

The README of an existing model's kernel boundary
(`tokenspeed-kernel/python/tokenspeed_kernel/ops/model/<model>/monokernel/README.md`)
gives the ops, how a model's runtime seam calls them, the steps, and the
tests. It links to each vendor's README, which gives the building blocks, the
rules for writing a stage, the smallest complete kernel, and the performance
workflow. Each model directory there has a README for its layer kernels.
