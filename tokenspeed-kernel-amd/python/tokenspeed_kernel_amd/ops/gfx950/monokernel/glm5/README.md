# GLM-5.3 decode monokernel (gfx950)

One persistent launch a TP rank runs a GLM-5.3 MoE layer, or one half of it,
for a decode step of 1 to 12 token rows. The design and its invariants are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md);
the building blocks in [`../README.md`](../README.md).

## Files

| File | Contents |
| --- | --- |
| `dims.py` | `Dims`: the model's sizes on a rank, checked against the tasks' tile sizes. The launch's grid. |
| `tag.py` | The launch counter: the launch's tag and which of a region's two copies it uses. |
| `words.py` | Alternating zero-sentinel words, the hand-off between the stages but for the selection's and the head's: layout, store, poll, clear. |
| `wave_lds.py` | Branches and LDS accesses for code that only some waves of a CTA run. |
| `attn_*.py` | The attention half, below. |
| `index_topk.py`, `topk_score.py`, `topk_select.py` | The [index selection](../../../README.md#gfx950-dsa-decode-top-k-in-one-launch) of a layer that selects tokens: its launch, the score stage and the select stage. |
| `index_front.py`, `index_proj.py` | The [front](../../../README.md#gfx950-glm-53-indexer-layer-front) of such a layer: its launch, and the stages of the index query and key. |
| `index_select.py` | The [front and the selection](../../../README.md#gfx950-glm-53-indexer-layer-front-with-its-selection) in one launch. |
| `index_plane.py` | The layout of the index-K plane. |
| `ffn_*.py` | The FFN half, below. |
| `layer.py` | The whole layer, or the layer from its core on, below: both halves' stages in one launch. |
| `head.py` | The final norm, the LM head and the greedy token, below. |

## Hand-offs

Every stage hands its output on as 64-bit words that are zero until they
arrive (`words.py`). The values come back with the poll, the writer waits for
nothing, and there is no flag. Each region has two copies. Launch `n` uses
copy `n & 1` and zeroes the other one, so nothing waits between two launches.
The words from the score stage to the select stage have one copy instead, which
the select stage zeroes after it read them (`topk_select.py`), and the head
launch has tagged words (below).

`counts` (int32 `[grid]`) holds `n`, one counter a CTA. The launch reads it
and moves it on, so no host value enters a tag. All launches that share `wbuf`
must share `counts`, and all ranks must run the same launches in the same
order. `wbuf` comes from the group's symmetric heap; `word_table(dims).words`
gives its size, which does not depend on the rows.

Two rules decide how a reader loads words:

- **Many CTAs read the word** (`h`, `xq`): a plain cached load, so the caches
  merge the reads. A zero that such a load brings in stays in the cache, so a
  reader that finds one reads again past the caches (`words.poll`). A reader
  that is known to be early polls one word first and loads the rest after it.
- **One CTA reads the word** (`lg`, `mp`), **or its reader waits for it
  anyway** (`rt`): `words.poll` at once.

## Whole layer

`launch_gluon_glm5_layer_gfx950` runs a layer that takes its token selection
from an earlier layer, from the layer's un-normed input to the next layer's. A
layer that selects tokens itself has its selection between the projections and
the core. `launch_gluon_glm5_layer_back_gfx950` runs such a layer from the core
on: the absorbed query and the selection come in tensors from the launches
before it, and the rows' keys are in the cache.

Both kernels call the same functions as the launches of the halves
(`attn_layer.attention_stages`, `attn_out`, `ffn_layer.ffn_stages`), on the
same CTAs, and give the bits of one after the other. Two things differ:

- **The rows between the halves** go by words (region `a`): the CTA that
  reduced 24 columns of `o` stores them, and the router and row tasks poll
  them. The residual of `join` needs no hand-off: a CTA joins the columns that
  it reduced.
- **The router's weights** (`ffn_layer.first_weights`) go out while `o` waits
  for the other ranks.

**State.** Each of the two has words, local words and counters of its own,
apart from each other's and from those of the halves' launches. A launch zeroes
the copy that the launch before it on the same counters filled. A launch of one
half would move the count on and zero its own regions only: the next joined
launch would find the other half's old words, and take them for new ones.

Compile every plan (`compile_gluon_glm5_layer_gfx950`,
`compile_gluon_glm5_layer_back_gfx950`) on all ranks before the first launch.

## Attention half

`launch_gluon_glm5_attn_gfx950`, from the layer's un-normed input `x` (BF16
`[rows, H]`) to the un-normed rows after the attention's all-reduce and
residual (BF16 `[rows, H]`): input norm, latent projections, KV write, sparse
attention over the slots that each row selected, `o_proj`.

`launch_gluon_glm5_attn_back_gfx950` runs only the stages from the core on, for
a layer that selects its own slots after the projections. The absorbed query
(E4M3 `[rows, heads, 576]`) comes in a tensor, and the rows' keys are in the
cache.

**Contract.**

- `slots` is int32 `[rows, 2048]`, a cache slot each, and `lens` the count of
  each row. A slot of -1 inside the count, or any other number that is no slot
  of the cache, attends nothing. What stands past the count is not used.
- The whole launch writes each row's key (E4M3, 512 normed latents and 64
  turned position channels) to its slot `locs[row]`, in the regular layout. A
  row may select tokens of its own launch, itself too: their keys reach the
  core by words, not through the cache.
- A padding row may have a position outside the rotary table, which takes the
  nearest one, and a slot outside the cache, which writes nothing.

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `code` | `../code_warm.py` | 64 | Reads the launch's code into the L2s. |
| `rms` | `attn_proj.py` | 1 | The input rows' reciprocal RMS (`rx`). |
| `qa` | `attn_proj.py` | 3 x 82 | 32 columns of `fused_qkv_a` times a third of `H`: partial q and kv latents (`lat`). |
| `kvn` | `attn_proj.py` | a row | Both latent norms and RoPE: the new key, to the cache and to the core (`nkey`, `nok`), and the q latent's factor (`fq`). |
| `qb` | `attn_proj.py` | 4 x tiles | 64 or 128 columns of `q_b` times a quarter of the q latents (`qp`). |
| `abs` | `attn_proj.py` | 32 + heads | A head's query columns times `w_kc`, and its turned position channels: the core's query (`qry`). |
| `core` | `attn_core.py` | rows x 16 | A row's query against 128 of its slots: a latent and an LSE a head (`part`, `lse`). |
| `merge` | `attn_core.py` | heads x 4 for each group of rows | 64 value columns of a head: the splits' latents times `w_vc`, summed under the splits' softmax weights (`val`). |
| `o` | `attn_out.py` | a CTA | `H / 256` columns of `o_proj`: this rank's part to every rank (`apart`), all parts summed in rank order, the residual. |

- **Placement** (`attn_layer.placement`). A CTA can have only so many loads in
  flight, and a poll waits for all loads before it. The weights of `qb` and
  `abs` and the keys of `core` all go out before the query exists, so these
  three stand on CTAs of their own as long as the grid has room.
- **Load order.** With more rows, `core` also takes the last CTAs of `qb`. There
  the keys go out after the `qb` task (`_keys_after_qb`): else its poll would
  wait for them, and every core task waits for `qb`. The weights of `qb` go out
  ahead of the `qa` stage in that case and at TP4, where a task has twice as
  many (`_qb_weights_first`).
- **Rows.** Row tensors hold parts of 2 or 4 rows (`attn_proj.row_step`), so 6
  and 12 rows need no padding rows.

### Numerics

An activation scale is a group's largest magnitude over 448, as in the regular
path. Three things differ from it, so neither the output nor the cached keys
are bit-equal:

- The regular path rounds the normed input and the normed q latent to BF16
  before it quantizes them. The launch quantizes the unrounded product, and
  leaves the row's reciprocal RMS out until later, since it is one factor.
- The partial sums that pass between CTAs are BF16.
- The regular path adds the splits' latents, rounds the sum to BF16 and
  multiplies it by `w_vc`. The launch multiplies each split's latent and adds
  the products in FP32.

`w_kc` and `w_vc` stay BF16, and the reduction sums BF16 parts in FP32. All
ranks get the same bits. The tests compare every stage with FP64 math on the
inputs it got.

A row with a NaN or an infinity stays non-finite through the residual. The rows
that do not attend it keep their bits.

### Limits

- 1 to 12 rows, whole requests of equal length. The runtime launches the row
  counts of `glm5_launch_rows`. Each row count and request length is its own
  compiled plan
  (`compile_gluon_glm5_attn_gfx950`, `compile_gluon_glm5_attn_back_gfx950`), and
  all ranks must have compiled it before the first of them launches it.
- TP8 and TP4 (`dims.py`), 256 CTAs of 8 waves, no VGPR spills.
- A cache of 2^32 bytes or more needs 64-bit offsets, which is another binary
  (`attn_core.cache_is_wide`). Triton also loads a cache with other instructions
  when its storage is over 2 GiB, so a timing needs a cache of the served size.

### Tests

`test_glm5_attn_gfx950.py`, on one GPU and on every rank of both sizes: each
stage against FP64 math, rows that attend tokens of their own launch, short
contexts, row counts that change between launches, caches past 2^31 and 2^32
bytes, rows with NaN and infinity, operands next to unmapped pages, chained
launches under graph replay with ranks that start apart, the launch from the
core on against the whole one, and batch sizes that must compile nothing.

## FFN half

`launch_gluon_glm5_ffn_gfx950`, from the un-normed rows after the attention's
all-reduce and residual (BF16 `[rows, H]`) to the next layer's un-normed input
(BF16 `[rows, H]`): post-attention norm, router and top 8, shared and routed
experts, MoE all-reduce, residual. `out` may be `a`.

The routed experts' N16 banks and the shared expert's weights are the regular
A4W4 path's, read in place. TP equals the MoE TP, EP 1. The launch runs at TP8
and TP4 (`dims.GLM53_TP8`, `dims.GLM53_TP4`). At TP4 a rank holds twice the
columns of every expert.

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `router` | `ffn_route.py` | (H / 512) x 16 | 16 experts of the gate times one K slice of every row: FP32 partial logits (`lg`). |
| `row` | `ffn_input.py` | a row | The row's RMS, norm and MXFP4, once for the rank (`xq`). |
| `sup` | `ffn_experts.py` | 32 | The shared expert's gate and up columns. They need no route. |
| `pick` | `ffn_route.py` | a row | The row's logits summed, then the regular router's selection: expert and weight of 8 picks (`rt`). On the `row` task's CTA, which has the RMS. |
| `up` | `ffn_experts.py` | 32 a distinct expert, 64 at TP4 | 8 gate and 8 up columns of an expert for the rows that picked it, SiLU, product: BF16 (`h`). |
| `down` | `ffn_experts.py` | a CTA | `H / 256` output columns of every expert, each row's routes added up with their weights. |
| `join` | `ffn_reduce.py` | a CTA | The same columns: this rank's part to every rank (`mp`), all parts summed in rank order, the residual. |

- **Placement.** The router tasks start at CTA 0 and the shared expert's tasks
  end at the last CTA, with the row and pick tasks before them, so nobody who
  works before the routes does two things. Up task `t` runs on CTA `t % 256`,
  and 256 of them are a round: 8 experts, 4 at TP4.
- **Order of the expert loads.** `ffn_experts.schedule` lists a CTA's loads and
  tasks. Two up rounds are in flight, and the down part of the experts runs two
  rounds later, while later weights stream. So the registers in flight do not
  grow with the rows.
- **Code length.** A round without tasks still costs address work. The kernel
  holds the round loop for a few expert counts (`chunk_choices`), and a launch
  takes the shortest that holds its distinct experts. The expert count stays a
  run-time value: it never compiles anything.
- **Reduction.** A CTA owns the same columns on every rank, so it waits for
  one CTA of each other rank only. All ranks add in rank order and get the
  same bits.

### Numerics

The selection, the MXFP4 input rows and every expert's intermediate follow the
regular path's arithmetic; the MXFP4 rows are equal bit for bit. Two things
differ, and both are closer to exact arithmetic: the router keeps FP32 partial
sums up to one rounding, and a row's routes and the shared expert add in FP32
up to one BF16 rounding, not one a route. So the output is not bit-equal to
the regular path's. The tests compare it with an FP64 reference.

A row with a NaN or an infinity ends, stays non-finite through the residual,
and leaves the other rows finite. A row's last bits can depend on the other
rows of the launch, which decide the order in which its routes add.

### Limits

- 1 to 12 rows. The tests run 1, 2, 4, 6, 8 and 12 at TP8, and 4, 6 and 8 at
  TP4. Each row count is its own compiled plan (`compile_gluon_glm5_ffn_gfx950`
  compiles one ahead). All ranks must have compiled a plan before the first of
  them launches it.
- 256 CTAs of 8 waves, one a CU. No VGPR spills, except in the launches of a
  layer with 12 rows at TP4. The LDS arena is at most 128 KiB up to 8 rows and
  160 KiB at 12.
- `trace_buf` and `stuck_buf` are off with `None` (`trace.py`, `stuck.py`).

### Tests

`test_glm5_layer_gfx950.py` compares both joined launches with the launches of
the two halves, bit for bit, at 4, 6, 8 and 12 rows (up to 8 at TP4): chained
launches with changing row counts under graph replay and with ranks that start
apart, rows that are loaded too early, operands next to unmapped pages, and rows
with NaN and infinity.

`tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm5_ffn_gfx950.py`:
the row stage against the regular quantizer, the router and pick stages against
torch, and the whole launch on every rank against FP64 math: chained launches
with changing row counts under graph replay and with ranks that start apart,
operands next to unmapped pages, and rows with NaN and infinity.

## Head

`launch_gluon_glm5_head_gfx950`, from the last layer's complete rows (BF16
`[rows, H]`) to the normed rows and each row's greedy token (int64 `[rows]`) on
every rank: final norm, this rank's vocabulary shard, argmax, the best of the
ranks. No launch follows it.

| Stage | Tasks | Work |
| --- | --- | --- |
| `logits` | `shard / outputs` | Norms the token rows, multiplies them with `outputs` vocabulary rows over the whole K, and puts each token row's best logit (`best`). |
| `merge1` | 1 | Stores the normed rows, takes the best of `best`, and puts it to every rank (`all`). |
| `merge2` | 1 | The best of the ranks, and the token. |

- **Streaming.** The weights are most of the work, and memory bounds them. A
  `logits` CTA reads its weights once, past the caches, and waits for nobody. So
  the grid can be larger than the CTAs that are resident, and each CTA stays
  small: `HeadDims` cuts the shard into vocabulary rows, waves and columns.
- **Placement.** The merge is the last CTA. It is dispatched after all others,
  so it cannot keep one that it waits for from starting.
- **Hand-offs.** One tagged word a CTA and token row, and one a rank and token
  row (`mailbox.py`). `counts` (int32 `[1]`) is the head's own launch counter,
  apart from the layers' counters. The last CTA moves it on after it has every
  word of the launch.
- **Numerics.** `x = bf16(a * rsqrt(mean(a^2) + eps) * norm)`, FP32 sums, logits
  rounded to BF16, and the lowest token among equal logits, as on the regular
  path. Only the order of the sums differs. A row whose logits are all NaN
  gives -1.
- **Limits.** 1, 2 or 4 rows (`head.ROWS`), each its own compiled plan, and at
  most 2^16 vocabulary rows a rank, all of them tokens. The launch is tuned at
  1 row and TP8. It uses vector instructions only, whose number grows with the
  rows: at 1 and 2 rows it is faster than the regular head, at 4 rows slower.

Tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm5_head_gfx950.py`.
