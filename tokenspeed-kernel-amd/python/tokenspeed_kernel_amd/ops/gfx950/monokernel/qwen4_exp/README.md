# Qwen4-Exp decode monokernels

These kernels run one decoder layer of the Qwen4-Exp architecture
(`qwen4_exp`: Qwen3.8-Flash-Next, Qwen4-35B-A3B) as one persistent launch,
for 1 to 8 token rows. They use the building blocks in
[`../README.md`](../README.md). That file also gives the launch contract and
the rules for writing a stage.

## Dimensions

A plan carries its layer's dimensions (`Plan.dims`: `dims.DeltaDims` or
`dims.QsaDims`), and every stage reads them at compile time
(`schedule.dims(plan)`), so one source serves each checkpoint and each
geometry compiles its own launches. `weights.delta_dims` / `weights.qsa_dims`
read them from a layer's tensors (and the router's `top_k`); the task
counts, mailbox regions and plans follow from them.

| Dimension | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| `hidden` (a stream; 4 streams) | 2560 | 2048 |
| hyper-connection low rank | 320 | 256 |
| GDN key / value heads (of 128) | 16 / 48 | 16 / 32 |
| attention query / KV heads (of 256) | 24 / 2 | 16 / 2 |
| routed experts / top k | 512 / 10 | 256 / 8 |
| expert (and shared expert) intermediate | 640 | 512 |

The architecture's fixed dimensions stay constants of the stage modules and
the packing checks them: 4 streams, 128-wide GDN heads with a 4-tap conv,
256-wide attention heads with 64 rotary dims, the indexer's 4 heads of 128
with a top 512 of 4-token blocks, 16 n-gram heads of `hidden / 16` with a
9-tap PLE state. `Dims.unsupported` (and `gdn.unsupported`,
`moe_bf16.unsupported`) state the structural preconditions on the others:
`hidden` a multiple of 256 up to 4096 (MXFP4 K cells, 16-column C1 / M5
tasks in one round, a stream tile of at most 128 groups); a low rank of
multiples of 32 up to 512 (16 LDS slots of the up projection); 128, 256 or
512 experts (the routing's logit lanes, 9-bit expert keys); a top k of at
most 15 (16 rank lanes); an intermediate of multiples of 128 up to 1024
(M5's LDS and scale runs); whole value-head groups and at most 256 B1 / Q1
/ M4 tasks; 2 KV heads with at most 16 query heads each (Q5's tasks, a KV
head's MFMA rows), and Q6's tasks before C1's. A layer that breaks one packs
no kernel: the kernel boundary's `prepare_*` returns None.

## Kernels

| Kernel | Layer |
|---|---|
| `gluon_qwen4_exp_delta_layer_gfx950` | A Gated DeltaNet layer, with its PLE block when the layer has one. |
| `gluon_qwen4_exp_qsa_layer_gfx950` | A QSA full-attention layer. The last layer's launch also runs the model's final mixer. |

`layer.py` holds both kernels and their launchers
(`launch_<kernel name>`).
`tokenspeed_kernel/ops/model/qwen4_exp/monokernel/` registers them as
`prepare_qwen4_exp_*` and `qwen4_exp_*_decode`.

### Contract

- The input is the hyper-connection streams, BF16 `[rows, 4 * hidden]`. For
  the first layer, the input is the embedding, `[rows, hidden]`: one row that
  stands for all four streams. The output is the new streams, with no pending
  residual.
- `rows` is 1 to `MAX_ROWS` (8), in a prefix launch 1 to `PREFIX_MAX_ROWS`
  (16). `chain` is 1 for decode and `k + 1` for an MTP verify of `k` draft
  tokens. The rows are request-major.
- The kernels read and write the regular path's caches in place: the GDN
  conv and SSM pages, the PLE pages, the paged KV cache (BF16, or FP8 E4M3
  at unit scale as the regular QSA path keeps it: the KV write rounds each
  value once from FP32, and the attention widens the FP8 values to BF16
  exactly, as the regular sparse kernel does), and the QSA indexer caches
  (BF16 either way).
- A verify writes TokenSpeed's verify buffers and no state page: the GDN and
  PLE verify scratch rows, the ReplaySSM payload, and `QSAVerifyState`.
  TokenSpeed's post-verify commit then writes the accepted state.
- An MTP draft step (one row per request, `draft` operand) writes the
  speculative index keys to the QSA indexer's draft scratch, not to the
  recent ring, as the regular draft path does.
- The MTP draft's first step (the requests' verified rows as chains)
  narrows as the regular path does, in two launches. The prefix launch
  (`accepted` operand, a plan up to `q2`, no output) runs every row: it
  writes its K / V, and its index key when the row is accepted. Each
  request's live row (its last accepted token, `ctx.gather_ids`) then runs
  as an ordinary one-row decode launch, which reads the other rows from
  the caches. The prefix launch tags as layer slot `layers + layer`. Its
  plan holds only its own stages' regions (8896 pairs a row at
  Qwen4-35B-A3B, where a decode row holds 434912 with the block scores), so
  16 rows of it fit the scratch of a one-row decode launch. A row before
  its request's first token (a padded request of a decode graph: length 1,
  page 0) runs as position 0, writes its K / V to slot 0 and keeps no index
  key.
  A ring page holds one block's raw keys and rope position, and the rows
  after a block's last row replace them: that row, which reads them for its
  compressed key, makes those rows' ring writes itself after its reads
  (`qsa._ring_ahead`), since the rows' tasks run in no fixed order.
- The launchers' docstrings list every operand. Row counts, positions,
  sequence lengths, and table widths are runtime values.

### Serving

`python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` is the runtime
seam. With `--decode-monokernel`, `Qwen4ExpModel` builds its layers from the
monokernel classes `Qwen4ExpMonokernelLinearDecoderLayer` and
`Qwen4ExpMonokernelAttentionDecoderLayer`.

- A layer can be packed when it has a sparse MoE with a shared expert, and
  no attention TP or expert parallelism. Its attention or GDN projections are
  BF16, or per-channel FP8 (`W8A8Fp8LinearMethod`, the AttnFP8-PLEFP8
  checkpoint), and a PLE `kv_proj` is BF16. A PLE layer also needs its n-gram table
  on the device, unsharded: BF16, or FP8 E4M3 with its scalar scale
  (`ple_embed_dtype` `float8_e4m3fn` without `ple_offload_embedding`), which
  `p1` dequantizes as TokenSpeed's device lookup does,
  `bf16(float(value) * scale)`. The seam packs every layer once,
  after the weights load. Startup fails when a layer cannot be packed, and
  the error names each such layer with its reasons.
- A layer runs its launch when the forward is a decode step of at most 8
  rows, padded graph rows included. Each request has one token, or `k + 1`
  tokens of a target verify with ReplaySSM. Other forwards run the regular
  layer's code.
- The MTP draft model's one QSA layer, with its final mixer, uses the same
  kernel for every draft step: the first step as the prefix launch over the
  verified rows (up to 16: 4 requests of 4, or 3 in the decode graph of 4)
  and the live rows' decode launch, the next steps as one row each. So at
  3 and 4 requests every draft step launches, while the target's verify of
  16 rows keeps the regular path.

## Stages

```
Gated DeltaNet layer:  [p1 p2] a1 a2 | b1 b3             [w1] | c1 | m1 m2 m3 [m4s] m4 m5
QSA attention layer:   a1 a2 | q1 q2 q3 q4 q5 q6              | c1 | m1 m2 m3 [m4s] m4 m5 [f1 f2]
```

Tasks are for one row. "+ per row" means that the count grows with each row.
A stage without that note serves every row in each task and reads each weight
once. The counts are Qwen3.8-Flash-Next's, then Qwen4-35B-A3B's (the plan
functions derive them from the dimensions).

| Stage | Module | Tasks | Base | Work |
|---|---|---|---|---|
| `p1` | `ple.py` | 200; 160 | 0 | Hashes the token's n-gram ids, gathers the embedding row, and projects the PLE key and value (BF16 `kv_proj`). |
| `p2` | `ple.py` | 40; 32 per row | 96 | The gate, the Gemma norms, and the dilated depthwise conv of 256 channels of one stream, in two passes. Writes the next conv state. |
| `a1`, `m1`, `f1` | `hc.py` | 80; 64 + 8 per row | 0, 0 (28 with `w1`), 57 | Mixer reduce: the per-stream Gemma norm and the low-rank down projection of 16 low-rank columns of one stream, for every row; or one row's inject logit of one stream half. |
| `a2`, `m2`, `f2` | `hc.py` | 80; 64 | 176; 192 (`a2`), 176, 0 | Mixer mix: the up projection of 32 columns of each stream. Publishes the mixed row as BF16 (`m2` also as MXFP4, the experts' input). |
| `b1` | `gdn.py` | 256; 192 | 0 | 64 rows of `in_proj_qkvzba`. The conv tasks (160; 128) also run the causal conv. The z tasks (96; 64, one per `in_proj_b` / `in_proj_a` logit) also compute one logit each. |
| `b3` | `gdn.py` | 48; 32 per request | 28; 192 | The gated delta rule of one value head, then the gated RMS norm, for each token of the request in order. Publishes the result as BF16. Past the grid (6; 9 requests), the tasks run in rounds. |
| `q1` | `qsa.py` | 218; 154 | 28 | 64 rows of `qkv_proj` or `index_qk_proj`. |
| `q2` | `qsa.py` | 31; 23 per row | 200 | Q and K norm and MRoPE, the KV cache write (rounded once to the cache dtype), the index q heads, and the index key with its block compression. |
| `q3` | `qsa.py` | 256 | 0 | Block scores `sum_h relu(q_h . k_b)` of a run of blocks. The rows come in groups of up to 4 rows of a request: a group's 16 index heads are the rows of one MFMA, which reads each compressed-key tile once for them. The blocks of all groups are one sequence that the tasks share out evenly, so a task's run lies in one group or crosses into the next ones, and every CTA streams the same number of keys whatever the requests' lengths. A task keeps two key tiles in flight. Only the requests with more complete blocks than `TOPK_BLOCKS` have blocks to score. |
| `q4` | `qsa.py` | 8; 32 per row | 20 | The top `TOPK_BLOCKS` blocks of the row, one task per chunk of the row's blocks, `SELECT_CHUNK` blocks at the longest context (`index_max_positions`: 262144 positions, 65536 blocks in `QsaDims.max_blocks`; the Qwen4-35B-A3B checkpoint's 1048576 positions, 262144 blocks) and 4096 or 1024 while the row's chunks then hold its blocks: up to four 8-bit radix passes over the chunk's keys in LDS. In a context of more than one chunk, the chunks of a row run each pass together: each publishes its digit counts and takes the digit from the sum of every chunk's counts, then publishes its own selected blocks at their places in the selection. A chunk past the row's blocks does nothing. |
| `q5` | `qsa.py` | 64 per row | 68 | Attention of one KV head over one of 32 splits of 128 tokens (BF16 MFMAs; an FP8 cache's K / V widen to BF16). Publishes `acc / l` and the base-2 LSE. A split past the attended tokens does nothing. The tasks are split-major: split `s` of every row comes before split `s + 1`. Past 4 rows, the tasks run in rounds; the later rounds hold the high splits. A CTA's two tasks of one KV head of a row issue both gathers first and attend one poll of q, k and v. |
| `q6` | `qsa.py` | 48; 32 per row, up to 4 rows | 0; 224 past 3 rows | The LSE merge of 128 dims of a head over the used splits, then the output gate. Publishes the result as BF16. It runs the rows of tasks at once that fit on the CTAs C1 does not use (`qsa.merge_rows`: 4, or 2 with 24 heads); past them, a task also merges the same dims of the further rows. |
| `w1` | `warm.py` | 28, past 2 rows | 0 | Reads the next layer's late first-projection weights (`layer.late_weights`) into the memory-side cache. |
| `c1` | `out_proj.py` | 160; 128 | 96 (a Qwen4-35B-A3B Gated DeltaNet layer: 64) | The output projection of 16 hidden columns, then the gated residual combine of the 4 streams. |
| `m3` | `moe.py` | 65; 33 (twice past 2 rows) | 28 | Router logits of 8 experts each, for every row or (past 2 rows) for 2 rows. The last block of experts is the shared expert gate. |
| `m4s` | `moe.py` | none; 16, for an even row count | 240 | Only when `m4` and `m5` run in parts (`moe.expert_parts`): the gate and up projection of 32 intermediate columns of the shared expert, read once for every row. Publishes `silu(gate) * up` as MXFP4. |
| `m4` | `moe.py` | 220 (200 + 20 / C past 1 row); 144 (128 + 16 / C), or 256 in parts | 93; 96 | Routes, then the gate and up projection of 32 intermediate columns of one routed rank, or of `C` (`shared_blocks`) 32-column blocks of the shared expert, read once for every row. Publishes `silu(gate) * up` as MXFP4. In parts, each half of the rows has its own routed tasks and `m4s` runs the shared expert. |
| `m5` | `moe.py` | 160; 128, or 256 in parts | 96 | Routes, then the down projections of 16 hidden columns of every (row, rank) chain, 16 chains per rank-3 MFMA. Combines each row's chains in rank order into the output streams. Past 4 rows, it runs the rows in passes of 4 (`moe.DOWN_PASS_ROWS`). In parts, each half of the rows has its own tasks. |

A layer whose routed experts are BF16 (the MTP draft layer of the MXFP4
checkpoint) runs `m3` to `m5` from `moe_bf16.py`: `m4` has a task (440;
288, in rounds past the grid) of 16 intermediate columns of each rank, and
publishes `bf16(silu(gate) * up)` as BF16. `m5` is as above, with BF16
MFMAs.

Each module's docstring gives the exact math, the rounding points, and the
mailbox regions. The plan functions `delta_plan` and `qsa_plan` in `layer.py`
hold every base.

## Placement

Each CTA walks the stages in order, and a task issues its weight loads before
it polls. Thus the weights of a stage stream while earlier stages compute, but
only on CTAs that finished their earlier tasks. The bases follow from the
timeline:

- `q1` starts at CTA 28, on CTAs without a mixer task at one row. Its
  weights stream from the start of the launch.
- `b1` starts at CTA 0. Its z tasks, which also compute the `in_proj_b` /
  `in_proj_a` logits and are the slowest, run in slots from 80
  (`Z_FIRST`: 80 to 175; 80 to 143), on the CTAs before A2's. So they start at the
  launch or after A1, not after A2.
- `a2` takes the grid's last CTAs (176 to 255; 192 to 255). The first
  projection fills the grid from the low CTAs, so as few of its tasks as
  the geometry allows wait for A2 before they start their loads: none of
  Qwen4-35B-A3B's. (Its `a2` does not run at 176. That placement is the
  alternative that we timed against this one. With `a2` at 176, the 16
  `b1` tasks on those CTAs ended 3 us after the others at 4 rows.)
- Where `b1` leaves CTAs free (Qwen4-35B-A3B: 192 to 255), `b3` starts
  there and `c1` on the CTAs before them (64). Past 2 rows `b3` does not
  share B1's loads, and after a B1 task its state loads started 4 to 8 us
  later. With `a2`: 2 us at 4 rows.
- The CTAs without a mixer task wait for `HEAD_SLEEP` units at the start.
  Without this wait, their weight streams compete with the mixer's.
- `m1` uses the CTAs of `a1`. The `a1` tasks end long before the MLP half
  starts.
- Past 2 rows, a Gated DeltaNet layer warms the next layer (`w1`). On A2's
  CTAs, the first projection (`b1` or `q1`) starts after A2 and ends last.
  CTAs 0-27 read those tasks' weights after their B1 task, and `m1` then
  starts at CTA 28. The next launch reads the weights from the memory-side
  cache: about 3 us less per warmed layer at 4 rows. At 1 or 2 rows, `m1`
  at CTA 28 costs about as much as the warm saves. A QSA layer has no CTAs
  that are idle long enough: its warm tasks slowed it more than they
  saved. Qwen4-35B-A3B has no first-projection task on A2's CTAs
  (`layer.late_weights` is None), so its warm tasks read nothing.
- A CTA that runs two stages issues the loads of the second stage early,
  through one helper:
  - `projection_recurrence_stage` (`b1` and `b3`) issues the recurrent state
    loads with the B1 weights.
  - `up_down_stage` (`m4` and `m5`) issues the first M5 chain group's
    weights during the last M4 GEMV, and the other groups right after M4.

  These early loads gave the largest wins of the tuning.
- The shared expert's `m4` tasks follow the routed ones and end about 2 us
  after them, so they take CTAs without an `m5` task: an `m5` task behind
  one ended last. At base 93 they do when the routed tasks outnumber
  `m5`'s (Qwen3.8-Flash-Next). Qwen4-35B-A3B has as many of each, so its
  `m4` starts at `m5`'s base (96): 2 to 3 us at 4 rows.
- `m4` and `m5` serve an even row count in two parts when both their
  routed and column tasks fit the grid twice (`moe.expert_parts`:
  Qwen4-35B-A3B). A task's time grows with its rows, and the routed `m4`
  tasks and `m5`'s each take half the grid: with 8 rows on 128 CTAs, `m5`
  ran two 4-row passes one after the other (22 us) while the other CTAs
  were idle. In parts, task `t` of each stage serves `rows / 2` rows. The
  first row is `first = (t // tasks) * rows / 2` and the last row is
  `first + rows / 2 - 1`. `tasks` is the task count of one part. The task
  reads a mailbox of those rows. Thus the stages' code is that of a launch
  of half the rows. The shared expert then
  has its own stage (`m4s`, a block per task): it needs no routing, loads
  its weights before its input poll, and ends before the routing does, so
  its CTAs start their routed task on time. A Gated DeltaNet verify: 85.9
  to 76.6 us at 8 rows, 59.8 to 57.2 us at 4 rows, 51.0 to 49.8 us at 2
  rows. `m4` itself gains nothing: its 256 tasks of 4 rows take as long as
  128 tasks of 8 rows (about 22 us for 64 MB), so the experts' weight
  stream is bound by the memory system, not by a CU's rate. Only splitting
  `m5` (128 CTAs polling for `m4` while it ran) slowed `m4` by 7 us.
- `q1` and `q5` do not share such a helper. Next to the 320 KiB of BF16
  weights of a `q1` task, the K / V gather spilled, and the QSA layer was
  1 to 10 us slower (1 to 4 rows).
- A stage polls the inputs that are published early before the ones that
  its producer publishes last: the mix stages' inverse RMS and streams (past
  one row), M5's residual and gates, and C1's inject logits. Each poll round
  trip takes about 1 us, so the last one then carries only the late pairs.
- `q2` starts on A2's CTAs (200). Their Q1 tasks end last, and `q2` waits
  for every Q1 task anyway. `q5` starts after `q2`'s last CTA (68), and its
  tasks are split-major. Thus the used splits take CTAs from 68 on, whose
  Q1 tasks end early and which have no `q2` task: their K / V gathers
  issue right after Q1. The QSA layer at 4 rows was 2 to 6 us faster (300
  to 1500 tokens), the catch-up step 5 us.
- The longest context sizes the selection (`QsaDims.blocks_of` of the
  rotary cache's positions, which the runtime passes as
  `index_max_positions`): the score region holds every block, `q3` stages
  the pages of a task's run (a 256th of the blocks of all row groups), and `q4` has a task per chunk. No task
  reads another chunk's keys: a chunk reads the other chunks' digit counts
  of a radix pass (256 bins as 128 words a chunk), so a pass costs one
  mailbox round trip whatever the context, and real scores end after three
  passes, sometimes four. Levels of candidates (a chunk's top blocks, then
  a selection from 8 chunks' candidates, and a third level past 8 chunks)
  took about 12 us each: a poll of 4096 keys and ids, a radix select and a
  compaction per level. At 1040000 tokens the selection ends 20 us after
  the last score instead of 35 us. `q4`'s tasks wait on each other, so the
  stage is one round (one task a CTA) at 8 rows, which bounds the contexts
  at 32 chunks (1048576 tokens); `prepare_*` refuses longer ones.
- `q3` is one round of tasks over the blocks of all row groups. A round
  of 255 tasks per group (8 rounds at 8 draft rows) left a CTA with one
  key tile in flight and a poll of the index queries per round: 8 draft
  rows at 524288 tokens scored 262 MB of keys in 80 us, where a stream of
  the same bytes over 256 CTAs takes about 50 us after other launches
  (5.8 TB/s when nothing else ran in between). With one run per CTA and
  two tiles in flight `q3` takes 63 us, and the draft layer (read between
  launches, as other kernels do in a decode cycle) went from 170.6 to
  152.8 us at 131072 tokens, 222.7 to 209.9 us at 524288 and 276.9 to
  270.6 us at 1040000 (6 rows: 12, 15 and 5 us; 4 rows: 7, 8 and 3 us).
  The scores are the same bits. A third tile in flight, contiguous pages
  and 255 against 256 tasks made no difference.
- `f1` and `f2` run on CTAs that are idle after the MoE.

## Rows and verify

A launch serves at most 8 rows (`layer.MAX_ROWS`): the routing takes one
wave per row, a GEMV's rows are its 16 MFMA rows, and `q4` runs in one
round of the grid. Past 8 rows the per-row work of the MoE dominates: a
routed `m4` task streams one expert per row and `m5` runs passes of 4 rows,
while the regular path's grouped experts read each selected expert once.
Measured at Qwen4-35B-A3B (2048 tokens, cold): a GDN verify takes 65, 91 and
135 us at 4, 8 and 12 rows (12 rows with the routing in groups of 8 rows),
against about 110 to 150 us for the regular path's layer at 4 to 32 rows:
the crossover is near 12 rows.

- A prefix launch (`a1`, `a2`, `q1`, `q2`) serves 16 rows
  (`layer.PREFIX_MAX_ROWS`): it has none of the stages that bound a layer's
  rows above (no routing, no experts, no top-k, no attention). The GEMV
  stages (`a1`'s low-rank tasks, `a2`, `q1`) run the rows in passes of 8
  (`bf16.PASS_ROWS`) on one load of their weight tiles: 8 whole hidden rows
  are the most that the LDS holds (16 rows of 2048 values with their bank
  padding are 66 KiB, and Qwen3.8-Flash-Next's 2560 values more). A pass
  reads and publishes its rows through a mailbox of the pass's rows
  (`bf16.pass_mailbox`), as `m5`'s passes do, so the next stage starts on a
  pass's rows while the next pass computes, and a row has the bits of an
  8-row launch. `q2` (23 tasks a row at Qwen4-35B-A3B) runs in two rounds
  past 11 rows; it reads `q1`'s region only. Measured in graph at
  Qwen4-35B-A3B: the prefix launch takes 19 / 22 / 30 us at 4 / 8 / 16
  rows, the same at 400 and 131072 tokens. With the 4 live rows' decode
  launch (85 us at 400 tokens, 105 at 8192, 113 at 131072), a first step
  of 4 requests takes 33 / 17 / 29 us less than the regular layer's code
  over the 16 rows (four GPUs; the extra row gather and second launch
  take 8 us of glue back).
- The weight stages (`p1`, the mixer mix stages, `b1`, `q1`, `c1`, `m3` to
  `m5`) keep the rows as the leading tensor dimension. Past 2 rows, `m3`
  splits the rows over two tasks per block of experts, so a
  task's per-row work stays short.
- `m4` streams 2 units of weights at a time: a routed task's unit is a row's
  expert, a shared expert task's unit is a block that every row reads. A
  shared task's `C` blocks each take `next_power_of_2(rows)` of the 16 MFMA
  rows (`moe.shared_blocks`): 4 blocks up to 4 rows, 2 past 4 rows.
- Past 4 rows, `m5` runs the rows in passes of 4 rows (`moe.DOWN_PASS_ROWS`).
  A pass has the chains, the LDS and the registers of a 4-row launch: 8 rows
  in one pass would need about 200 KiB of LDS for the intermediates and the
  scale runs alone. At Qwen4-35B-A3B's 4 k-iterations and 2 scale cells one
  8-row pass fits the LDS, but it measured slower (a GDN verify of 8 rows
  took 98 instead of 91 us, a QSA one 122 instead of 113 us). A pass reads its rows' routes from LDS and its
  rows' regions through a mailbox of a 4-row plan (`moe.pass_mailbox`). A
  row's chains and epilogue do not depend on the other rows of its pass, so
  the passes give the bits of one launch.
- `m4`'s two K-split waves of a block each take one contiguous half of K
  (`"n32h"` scales; the LDS rows hold the k-iterations in that order). One
  scale dword then serves two k-iterations of a block pair, which halves
  the scale loads; a wave of an interleaved split needed one byte gather
  per k-iteration.
- `b3` waits for every `b1` task. The z tasks, which also compute a b / a
  logit from the BF16 rows, take the slots before A2's CTAs
  (`gdn.Z_FIRST`), so no slow task starts after A2. Their BF16 poll reads
  consecutive pairs in consecutive lanes: an element-indexed poll issued
  32 strided loads a thread and made these tasks 2 us late.
- Multi-row GEMV operands in LDS end each row in padding
  (`bf16.load_rows`, the mix stage). The MFMA lanes of a multi-row GEMV
  read several rows at once, and rows whose starts share an LDS bank
  conflict: a 4-row B1 GEMV took 1.7 instead of 0.64 us. M5's batch rows
  and scale runs gained nothing from padding.
- `q5` fills each split with up to 128 tokens (one tile), not the
  tokens spread over all 32 splits: at 1500 tokens, 12 splits run instead
  of 32. `q6` then polls 1 KiB per used split, and the waves of the unused
  splits skip the poll. A spread split had less to attend, but `q5`'s time
  is about the same for one tile, and the merge polled 64 KiB a task
  (QSA layer 2 to 5 us slower at 4 rows).
- `q4`'s chunks shrink with the context (`qsa.topk_stage`): a task's time
  is the poll of its scores and a fixed count of instructions per tile of
  keys, so the row's blocks spread over all of its tasks. At 131072 tokens,
  32 tasks of 1024 blocks end 7 us before 4 tasks of 8192 (4 rows); at
  524288, 32 of 4096 end 3 us before 16 of 8192. Tiles of 1024 keys for
  every chunk size were 2 to 5 us slower at 1040000 tokens.
- At 8 rows, the split of the partial block past the top-k blocks (1 to 3
  tokens) is the second `q5` task of the CTAs of split 0. It does not wait
  for `q4`, its gather issues with the first task's, and both attend one
  poll of the row's q, k and v (`qsa.attention_stage_pair`): these CTAs end
  7 us after the others instead of 11. Its attention still costs its 5 us
  of instructions; every CTA has a first task, and those of the long
  contexts a `q4` task before it.
- `b3` runs the work of the tokens that does not need the state before the
  token loop, for every token at once: the q and k norms, the gates, and the
  replay payload stores. In the loop, each of the 8 waves repeated it for
  every token. The state layout has 8 lanes along K, so a token's two
  reductions over K take 3 cross-lane steps for 2 rows a thread (16 lanes:
  4 steps for 4 rows). The loop of 4 tokens then ran 548 instead of 877
  instructions a wave, and the layer was 3 us faster at 4 rows.
- `b3` publishes every token's output with one layout conversion and issues
  the replay stores last: a later wait for a load also waits for the stores
  before it (`vmcnt` counts stores).
- A mixer reduce task normalizes its rows with one reduction across waves
  for all rows (`hc._inverse_rms_rows`).
- The mix stage's low-rank poll skips the waves whose groups repeat the last
  group (6 of the 16 groups).
- `q5` merges the launch's own tokens (from the mailbox) into its K / V
  tiles. Their rows go through LDS once; a per-token register reduction
  and layout conversion each cost an LDS round trip and spilled about 70
  registers (q5 took 12 instead of 4 us at 4 rows). The q / k / v polls
  read pairs, one load per pair.
- `q5`'s K / V tiles stay packed in 64-bit words (4 BF16 or 8 FP8 values)
  from the cache gather to LDS, and each column's own token comes from one
  LDS gather and one select per word. A wave's instructions are the time
  here (about 10 ns each with 8 waves a CU): a select per value and token
  of the chain was 512 selects a wave, plus the unpack and repack of 128
  values (the merge took 8.4 instead of 1.3 us at a chain of 4; the QSA
  layer was 9 us slower at 4 rows).
- `m4`'s routing is on the critical path: no routed weight load can issue
  before it. Wave `r` picks row `r`'s top 10 of all 512 keys in inline
  assembly (a DPP wave maximum per rank); the other waves skip it. A row
  split over two waves needed a second merge pass, and the compiler's
  reduction ran on every wave: 1.7 against 0.9 us per routing.
- `m5` loads each chain's scale bytes as one 768-byte run (16-byte loads)
  into LDS before its poll's barrier, then reads each step's bytes there.
  One byte gather per step and chain was two thirds of its memory
  instructions.
- `m5` packs every (row, rank) down projection into chains, 16 per MFMA
  batch (3 batches at 4 rows instead of 4 rows of 16 rank slots), so every
  row's weights are in flight before the poll without register spills.
- The low-rank tasks of the mixer reduce stages (`a1`, `m1`, `f1`) serve
  every row: each reads its 16 columns of the BF16 down projection once. The
  inject logits run one row per task, so the rows' norms run on different
  CTAs.
- The state stages (`p2`, `b3`, `q2` to `q6`) run one task per row and use
  `schedule.row_task`. `q6` stays off C1's CTAs, whose weights stream
  meanwhile: it runs the rows of tasks at once that fit on the other CTAs
  (4 rows of 32 tasks on CTAs 224 to 95), and a task runs the further
  rows' tasks in turn. Each turn costs about 2.7 us: 2 rows of tasks at
  once took 5.5 us longer at 4 rows and 11 us at 8 rows than every row at
  once would.
- The launchers take the lengths, the page tables, and the state pages once a
  request (`[rows // chain]`), and the positions, tokens, and output rows once
  a row. `qsa.Cache.row` and `ple.Step.row` point at the row's request;
  `Cache.length` gives the row's own `L + 1`.
- In a verify, each state stage carries the request's state from token to
  token:
  - `b1` builds each token's conv window from the request's earlier rows.
  - `b3` runs the request's tokens in order. It writes `[k | v | a | b]` of
    each token to the ReplaySSM payload.
  - `p2` and `write_context` read the context of the earlier tokens from
    their rows.
  - `q2`, `q3`, and `q5` read the compression block members, the compressed
    keys, and the K and V of the earlier tokens from their rows. The index key
    goes to TokenSpeed's verify staging, not to the recent ring.
- A launch of `R` rows gives bit for bit the results of `R` one-row launches.
  A verify of `k + 1` tokens gives bit for bit the results of `k + 1` decode
  steps. Draft steps give bit for bit the results of decode steps; only the
  place of the index keys differs. A draft first step's output is its live
  row's decode step output; its prefix launch writes what the verified rows'
  decode steps write, index keys for the accepted rows only. The same holds
  for 12 and 16 verified rows of 3 and 4 requests, with padded requests
  among them: a padded request's rows change nothing outside page 0 and
  nothing before it.

## Weights

`weights.py` packs each layer once, after the weights load, into the
dataclasses that the stages read (`DeltaLayerWeights`, `QsaLayerWeights`).

- The BF16 projections (the mixers, `in_proj_qkvzba`, `qkv_proj`,
  `index_qk_proj`, the output projections, and PLE `kv_proj`) are copied once into the
  GEMV's tile order (`bf16_tiles`): a wave loads 1 KiB of contiguous weights
  per instruction. The copies add about 6.7 GB per GPU for
  Qwen3.8-Flash-Next and 3.3 GB for Qwen4-35B-A3B. The regular path keeps
  its row-major weights for prefill.
- A per-channel FP8 projection (E4M3 rows, an FP32 scale each) is copied
  into the same value order (512 bytes a load) with its scales. `b1`, `q1`
  and `c1` widen its values to BF16 exactly before the MFMA and scale each
  FP32 sum once before the output rounding, the numerics of TokenSpeed's
  FP8-weight decode GEMV (`gluon_gemv_a16w8_gfx950`).
- The shared expert's MXFP4 projections in TokenSpeed's MFMA linear layout
  are already in N16 tile order. `pack_moe` uses them in place and builds
  only their `"n32"` scale cells.
- The routed MXFP4 experts are TokenSpeed's N16 MoE banks (of the W4A4
  kernels, with the top-k before them or folded in), read in place with
  their `"n32"` scales. BF16 experts (`pack_moe_bf16`) are read in
  place, row-major.
- The shared expert's gate and up blocks alternate like the banks' blocks
  (`alternate_gate_up`). Thus every M4 rank reads its weights the same way.
- Each dataclass's `kernel_args()` gives its bundle's fields in order.

## Files

| File | Contents |
|---|---|
| `layer.py` | The plans, the two layer kernels, and their launchers. |
| `dims.py` | The layers' dimensions (`Plan.dims`) and their preconditions. |
| `hc.py` | The hyper-connection mixer stages. |
| `ple.py` | The PLE stages. |
| `gdn.py` | The Gated DeltaNet stages. |
| `qsa.py` | The QSA attention and indexer stages. |
| `out_proj.py` | The output projection and residual combine. |
| `moe.py` | The router and the expert stages, MXFP4 experts. |
| `moe_bf16.py` | The expert stages, BF16 experts. |
| `weights.py` | Host packing of the layer weights. |

## Tests

Tests are in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`:

| Test | Covers |
|---|---|
| `test_qwen4_exp_hc_gfx950.py` | The mixer stages. |
| `test_qwen4_exp_gdn_gfx950.py` | The Gated DeltaNet stages. |
| `test_qwen4_exp_qsa_gfx950.py` | The QSA stages, and the top-k against TokenSpeed's block selection. |
| `test_qwen4_exp_moe_gfx950.py` | The MoE stages and the `"n32"` scales. |
| `test_qwen4_exp_moe_bf16_gfx950.py` | The MoE stages with BF16 experts. |
| `test_qwen4_exp_layer_gfx950.py` | Both layers (with PLE and the final mixer), the one-row input, rows against one-row launches, verify against decode steps, and draft steps against decode steps. |

Each stage test runs a slice of the real plan (`Plan.only`) and compares it
with a torch reference of TokenSpeed's math. The tests run both geometries
(`qwen4_exp_reference.GEOMETRIES`); the layer test also checks that
`prepare_*` refuses dimensions that break a precondition, and that a layer
compiles once per plan across per-step values.

## Benchmark

`tokenspeed-kernel/benchmarks/amd/gfx950/qwen4_exp/monokernel/layer_bench.py`
times one layer launch on one GPU (random weights of the real shapes of
`--geometry`, the caches of requests at given context lengths, decode,
verify or MTP draft rows, cold or warm caches) and prints the stage timeline
with `--trace`.
