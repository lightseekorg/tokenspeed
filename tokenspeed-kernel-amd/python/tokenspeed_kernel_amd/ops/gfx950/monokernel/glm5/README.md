# GLM-5.3 decode monokernel (gfx950)

One persistent launch a TP rank runs the attention of a GLM-5.3 layer, or its
front, for a decode step of 1 to 12 token rows. The design and its invariants
are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md);
the building blocks in [`../README.md`](../README.md).

## Files

| File | Contents |
| --- | --- |
| `dims.py` | `Dims`: the model's sizes on a rank, checked against the tasks' tile sizes. The launch's grid. |
| `tag.py` | The launch counter: the launch's tag and which of a region's two copies it uses. |
| `words.py` | Alternating zero-sentinel words, the hand-off between the stages but for the selection's: layout, store, poll, clear. |
| `wave_lds.py` | Branches and LDS accesses for code that only some waves of a CTA run. |
| `attn_*.py` | The attention, below. |
| `index_topk.py`, `topk_score.py`, `topk_select.py` | The [index selection](../../../README.md#gfx950-dsa-decode-top-k-in-one-launch) of a layer that selects tokens: its launch, the score stage and the select stage. |
| `index_front.py`, `index_proj.py` | The [front](../../../README.md#gfx950-glm-53-indexer-layer-front) of such a layer: its launch, and the stages of the index query and key. |
| `index_select.py` | The [front and the selection](../../../README.md#gfx950-glm-53-indexer-layer-front-with-its-selection) in one launch. |
| `index_plane.py` | The layout of the index-K plane. |

## Hand-offs

Every stage hands its output on as 64-bit words that are zero until they
arrive (`words.py`). The values come back with the poll, the writer waits for
nothing, and there is no flag. Each region has two copies. Launch `n` uses
copy `n & 1` and zeroes the other one, so nothing waits between two launches.
The words from the score stage to the select stage have one copy instead, which
the select stage zeroes after it read them (`topk_select.py`).

`counts` (int32 `[grid]`) holds `n`, one counter a CTA. The launch reads it
and moves it on, so no host value enters a tag. All launches that share `wbuf`
must share `counts`, and all ranks must run the same launches in the same
order. `wbuf` comes from the group's symmetric heap; `peer_table(dims).words`
gives its size, which does not depend on the rows.

## Attention

`launch_gluon_glm5_attn_gfx950`, from the layer's un-normed input `x` (BF16
`[rows, H]`) to the un-normed rows after the attention's all-reduce and
residual (BF16 `[rows, H]`): input norm, latent projections, KV write, sparse
attention over the slots that each row selected, `o_proj`.

**Contract.**

- `slots` is int32 `[rows, 2048]`, a cache slot each, and `lens` the count of
  each row. A slot of -1 inside the count, or any other number that is no slot
  of the cache, attends nothing. What stands past the count is not used.
- The launch writes each row's key (E4M3, 512 normed latents and 64 turned
  position channels) to its slot `locs[row]`, in the regular layout. A row may
  select tokens of its own launch, itself too: their keys reach the core by
  words, not through the cache.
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

- 1 to 12 rows, whole requests of equal length. The tests run 1 to 6, 8 and 12
  rows. Each row count and request length is its own compiled plan
  (`compile_gluon_glm5_attn_gfx950`), and all ranks must have compiled it before
  the first of them launches it.
- TP8 and TP4 (`dims.py`), 256 CTAs of 8 waves, no VGPR spills.
- A cache of 2^32 bytes or more needs 64-bit offsets, which is another binary
  (`attn_core.cache_is_wide`). Triton also loads a cache with other instructions
  when its storage is over 2 GiB, so a timing needs a cache of the served size.

### Tests

`test_glm5_attn_gfx950.py`, on one GPU and on every rank of both sizes: each
stage against FP64 math, rows that attend tokens of their own launch, short
contexts, row counts that change between launches, caches past 2^31 and 2^32
bytes, rows with NaN and infinity, operands next to unmapped pages, chained
launches under graph replay with ranks that start apart, and batch sizes that
must compile nothing.
