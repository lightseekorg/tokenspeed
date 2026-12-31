# GLM-5.3 decode monokernels

This directory holds the GLM-5.3 ops. The design and its invariants are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md),
and the steps to add a model are in the
[Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md). The runtime
seam is `python/tokenspeed/runtime/models/glm5_monokernel.py`, and the gfx950
kernels are in
`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm5/`.

## Parts

A layer's decode step has two parts, the attention and the FFN. In a layer that
selects its slots, the attention has a front of its own. The end of a draft step
is one more part.

| Part | Runs | Layers |
|---|---|---|
| `attention` | The input norm, the latent projections and their norms, the rotary embedding, the KV write, the sparse core, the output projection, its all-reduce and the residual add | The layers that read the slots an earlier layer selected |
| `index_front` | The same up to the KV write, and the indexer's projections with the write of its keys. It returns the queries of the selection and of the sparse core | The layers that select their slots |
| `ffn` | The post-attention norm, the router, the routed and shared MXFP4 experts, their all-reduce and the residual add | The MoE layers |
| `head` | The final norm, the LM head, and each row's token with the largest logit over the ranks | Behind the MTP draft's layer |

After an `index_front`, the regular code selects the slots and runs the sparse
core and the output projection, unless one of the joined launches below does.
The dense MLPs and the attention of the MTP draft keep the regular code in every
forward.

## Joined launches

A joined launch runs two parts, for the hand-over between them, and gives the
results of the two:

| Launch | Joins | Layers |
|---|---|---|
| `layer` | `attention` and `ffn` | The MoE layers that read an earlier layer's slots |
| `index_select` | `index_front` and the selection, for one or two requests of up to 6 rows. For others, and with `--dsa-slot-order sorted`, the regular code selects | The layers that select their slots |
| `layer_back` | The rest of the attention after the selection, and `ffn` | The MoE layers that select their slots |

So a MoE layer runs as one launch, or, if it selects its slots, as an
`index_select` (or a front and the regular selection) and a `layer_back`. A
joined launch is packed from the packed parts and stores no weight again.

## Row counts

`glm5_launch_rows` gives the row counts of each part and each joined launch, by
the ranks of the TP group. The runtime asks it before it packs, and launches
only those that a decode graph of the server has, because a graph's warm-up is
what compiles a launch on every rank. Without graphs (`--enforce-eager`) it
launches all of them, and each compiles at its first step. A joined launch may
serve fewer row counts than its parts, which then launch one by one. At every
other row count, and on as many ranks as a part has no entry for, the part keeps
the regular path. The runtime's test serves requests of 1, 4 and 6 rows.

## The MTP draft

The draft is one MoE layer with launches and launch states of its own, at one
row a request: `ffn` in every draft step, and `head` in the steps whose `ffn`
launched, at TP 8 for one or two requests. The head launch gives tokens and no
logits, so it serves greedy drafts only.

## Boundary

A launch takes and returns complete BF16 rows: every rank holds the same whole
rows, with the residual added and the next norm not applied. The regular
layers' all-reduce returns the same rows as the residual, so a launch after a
regular part needs no other kernel. A regular part after a launch first runs
its RMSNorm. The head launch takes the same rows, and returns them normed, as
the next draft step reads them, with the tokens.

The launch norms the rows after they are rounded to BF16. The regular
all-reduce norms the FP32 sum. So the two paths agree in their math, not bit
for bit.

## Operations

Every launch runs on all ranks of the TP group at once.

| Op | Packs or runs |
|---|---|
| `glm5_launch_rows(...)` | The row counts that a part's launches serve. |
| `prepare_glm5_attention(...)`, `prepare_glm5_index_front(...)`, `prepare_glm5_ffn(...)` | Packs a layer's part once after loading. The weights are read in place, so a part holds no copies. |
| `prepare_glm5_layer(...)`, `prepare_glm5_index_select(...)`, `prepare_glm5_layer_back(...)` | Joins packed parts. |
| `prepare_glm5_head(...)` | Plans the head launch. It keeps no weight: a launch takes the norm's and the head's, because a draft gets its target's head after it is packed. |
| `glm5_<part>_compile(...)` | Compiles the launch of a row count without running it, so that every rank holds its binary before the first launch that waits for the others. The attention's binaries depend on the size of the cache, so the runtime compiles them in the first step of a row count. |
| `glm5_<part>_decode(...)` | Runs a launch. |

The caller allocates one `Glm5LaunchState` for each part and each joined launch,
zeroed, with the sizes in `Glm5Part.sizes`, and keeps it. A launch reads its
number from `counts` and moves it on. The number selects the words that the
launch writes and those that it clears, so no host counter exists and a CUDA
graph can replay the launches. The launches of one kind share the state in all
layers, and every rank must run the same launches on it. Two kinds never share
one: their numbers advance apart.

## Head

The head's math is the regular path's: the RMSNorm rounded to BF16, FP32 sums
of the products with the BF16 weights, logits rounded to BF16, and the lowest
token among equal logits. The sums add up in another order, so a logit can
differ by its rounding. A row whose logits are all NaN gives -1, as the regular
argmax does. A launch takes every row of a shard for a token, so the packing
refuses a vocabulary that is padded to equal shards.
