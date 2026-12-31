# GLM-5.3 decode monokernels

This directory holds the GLM-5.3 ops. The design and its invariants are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md),
and the steps to add a model are in the
[Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md). The runtime
seam is `python/tokenspeed/runtime/models/glm5_monokernel.py`, and the gfx950
kernels are in
`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm5/`.

## Parts

The attention of a layer's decode step launches as one part. In a layer that
selects its slots, the attention has a front of its own.

| Part | Runs | Layers |
|---|---|---|
| `attention` | The input norm, the latent projections and their norms, the rotary embedding, the KV write, the sparse core, the output projection, its all-reduce and the residual add | The layers that read the slots an earlier layer selected |
| `index_front` | The same up to the KV write, and the indexer's projections with the write of its keys. It returns the queries of the selection and of the sparse core | The layers that select their slots |
| `index_select` | `index_front` and the selection in one launch, for one or two requests | The layers that select their slots |

After an `index_front`, the regular code selects the slots. It also runs the
sparse core and the output projection of these layers, and every FFN. An
`index_select` is packed from the packed front and stores no weight again.

## Row counts

`glm5_launch_rows` gives the row counts of each part by the ranks of the TP
group. The runtime asks it before it packs, and launches only those that a
decode graph of the server has, because a graph's warm-up is what compiles a
launch on every rank. Without graphs (`--enforce-eager`) it launches all of them,
and each compiles at its first step. An `index_select` may serve fewer row counts
than the front, which then launches alone. At every other row count, and on as
many ranks as a part has no entry for, the part keeps the regular path. The
runtime's test serves requests of 1, 2, 4 and 6 rows.

## Boundary

A launch takes complete BF16 rows, and the attention's returns them: every rank
holds the same whole rows, with the residual added and the next norm not
applied. The regular layers' all-reduce returns the same rows as the residual,
so a launch after a regular part needs no other kernel. A regular part after a
launch first runs its RMSNorm.

The launch norms the rows after they are rounded to BF16. The regular
all-reduce norms the FP32 sum. So the two paths agree in their math, not bit
for bit.

## Operations

An attention launch runs on all ranks of the TP group at once.

| Op | Packs or runs |
|---|---|
| `glm5_launch_rows(...)` | The row counts that a part's launches serve. |
| `prepare_glm5_attention(...)`, `prepare_glm5_index_front(...)` | Packs a layer's part once after loading. The weights are read in place, so a part holds no copies. |
| `prepare_glm5_index_select(...)` | Joins a packed front with the selection. |
| `glm5_<part>_compile(...)` | Compiles the launch of a row count without running it, so that every rank holds its binary before the first launch that waits for the others. The binaries depend on the size of the cache, so the runtime compiles them in the first step of a row count. |
| `glm5_<part>_decode(...)` | Runs a launch. |

The caller allocates one `Glm5LaunchState` for each part, zeroed, with the sizes
in `Glm5Part.sizes`, and keeps it. A launch reads its number from `counts` and
moves it on. The number selects the words that the launch writes and those that
it clears, so no host counter exists and a CUDA graph can replay the launches.
The launches of one part share the state in all layers, and every rank must run
the same launches on it. Two parts never share one: their numbers advance apart.
