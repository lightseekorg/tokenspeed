# GLM-5.3-Flash decode monokernel (gfx950)

One persistent launch a TP rank runs the FFN half of a GLM-5.3-Flash MoE
layer (layers 3-44) for a decode step of 1 to 48 token rows, or of a dense
layer (layers 0-2) for 1 to 16 rows: from the attention sublayer's
unreduced `o_proj` output to the layer's output streams, and with a tail to
the next layer's attention input (before a DSA layer, to its attention
front's outputs). Attention TP equals MoE and dense TP (2 or 4 ranks), MoE
EP 1, MXFP4 routed and shared experts (the regular A4W4 path's N16 banks,
read in place), and block-FP8 dense MLPs (read in place). The design and
its invariants are in [`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md);
the building blocks in [`../README.md`](../README.md). The runtime seam
(`python/tokenspeed/runtime/models/glm53_flash_monokernel.py`) launches it
for steps of up to 12 rows: at 24 rows the regular kernels' expert phase
streams the weights faster (about 4.9 TB/s against 4.3-4.6 on MI350X), and
the regular path keeps those steps.

## Contract

- In: this rank's BF16 attention partial `[rows, H]`, the BF16 streams
  entering the layer `[rows, 4, H]`, the attention sublayer's FP32 post
  `[rows, 4]` and comb `[rows, 4, 4]` (`[input stream, output stream]`).
- Out: the streams after the FFN sublayer's post `[rows, 4, H]` (the regular
  layer's output); the FFN sublayer's mixes; with a tail the next layer's
  attention mixes (post, comb), its normed BF16 input and that input's
  group-128 E4M3 codes and FP32 scales (`mhc_pre_fp8_group128`'s form).
- Workspaces (ordinary device memory, written through and read past the
  caches within the launch): the MoE input's MXFP4 rows, the experts'
  intermediates and route rows, and the expert tasks' ticket counter (0
  between launches); a dense layer's launch keeps its input codes and
  SwiGLU rows in the route rows' memory.
- The launch keeps no per-request state: a verify's rows are plain rows
  (`chain` 1), and padding rows are harmless.
- The mailbox tag is `step * 64 + layer + 1`; the peer regions' copy is the
  launch's parity, which alternates launch by launch within a step. Every
  plan, dense or MoE, lays the mailbox out alike. A step launches all 45
  layers, an odd count: its last launch and the next step's first take the
  same copy, and the regular collectives between them (the embedding's
  all-reduce, the logits' gather) keep the ranks within one launch.

## Stages

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `aput` | `seam.py` | H / 32 | This rank's attention partial for every rank. |
| `seam` | `seam.py` | H / 32 | The ranks' partials folded in rank order, the attention post (res'), partial sums of the 24 FFN mixes and res'^2. |
| `ent` | `entry.py` | a row | The FFN mixes (sigmoid, softmax, 20 Sinkhorn steps) on lane-local 4x4 tiles, the collapse, the norm, the MoE input as BF16 words (for the router) and MXFP4 (the A4W4 prep's quantizer and layout); a dense layer's input as group-128 E4M3 codes. |
| `router` | `router.py` | (H / K) x 3 | The gate times the MoE input: one MFMA chain a 512-wide (256 past 24 rows) K slice, the regular router's partial layout. |
| `topk` | `router.py` | a row | The regular router's routing (sigmoid, bias, grouped top 8, BF16 weights). |
| `up` | `experts.py` | units x I / 128 | A unit's (up to 16 picks of one expert) gate/up chain, SwiGLU (limit 10), MXFP4 requant. |
| `down` | `experts.py` | units x H / 1024 | A unit's down chain over four 256-column tiles, BF16 route rows. |
| `cmb` | `experts.py` | rows x H / 256 | The combine (slot-order FMA, + shared), this rank's MoE partial for every rank. |
| `dup` | `dense.py` | 2 I / span | A dense layer's: an FP8 tile of interleaved gate and up rows at the regular GEMM's K split, the clamped SwiGLU, BF16 rows (in place of `router` .. `cmb`). |
| `ddn` | `dense.py` | H / 64 | The SwiGLU rows' group-128 codes, two FP8 tiles of `down_proj`, this rank's partial for every rank (as the combine's). |
| `join` | `seam.py` | H / 32 (seam's CTAs) | The FFN partials folded in rank order, the FFN post (the output streams); with a tail the next mixes' partial sums. |
| `ent2` | `entry.py` | a row | With a tail: the next layer's attention mixes, normed input and E4M3 codes. |
| `dqa` | `dsa.py` | qkv / 32 | With a DSA tail: two 16-column FP8 tiles of the next layer's fused `q_a \| kv_a` projection of ent2's codes, and their rows' sums of squares. |
| `dik` | `dsa.py` | 288 / 32 | Two BF16 tiles of the indexer's `wk \| weights_proj` and pool gate of ent2's rows. |
| `dqb` | `dsa.py` | q_width / 64 | The q latent's norm and codes (from dqa's sums), then four FP8 tiles of `q_b`. |
| `diq` | `dsa.py` | 4096 / 64 | The q latent's norm (BF16), then four BF16 tiles of the indexer's `wq_b`. |
| `dqn` | `dsa.py` | a row | The kv latent's norm into the MLA cache at the row's location (and the q latent's, for the tests). |
| `dap` | `dsa.py` | a request | The key's LayerNorm and the request's KPool append: ring rows and the pools its tokens complete. |
| `dih` | `dsa.py` | index heads | A head's index query through its Hadamard transform. |
| `dabs` | `dsa.py` | heads x kv_lora / 32 | Two BF16 tiles of a head's absorbed query (`q_nope` times `w_kc`), as E4M3: the sparse core's query. |

Every CTA builds the launch's units from the routes once (`pick_table`): the
shared expert's units first, then the routed experts' in ascending expert
order, an expert's picks in row order, 16 a unit. The table is three LDS
passes (row masks by atomic OR, the units' prefix sum within each wave, each
pick's place from its rank), and the routes' poll also waits for the rows' MoE
input flags, so an up task issues its loads at once. The up and down tasks
are tickets, all up tasks first: a CTA starts with ticket `program_id` and
draws the next from a counter (`ExpertOps.queue`, reset by the CTA that draws
the last ticket), so the expert phase ends together whatever the unit count.

A DSA tail (`ffn_plan(..., dsa_dims)`, before a DSA layer) runs that
layer's attention front: from ent2's codes to the sparse core's E4M3 query
and the indexer's rotated query, head weights and key, writing the layer's
latent rows into its MLA cache and its tokens into its KPool (the tail ring
and the pools they complete). The layer's top-k selection, sparse core and
`o_proj` run with the regular code between the launches. A task that reads
a normed latent normalizes it itself from dqa's per-task sums of squares,
added in one fixed order (`_row_rstd`), so every reader gets the same bits
and none waits on a norm stage. The caches' strides and bounds are a
namedtuple that never specializes the binary (`dsa.CacheScalars`): the
launch compiles ahead, before the caches exist. Bench (MI350X, 16 cold
layers): the tail adds 19 us to a launch at 6 rows and 31 us at 12.

A dense layer's plan (`ffn_plan(..., dense_dims)`) runs `dup` and `ddn`
between the entry and the join. The regular decode GEMM's tile depends on
the rows and on whether it quantizes BF16 rows itself (below the rows from
which the regular path's producers quantize): `dense.dense_dims` reads its
K split for both projections at the plan's rows (8 waves at 6 rows, 4 at 12
for `gate_up_proj`; 4 for `down_proj`), and the tiles take it, so each
column adds in the regular order. A dup tile interleaves the gate and up
rows of its columns, so each SwiGLU pair comes out of one tile. The gate/up
tasks sit past the entries' CTAs and on the seam's first CTAs, the down
tasks on the seam's other CTAs (`BASES`). Bench (MI350X, 16 cold layers a
CUDA graph, TP4), against the regular dense FFN half and the next layer's
pre-mapping (two Iris all-reduces with the post, the pre-mapping, the FP8
GEMMs and the SwiGLU, then the next pre-mapping):

| Rows | Regular | Launch with a tail | With a DSA tail |
| --- | --- | --- | --- |
| 6 | 58 us | 40 us | 61 us |
| 12 | 65 us | 44 us | 73 us |

## Exchanges

Up to 2 rows the partials travel as tagged pairs put into every rank. Past
them the attention partials (aput to seam) go as words into the producer's
own copy of the peer region, in chunks of 8 rows task-major
(`seam.chunk_word`, so a consumer reads 512 contiguous bytes a chunk and
rank), under a flag in every rank's copy; the consumers poll their flags and
pull the words with `.cg` loads (as the Iris all-reduce reads a peer's
payload). The FFN partials (a MoE layer's cmb, or a dense layer's ddn, to
the join) go as zero-sentinel words into every rank's `mpz`, a fixed peer
region (`seam.fixed`, `seam.mpz_word`; the rules are "Zero-sentinel words"
in [`../README.md`](../README.md)): a combine or ddn task stores them and
moves on, and a join task polls its words in its own copy, one word a lane,
and zeroes them once the CTA has them (each word has one join task). A
producer may store into a rank's one copy because it waited for every
rank's part of the launch: every seam task polls every rank's attention
partial, and the combine waits on the seam through the entries, the router
and the experts, a ddn task through every dup task and every row's entry.
The aput, the launch's first stage, waited for nothing yet, so the
attention partials keep their flags. `mpz` has one copy, at one offset in
every plan, so the peer copies' parity (and a step's odd count of launches)
does not concern it. On MI350X this cuts the cmb-to-join hop from about 5
to 3.5 us at 6 rows, and a dense layer's launch by about 2.7 us at 6 and 12
rows. Waits that span stages poll with one wave
(`pre_poll`, `poll_waves`): every wave of many CTAs polling floods the memory
the producers' stores and the peers' flags land in.

## Numerics

The fold, both posts, the routing, every route row, the combine and the MoE
fold equal the regular kernels bit for bit (the routing is compared up to 32
rows, the fused router's limit). The mixes'
projections and the norms' sums of squares add in another order (within FP32
rounding; the normed inputs within two BF16 steps of the regular
pre-mapping's). A dense layer's input codes equal the FP8 pre-mapping's
on the same input (ent2's quantizer), and its gate/up rows, SwiGLU rows and
partial equal the regular FP8 decode GEMMs, `silu_and_mul` and the fused
SwiGLU quantizer on the same input, bit for bit. A DSA tail's FP8
projections (`q_a | kv_a`, `q_b`), the indexer query's GEMV and its Hadamard transform equal the regular kernels
bit for bit on the same inputs; its latent norms sum in another order
(within a BF16 step), its key LayerNorm and KPool pools are the regular
arithmetic in another order (within a BF16 step and an E4M3 step), and the
projections the regular path runs on hipBLASLt (the indexer key, weights and
gate, the absorbed query) are the decode GEMV's tile (within a BF16 step of
hipBLASLt, the query within an E4M3 step). On one row the regular indexer
query runs the GEMV's FMA tile, which `diq` does not reproduce: a DSA tail
refuses one row (`dsa.check`), and a one-request plain-decode step keeps the
regular path.

## Tests

`tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_glm53_flash_ffn_gfx950.py`:
the whole launch on four ranks against the regular kernels at 1 to 48 rows
(with and without a tail, and with every row alike), a row of an R-row launch
against a one-row launch bit for bit, no compile on a second launch, and the
plans (one mailbox layout, `mpz` at one offset, 32-bit byte offsets);
every launch leaves the ticket counter at 0 and `mpz` zeroed, a dense
layer's too. A dense layer's launch against the regular kernels at
1, 4, 6, 8 and 12 rows (each K split of the regular GEMM, with and without
a tail, and with a DSA tail at 6 and 12)
(`test_glm53_flash_dense_ffn_launch`). The DSA tail against the FP8 decode
GEMM,
`rmsnorm_fused_parallel`, the decode GEMV and Hadamard, torch's matmuls and
LayerNorm and the KPool append at one and two MTP-5 requests, three MTP-3
requests and two and twelve plain-decode requests, on an index plane viewed as serving views it, with the caches'
geometry changing between the two launches (no compile)
(`test_glm53_flash_ffn_dsa_tail`).
`test/runtime/distributed/test_glm53_flash_monokernel_memory.py` runs a
dense layer's launch and a DSA-tail launch through the registered op across
memory release cycles.
