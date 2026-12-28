# GLM-5.4 kernel benchmarks on gfx950

These cases time what one MI355X runs of GLM-5.4 under an agentic coding load
(InferenceX AgentX). They take the shapes of that load; they do not replay it.
Each is named after its scenario: `c1` and `c4` (1 and 4 concurrent sessions)
use the TP8 recipe with the decode monokernels, `c16` and `c32` the TP8 recipe
with the KV cache split over eight ranks. Both serve MXFP8 weights (E4M3, one
UE8M0 scale per 32 columns), a BF16 KV cache, an `fp8_scaled` Index-K cache and
MTP with three draft tokens.

## Decode

A request decodes 4 rows a step, its three drafts and the current token. Most
sessions wait for a tool or a prefill at any time, so fewer requests decode
together than there are sessions.

| Scenario | Requests | Rows | History | Long history |
|---|---|---|---|---|
| `c1-decode` | 1 | 4 | 332,032 | 480,960 |
| `c4-decode` | 2 | 8 | 206,592 | 526,464 |
| `c4-full-decode` | 4 | 16 | | |
| `c16-decode` | 10 | 40 | 172,864 | 221,184 |
| `c32-decode` | 24 | 96 | 154,944 | 195,968 |

`c4` takes the 90th percentile of the requests that decode together, because
its median equals `c1`. `c4-full-decode` is the largest step the monokernels
serve. Histories are the median and the 90th percentile (`-long`), which only
the index scorers read whole. Every request of a case has the same history.

With the split cache a rank scores its share of the history, and attends its
share of the selected keys for the heads of all ranks (`kvp_size`).

The experts return their weighted route rows (`defer_topk_reduce`): the next
all-reduce sums them. `quantized.json` holds two launches that also quantize
their result for the projection after them: the norms of the query and key/value
latents, and the shared expert's SwiGLU.

`projection.json` holds the BF16 products: the LM head's TP8 shard, the router,
the index key and head weights, and the value projection. Each case uses the
registry mode that serves its shape in the model. The model calls `mm` for all
but the value projection, and `mm` hands the LM head at 4 rows and the index key
to `mv`. When a kernel starts or stops serving such a shape in `mv`, its case
must change its mode. The value projection has the model's memory layout. The
first pass over the layers selects it in the registry; the second calls
`torch.bmm` with the same operands.

The LM head has cases at 4 and 16 rows only. The vendor library serves it from
8 rows up, and at 8, 40 and 96 rows its time differs between two runs of the
same code by more than a useful budget.

## Prefill

One request extends a cached history. Both recipes launch these shapes.

| Case | New tokens | Cached tokens | Index scorer | Attention |
|---|---|---|---|---|
| `small-turn` | 1,792 | 90,112 | 224 rows | 1,792 rows, 8 heads |
| `full-chunk` | 8,192 | 128,000 | 1,024 rows | 1,024 rows, 64 heads |

The ranks split the scorer's rows. From 4,096 rows they also split the rows of
the attention, and each serves the heads of all ranks. The experts and the
projections take all new rows. The rows of an attention case select overlapping
keys, as neighboring tokens do.

## Not covered

- The second pass's attention over its window of recent tokens in prefill.
- What needs more than one GPU: the exchanges between ranks, the kernels that
  merge partials or normalize inside them (with the residual and the quantizer
  for the next projection), whole layers and the server.
- Kernels with a small share of a step, such as the MTP draft's experts, the
  blend between two passes and the activation quantizers.

The expert and monokernel weights are zeros with unit scales: the kernels'
work does not depend on them. GLM-5.3's `dsa_decode_topk` cases have the same
index shape but select another scorer, because GLM-5.4 requires FlashInfer's
tie order.
