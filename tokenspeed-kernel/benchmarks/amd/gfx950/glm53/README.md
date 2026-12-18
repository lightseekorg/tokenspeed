# GLM-5.3 kernel benchmarks on gfx950

These cases use the shapes of GLM-5.3 (`amd/GLM-5.3-Quark-MXFP4-AttnFP8`) as
TokenSpeed serves it on MI355X for the InferenceX AgentX agentic-coding
workload: attention and MoE TP4 or TP8 (EP1), dynamic-MXFP4 (A4W4) routed
experts, shared expert and dense MLPs, FP8 128x128 block-scaled attention
projections, an FP8 KV cache, an `fp8_scaled` Index-K cache, MTP with three
draft tokens and 8192-token chunked prefill.

## Model shapes

- Hidden size 6144; 256 routed experts, top-8, one shared expert, MoE
  intermediate size 2048 (512 per rank at TP4, 256 at TP8).
- 64 attention heads (16 per rank at TP4, 8 at TP8), q LoRA rank 2048, KV
  LoRA rank 512, 192 no-RoPE and 64 RoPE query/key dimensions, 256 value
  dimensions.
- DSA indexer: 32 heads of 128, top-2048 tokens, 64-token pages.

## Rows per step

A decode step verifies each running request's three drafts plus its current
token, 4 rows a request: 1, 4, 8 and 16 requests give 4, 16, 32 and 64 rows.
Prefill runs 8192-token chunks; extends of 512 and 2048 uncached tokens bracket
the corpus's median turn of about 1,600 tokens. Decode contexts use the
corpus's output-weighted median of 217,344 tokens, and extends start from a
131,072-token prefix.

## Sparse prefill attention

The `dsa_prefill` cases follow AgentX's prefill forwards at TP4 and TP8:
cold 8192-token chunks (a first turn), extends of 2048 and 8192 tokens over a
cached prefix (almost every turn extends one, and most prefill tokens run in
full chunks), and appended turns of 64 and 256 tokens (about one forward in
seven is under 512 tokens). The sparse cores read only the selected keys, so
one prefix length serves: a 262,144-token prefix times within noise of the
131,072-token one.

Each case names how the generator fills the rows' top-2048 (`selection`):

- `overlapping` stands in for the indexer as served. Consecutive rows share
  most of their keys, and distant rows drift apart: the union of 2, 4, 8 and
  64 consecutive rows is about 1.10, 1.20, 1.30 and 2 times one row, against
  1.09-1.14, 1.18-1.29 and 1.27-1.45 for 2, 4 and 8 rows of GLM-5.3's
  indexer on real text. Rows favour the first tokens (sinks), recent tokens
  and spans of nearby tokens, list their keys in position order, and reach
  them through a shuffled table of 64-token pages. A row that sees at most
  2048 tokens selects all of them.
- `strided` spreads each row's keys over its history as an arithmetic
  progression, at slot = position. Adjacent rows share 1-2% of their keys:
  `tp4-extend-strided-float8` keeps this worst case for a core that shares
  keys between rows.

## Coverage

GLM-5.3-Flash (`glm53_flash`) already times the kernels both models run at the
same specialization: the FP8 block-scaled attention projections
(`gluon_mm_fp8_blockscale_gfx950`, through both its decode and general
launchers) and the router's biased sigmoid top-k
(`gluon_sigmoid_bias_topk_gfx950`). The BF16 router projection selects
`torch_mm`, which other models time.

This directory adds what GLM-5.3-Flash does not run:

- MoE: the dynamic-MXFP4 experts at GLM-5.3's width. TP8 selects
  `gluon_mxfp4_a4w4_moe_apply_gfx950`, whose decode stage 1 streams these wide
  experts' weights; TP4 selects
  `gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply`. GLM-5.3-Flash's experts
  are FP8.
- Shared expert: its MXFP4 gate/up and down projections
  (`gluon_mxfp4_linear_gfx950`).
- FP8 block-scaled attention projections at GLM-5.3's widths: fused q_a/kv_a
  (2688 x 6144), o_proj (6144 x 4096 at TP4, 6144 x 2048 at TP8), q_b and the
  indexer wq_b (4096 x 2048 at TP4) and q_b at TP8 (2048 x 2048). Their
  launches are tuned per shape (the moderate-M kernel's table, and K-split
  256x256 tiles and whole-wave row bands of the general kernel), which
  GLM-5.3-Flash's widths never select.
- DSA: the sparse decode and prefill cores over the FP8 cache with the 64-dim
  RoPE tail, which compiles other kernels than GLM-5.3-Flash's RoPE-free
  latent; and the indexer's decode top-k over `fp8_scaled` Index-K pages with
  BF16 queries (`gluon_dsa_decode_topk_standard_gfx950`), where GLM-5.3-Flash
  scores KPool-pooled keys.

Not covered yet: the indexer's prefill top-k and Index-K write, the MLA RoPE
and KV write, the three dense MLP layers (the same MXFP4 linear at a larger
width), and the residual all-reduce and RMSNorm, which TP serving fuses into a
multi-rank collective that this single-GPU suite does not time.
