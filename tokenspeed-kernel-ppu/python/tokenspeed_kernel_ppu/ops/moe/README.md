# T-HEAD PPU experts

The shared registry binds the weight broker, workspace region and DeepEP
dispatcher. The PPU package owns SDK initialization, expert execution and
symmetric buffer reuse across layers.

- Local `deep_gemm` supports BF16 and MXFP4 experts with precomputed top-k
  IDs. The PPU package maps off-shard routes to -1 and returns either a
  weighted sum or sorted rows with an inverse map. The caller reduces partial
  results across EP ranks.
- With `--all2all-backend deepep`, the server resolves `--moe-backend auto`
  to `deep_gemm` for BF16 and MXFP4 experts. The draft inherits this choice
  unless explicitly configured. Normal dispatch uses variable-sized batches and
  the PPU experts apply the route weights. Low-latency dispatch uses masked
  grouped GEMMs and the dispatcher applies weights during combine.
  `--deepep-mode auto` selects the dispatch mode per round.
- `--moe-backend mega_moe` uses native DeepGEMM dispatch and combine for
  MXFP4 experts. Use MoE TP1, scattered rows and `--all2all-backend none`.
  Every rank participates, including those without local rows. The PPU
  package masks graph padding and warms each symmetric buffer once.

Both communication backends require memory saving to be disabled.

## BF16 routing on PPU

For 1–256 tokens, 129–256 experts and a renormalized top-k of 5–8,
`compact_softmax_topk_kernel` packs the ordered BF16 score and expert tie-breaker
into a 32-bit key. It reloads the selected logits for FP32 normalization.
Other shapes and full-softmax routing keep the 64-bit key.

## FP8 projections

The PPU DeepGEMM backend takes E4M3 operands with FP32 per-token activation
scales and per-channel weight scales and returns BF16. The PPU package
selects the launch for aligned 2048-wide BF16 rows and adapts the inputs to
DeepGEMM. Other layouts keep the portable quantizer's launch settings.
