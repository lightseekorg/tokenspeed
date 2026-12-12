# Amazon Ergo

## Target checkpoints

Amazon publishes the same 64-layer text model with MXFP4 routed expert weights
(`Amazon-FMR/Ergo`, 626 GB) and BF16 routed expert weights
(`Amazon-FMR/Ergo-bf16`, 2.22 TB). Both use BF16 attention and dense
projections and an FP32 residual stream. Every fourth layer attends to the
full history. The other layers use interleaved RoPE and a 512-token window.
[MXFP4 checkpoint](https://huggingface.co/Amazon-FMR/Ergo) ·
[BF16 checkpoint](https://huggingface.co/Amazon-FMR/Ergo-bf16)

For an eight-B200 node, start the MXFP4 target with tensor-parallel attention
and eight-way expert parallelism. This example sets a 16K serving limit.

```shell
ts serve Amazon-FMR/Ergo \
  --served-model-name ergo \
  --tensor-parallel-size 8 --expert-parallel-size 8 \
  --dtype bfloat16 --kv-cache-dtype auto --attention-backend trtllm \
  --max-model-len 16384 --max-total-tokens 32768 \
  --max-num-seqs 8 --chunked-prefill-size 256
```

A local snapshot directory also works as the model argument. SMG selects
Ergo's Symphony parser from the checkpoint configuration. For BF16, use
`Amazon-FMR/Ergo-bf16` on a deployment with enough aggregate device memory
for 2.22 TB of weights plus KV cache and execution workspace.

## DSpark speculative decoding

To attach Amazon's BF16 drafter to either Ergo target, add these flags to the
target's serve command.
[DSpark checkpoint](https://huggingface.co/Amazon-FMR/Ergo-dspark)

```shell
--speculative-algorithm DSPARK \
--speculative-draft-model-path Amazon-FMR/Ergo-dspark
```

TokenSpeed reads the eight-token draft width from the checkpoint and verifies
nine tokens per request, including the anchor. The drafter shares the target's
embedding and vocabulary head. It projects the residual after target layers
1, 16, 31, 46, and 61 into the context for five causal GQA layers with a
32,768-token window. A rank-256 Markov head conditions each proposal on the
previous token. Fixed-width verification uses all eight proposals.

In the default numerical mode, one-row target decoding and nine-row target
verification can produce different logits at the same token prefix. This
can change the candidate set for top-k sampling. Compare runs at the same
batch layout, prefix-cache state, and verification width when investigating
individual token scores.

## Serving at the context limit

When serving the full 1,048,576-token context, both target and draft rotary
tables also cover the positions visited by speculative lookahead at the limit.

For a near-limit request on eight B200 GPUs, use the following values in
place of the 16K example's length, capacity, batch, and prefill settings.

```shell
--max-model-len 1048576 --max-total-tokens 1310720 \
--max-num-seqs 8 --chunked-prefill-size 8192
```

With both the target alone and DSpark, a 1,048,567-token prompt with an
eight-token output budget retrieved a key from the start of the prompt and
terminated on the turn-stop token. A repeated request reused 1,048,512 tokens.

## GSM8K validation

On eight B200 GPUs, the MXFP4 target answered 1,263 of 1,319 GSM8K test
questions correctly (95.75%). Attaching DSpark gave 1,272 correct (96.44%).
The independent SGLang run scored 1,267 (96.06%) on the same MXFP4 weights.
All three runs used identical prompt token IDs, four examples per prompt,
greedy decoding, thinking disabled, and a 1,024-token output cap.

The Ergo EvalScope jobs in `test/ci/eval/` pin the checkpoints, dataset
revision, evaluation package, and generation settings. On 16 GB200 GPUs across
four nodes, the BF16 target scored 95.9% and the target with DSpark scored
95.8% on the same test split.
