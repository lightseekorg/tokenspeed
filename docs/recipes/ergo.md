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
1, 16, 31, 46 and 61 into the context for five causal GQA layers with a
32,768-token window. A rank-256 Markov head conditions each proposal on the
previous token. Fixed-width verification uses all eight proposals.
When serving the full 1,048,576-token context, both target and draft rotary
tables also cover the positions visited by speculative lookahead at the limit.
