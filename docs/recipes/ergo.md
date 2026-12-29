# Amazon Ergo

This recipe serves Amazon Ergo with MXFP4 or BF16 routed experts and an
optional DSpark drafter. It has no command builder.

Both checkpoints hold the same 64-layer text model with BF16 attention and
dense projections and an FP32 residual stream. Every fourth layer attends to
the full history. The other layers use interleaved RoPE and a 512-token
window.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Get access to one of the target checkpoints:
  - [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo): MXFP4 routed
    experts, 626 GB.
  - [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16):
    BF16 routed experts, 2.22 TB.
- For speculative decoding, get access to the
  [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)
  drafter.
- Use eight B200 GPUs for the MXFP4 target. The BF16 target needs enough
  aggregate device memory for 2.22 TB of weights plus the KV cache and
  execution workspace.

## Launch the server

Start the MXFP4 target with tensor-parallel attention and eight-way expert
parallelism. This command sets a 16K serving limit:

```shell
ts serve Amazon-FMR/Ergo \
  --served-model-name ergo \
  --tensor-parallel-size 8 --expert-parallel-size 8 \
  --dtype bfloat16 --kv-cache-dtype auto --attention-backend trtllm \
  --max-model-len 16384 --max-total-tokens 32768 \
  --max-num-seqs 8 --chunked-prefill-size 256
```

For the BF16 target, replace `Amazon-FMR/Ergo` with `Amazon-FMR/Ergo-bf16`.
SMG selects Ergo's Symphony parser from the checkpoint configuration. To
verify the server, see [Use the builder](models.md#use-the-builder).

## Add DSpark speculative decoding

To attach the BF16 drafter to either target, add these flags to the launch
command:

```shell
--speculative-algorithm DSPARK \
--speculative-draft-model-path Amazon-FMR/Ergo-dspark
```

TokenSpeed reads the eight-token draft width from the checkpoint and verifies
nine tokens per request, including the anchor. The drafter shares the
target's embedding and vocabulary head.

In the default numerical mode, one-row target decoding and nine-row target
verification can produce different logits at the same token prefix, which can
change the candidate set for top-k sampling. When you compare individual
token scores, compare runs at the same batch layout, prefix-cache state, and
verification width.

## Serve the full context

To serve the full 1,048,576-token context on eight B200 GPUs, replace the
length, capacity, batch, and prefill settings of the launch command with the
following values:

```shell
--max-model-len 1048576 --max-total-tokens 1310720 \
--max-num-seqs 8 --chunked-prefill-size 8192
```

The target and draft rotary tables also cover the positions that speculative
lookahead visits at the limit. With and without DSpark, a 1,048,567-token
prompt with an eight-token output budget retrieved a key from the start of
the prompt and stopped on the turn-stop token. A repeated request reused
1,048,512 tokens.

## Validation

On eight B200 GPUs, the MXFP4 target answered 1,263 of 1,319 GSM8K test
questions correctly (95.75%), and 1,272 (96.44%) with DSpark. An independent
SGLang run scored 1,267 (96.06%) on the same weights. All three runs used
identical prompt token IDs, four examples per prompt, greedy decoding,
thinking disabled, and a 1,024-token output cap.

The Ergo EvalScope jobs in `test/ci/eval/` pin the checkpoints, dataset
revision, evaluation package, and generation settings. On 16 GB200 GPUs
across four nodes, the BF16 target scored 95.9% and the target with DSpark
scored 95.8% on the same test split.
