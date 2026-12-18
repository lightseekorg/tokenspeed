# Hy4-flash

This recipe serves [tencent/Hy4-flash-FP8](https://huggingface.co/tencent/Hy4-flash-FP8)
(`HYV4FlashForConditionalGeneration`) on NVIDIA Hopper (SM90) GPUs with
optional pinned-host Engram tables and embedded DFly2 speculative decoding.

`Hy4-flash` is a 42-layer multimodal LatentMoE model with a hybrid attention
layout: 30 sliding-window MLA layers (`sliding_window=512`) for local context
and 12 Compressed-DSA layers (4:1 key pooling, top-2048) for global recall,
connected by a 4-stream implicit hyper-connection (iHC) residual backbone. It
includes 3-gram Engram lookup tables on 4 layers, a 27-layer SigLIP2 AnyRes
vision tower with 3D M-RoPE, and an embedded 5-layer DFly2 draft model.

## Before you begin

- Install TokenSpeed from [Get started with TokenSpeed](../guides/getting-started.md).
- Use at least two NVIDIA H20 (SM90) GPUs.
- Get access to `tencent/Hy4-flash-FP8` or download a local checkpoint copy.

## Serve on NVIDIA H20 (SM90)

`tencent/Hy4-flash-FP8` uses `128x128` block-FP8 weights for routed experts and
attention projections in layers 1-41 while keeping layer 0, vision layers,
embeddings, routers, norms, and `lm_head` in BF16. TokenSpeed selects the
`hy4_flash` hybrid attention backend automatically. When GPU memory is tight,
pass `--engram-host-table` to place the Engram lookup tables in pinned host RAM
and `--kv-cache-dtype fp8_e4m3` to expand KV cache capacity.

Run the following command to start a two-GPU H20 (`TP=2`, `EP=2`) server:

```bash
tokenspeed serve tencent/Hy4-flash-FP8 \
  --served-model-name hy4-flash \
  --tensor-parallel-size 2 \
  --ep-size 2 \
  --dtype bfloat16 \
  --engram-host-table \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --chunked-prefill-size 8192 \
  --max-cudagraph-capture-size 32 \
  --disable-prefill-graph \
  --gpu-memory-utilization 0.88 \
  --host 0.0.0.0 \
  --port 8000
```

## Enable DFly2 speculative decoding

To enable the embedded 5-layer DFly2 speculative drafter, pass
`--speculative-algorithm DFLY`. The checkpoint's `block_size=6` proposes five
draft tokens per verification step:

```bash
tokenspeed serve tencent/Hy4-flash-FP8 \
  --served-model-name hy4-flash \
  --tensor-parallel-size 2 \
  --ep-size 2 \
  --dtype bfloat16 \
  --engram-host-table \
  --max-model-len 32768 \
  --max-num-seqs 32 \
  --chunked-prefill-size 8192 \
  --max-cudagraph-capture-size 32 \
  --disable-prefill-graph \
  --gpu-memory-utilization 0.88 \
  --speculative-algorithm DFLY \
  --speculative-num-steps 5 \
  --speculative-num-draft-tokens 6 \
  --host 0.0.0.0 \
  --port 8000
```

### Configuration notes

- `--kv-cache-dtype fp8_e4m3` stores both DSA and SWA-MLA primary KV caches in
  FP8 E4M3 (~1.9x more KV slots per GPU on Hopper). Host L2 prefix caching is
  enabled by default (`--kvstore-size 16` caps the pinned host pool in GiB, and
  `--disable-kvstore` disables it).
- `DFLY` records draft proposal distributions automatically for rejection
  sampling across the `flashinfer`, `triton`, `sonic`, and `greedy` sampling
  backends (including `--speculative-rejection-sample-method block` on
  `flashinfer` or `triton`).
- Image and video inputs are supported in the Python runtime; for text-only
  deployments, you can pass `--language-model-only` to skip loading vision
  weights.

## Verify the server

After the engine registers with the gateway, send a chat completion request to
confirm that the server responds:

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 8
  }'
```
