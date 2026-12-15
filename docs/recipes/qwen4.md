<a id="qwen4"></a>
# Qwen4

Serve Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with MXFP4 weights
on AMD.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md) and
  make the `ts` command available.
- Make the `curl` command available for the readiness checks.
- Use a TokenSpeed build that supports Qwen4 mixture-of-experts (MoE) models.
  The NVIDIA commands also require NVFP4 key-value (KV) cache support.
- Use a checkpoint with QSA in both the target model and its multi-token
  prediction (MTP) head.
- Provide one of the following supported GPUs:
  - One NVIDIA Blackwell or Hopper GPU for FP8 or BF16 weights.
  - One AMD MI350X or MI355X (`gfx950`) GPU for MXFP4 weights.

TokenSpeed enables Host KVStore by default.

## Launch the server

Select your hardware and a configuration. The builder prints the launch
command and the request that verifies the server. Hardware without a command
for this model is unavailable.

<RecipeBuilder :models="['qwen4']" />

The readiness request returns HTTP `200 OK` after the engine registers with
the gateway. If you changed the server's port, replace `8000` with that port.

## Serve FP8 weights

The FP8 command uses the `flashinfer_trtllm` MoE backend, which requires
Blackwell. On Hopper, replace `--moe-backend flashinfer_trtllm` with
`--moe-backend flashinfer_cutlass` in the command.

To use a local checkpoint, replace `Qwen/Qwen4-35B-A3B-FP8` with the directory
containing the FP8 checkpoint.

## Serve BF16 weights

The BF16 command uses the `flashinfer_cutlass` MoE backend. To use a local
checkpoint, replace `Qwen/Qwen4-35B-A3B` with the directory containing the BF16
checkpoint.

## Serve on AMD

Before you launch the server on an AMD MI350X or MI355X (`gfx950`) GPU, prepare
the MXFP4 checkpoint:

1. Quantize the routed and shared experts to MXFP4 with AMD Quark, using the
   same quantization layout as the
   [Qwen3.8 Flash Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
   Keep the rest of the checkpoint, including the MTP layer, in BF16.
2. In the launch command, replace `/path/to/Qwen4-35B-A3B-Quark-MXFP4` with the
   directory containing the AMD Quark MXFP4 checkpoint.

To serve the MXFP4-AttnFP8-PLEFP8 checkpoint instead, follow
[Choose a checkpoint](#choose-a-checkpoint).

The command starts one replica on the GPU with `--tensor-parallel-size 1`. The
draft quantization flags change only the draft steps: the FP8 LM head copy and
MXFP4 draft experts. They don't change the target's verify.

### Choose a checkpoint

AMD MI350X and MI355X (`gfx950`) serve two AMD Quark checkpoint layouts. The
Qwen3.8 Flash Next recipes make both, and they apply unchanged to the Qwen4
MoE layout:

- MXFP4: routed and shared experts in MXFP4 with dynamic MXFP4 activations,
  everything else in BF16 (the `amd/Qwen3.8-Flash-Next-Quark-MXFP4` script).
  The preparation steps above make this checkpoint.
- MXFP4-AttnFP8-PLEFP8: also FP8 attention and linear-attention projections,
  MXFP4 MTP experts and a per-tensor FP8 PLE table with one scale for all
  shards (the `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` script).
  To serve it, change the preparation steps as follows:

  1. In step 1 of the preparation steps above, quantize with this layout
     instead. The MTP experts are then
     MXFP4, not BF16.
  2. In step 2 of the preparation steps above, use the directory that
     contains this checkpoint.
  3. Remove `--speculative-draft-moe-quantization mxfp4` from the launch
     command. The server refuses the flag for this checkpoint.

### Tune one GPU

The launch command above serves one GPU at TP1. The following notes tune it:

- The gateway reads the conventional tokenizer and Jinja chat template that
  the checkpoint ships under `tokenizer-compat/`. The conventional tokenizer
  can produce different token IDs than the reference encoder when user text
  contains control-token-like strings such as `<think>`.
- `--speculative-draft-moe-quantization mxfp4` applies to the MXFP4 checkpoint
  only: the MXFP4-AttnFP8-PLEFP8 checkpoint already holds MXFP4 MTP experts,
  and the flag is refused for it.
- Keep ReplaySSM, the default: `--disable-replay-ssm` decodes slower here.
- `--max-model-len 1048564` serves the checkpoint's full 1,048,576 positions
  with MTP: speculative verify may write 3 verify widths (12 positions) past a
  request's context, and the RoPE table holds 1,048,576 positions, so the
  limit is the table minus that pad. `--max-model-len 1048576` starts with a
  warning that the pad indexes past the table (reads of a finished request's
  dead KV only). The limit does not change decode speed.
- Three draft steps are the fastest MTP depth here at 1 to 64 concurrent
  requests; 2 steps are a few percent slower and 4 or 5 steps 10% to 20%
  slower. `--speculative-eagle-topk` above 1 is not supported: these
  backends have no tree verify.
- Add `--sampling-backend triton` to apply request temperature, top-p and
  top-k: without it AMD defaults to greedy sampling. It adds about 0.3 to
  0.5 ms to the decode cycle, and sampled drafts are accepted a little less
  often.
- Many short requests make prefill rounds, which pause every running decode,
  a large share of the time. `--prefill-decode-interval 4` admits new requests
  every fourth decode round instead: about 5% more throughput at 32 and 64
  concurrent requests for a two to three times longer p95 time to first
  token, and no gain at 8 or 16.
- When several short requests arrive together, add
  `--prefill-graph-capture-batch-sizes 4 8 16 32`: a prefill round of 8 or 16
  requests then replays one graph instead of taking eager breaks, about 15 ms
  less time to first token for 100-token prompts, at no throughput cost.
- Prefill CUDA graphs run the 30 GDN layers and the PLE layer inside the graph
  for a prefill round of up to 4 requests (the default
  `--prefill-graph-capture-batch-sizes`) that fits its token bucket with one
  padding token per unused request slot; on buckets up to 4096 tokens the QSA
  indexer and the full-attention layers run inside it too, so a short prefill
  replays one graph. Startup captures every prefill bucket a second time for
  this, about 20 s more and about 4 GB more graph memory, taken from the KV
  cache. A round of more requests, a mixed round, or one over the largest
  bucket runs these layers at eager breaks. The MTP draft's extend round runs
  its indexer and attention inside its decode-step graphs.
- `--decode-monokernel` runs each target layer of a decode step of one or
  two requests (the 3-step MTP verify of 4 or 8 rows) as one gfx950 launch,
  using the Qwen4-Exp monokernels at this checkpoint's dimensions (both
  checkpoints). The flag runs the MTP draft layer of a draft step of up to 8
  requests the same way.
  One request decodes about 30% faster (a 3.5 instead of 4.7 ms cycle), two
  about 5% faster, four to eight 1% to 3% faster; larger batches keep the
  regular path. Keep `--speculative-draft-moe-quantization mxfp4` with it on the
  MXFP4 checkpoint: the draft's monokernel reads the MXFP4 routed and shared
  experts.
- `--kv-cache-dtype fp8_e4m3` halves the attention KV cache, which bounds
  how many long requests fit: at TP1 it serves 64 requests of 128K tokens,
  16 of 512K and 12 of 1M (BF16: 56, 14 and 6), with decode cycles equal or
  up to 5% shorter at 60K tokens and more (the sparse attention reads half
  the bytes). GSM8K accuracy and long-context retrieval are unchanged.
- The host KV cache, state checkpoint and PLE options of the
  [Qwen3.8 Flash Next AMD recipe](qwen3-8-flash-next.md#start-on-amd) apply
  unchanged.

### Serve several GPUs in one server

The checkpoint fits on one MI350X, so make every GPU a full replica. Each GPU
then runs one attention-DP rank, and no layer is split across the GPUs. Add
the following flags to the one-GPU flags:

```bash
    --data-parallel-size <GPU_COUNT> \
    --moe-tp-size 1 \
    --ple-table-layout attn_tp_sharded \
    --max-num-seqs <TOTAL_REQUESTS> \
    --max-cudagraph-capture-size <REQUESTS_PER_GPU>
```

Replace the following:

- `<GPU_COUNT>`: the number of GPUs. Each GPU runs one replica.
- `<REQUESTS_PER_GPU>`: the number of concurrent requests that each GPU
  serves.
- `<TOTAL_REQUESTS>`: `<GPU_COUNT>` multiplied by `<REQUESTS_PER_GPU>`, as one
  integer. For example, 4 GPUs at 32 requests each give 128.

The flags work as follows:

- `--moe-tp-size 1` keeps all experts on each GPU and
  `--ple-table-layout attn_tp_sharded` the whole PLE table. Without them
  `--data-parallel-size` splits each MoE layer and the PLE table over the
  GPUs: every MoE layer then exchanges tokens between the GPUs, all GPUs step
  together, and `--decode-monokernel` is refused. That layout decodes at 52
  to 77% of the single-GPU rate per GPU; use it only when the weights do not
  fit on one GPU.
- With both flags the ranks share nothing in a forward: each decodes and
  prefills on its own CUDA graphs, and one GPU's prefill does not pause
  another GPU's decode. Every one-GPU flag above applies unchanged,
  `--decode-monokernel` and the draft quantization flags included. Throughput
  per GPU equals a single-GPU server's: DP2 and DP4 on MI350X at 16 to 64
  requests per GPU and 400 to 512K tokens of context measure 97% to 101% of
  the single-GPU rate per GPU, the same as one server per GPU (one request
  per GPU: 98% to 102% by decode cycle time).
- `--max-num-seqs` is the server's total. Each GPU serves `<TOTAL_REQUESTS>`
  divided by `<GPU_COUNT>` requests. `--max-cudagraph-capture-size` stays the
  per-GPU count.
- The gateway spreads requests over the GPUs with its default `round_robin`
  policy. Each GPU keeps its own prefix cache. For multi-turn traffic, send
  every turn of a session to one GPU with
  `--policy consistent_hashing --routing-key-headers x-correlation-id`. See
  [Pin a request to an attention-DP rank](../serving/parallelism/split-parallelism.md#pin-a-request-to-an-attention-dp-rank)
  and
  [Full replicas under attention DP](../serving/parallelism/split-parallelism.md#full-replicas-under-attention-dp).
- One TP1 server per GPU behind your own router performs the same; one
  server gives a single endpoint and one process to manage.
