# Model recipes

Choose a model, your hardware, and the features you need to generate a launch
command. Each model's recipe page has the same builder for that model and
explains what is specific to the model.

<RecipeBuilder />

## Use the builder

Every recipe assumes a TokenSpeed installation from
[Getting started](../guides/getting-started.md), access to the checkpoints
that its command names, and `curl` for the verification request.

- The builder offers only the hardware that has a command for the selected
  model.
- Run the **Prepare**, **Launch**, and **Verify** blocks in that order.
  Replace each highlighted `<placeholder>`. To serve a local checkpoint,
  replace the checkpoint ID with its directory.
- The commands are templates. Validate exact model IDs, checkpoint formats,
  and backend choices against the build you deploy.
- For a multi-node configuration, select the node and run its command there.
  Only `--node-rank` differs between the nodes, and only node 0 serves the
  HTTP API.
- The readiness request succeeds with HTTP `200` after the engine registers
  with the gateway. Run it from another terminal on the server host. If you
  changed `--host` or `--port`, or run it from another host, replace
  `127.0.0.1:8000` with the server's address.

To confirm that the model generates a response, send a chat completion.
Replace `<model>` with the launch command's `--served-model-name`, or with the
checkpoint ID if the command sets none:

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 8
  }'
```

## Supported hardware

The builder offers four hardware platforms. A command for one platform also
applies to the GPUs that share its architecture:

| Hardware | Vendor | Also applies to |
| --- | --- | --- |
| GB200 | NVIDIA | B200 (SM100) |
| GB300 | NVIDIA | B300 (SM103) |
| Vera Rubin | NVIDIA | SM107 GPUs |
| MI355X | AMD | MI350X (gfx950) |

Each configuration states the GPU count and layout that its command expects.
A GB200, GB300, or Vera Rubin tray has 4 GPUs, and a B200 or B300 node has 8.
So 2 GB200 trays × 4 GPUs and 1 B200 node × 8 GPUs both use 8 GPUs, but the
trays take one launch command each, with the distributed-launch flags. Recipes for other hardware, such as
[Kimi K3 on Hopper](../guides/kimi-k3-hopper-pd.md) and
[Qwen3-0.6B on Ascend NPU](qwen3.md#qwen3-06b-on-ascend-npu), are fixed
procedures on their own pages.

## All recipes

<!-- Published model cards link to the <a id> anchors below and to #beam (the
Beam heading). Keep them when you edit this list. -->

### Amazon Ergo

[Serve Ergo with BF16 or MXFP4 routed experts and an optional DSpark drafter](ergo.md).

### Beam

[Serve Beam on NVIDIA or AMD](beam.md): Choose a checkpoint quantization, hardware topology, and optional DFlash2 drafting.

### DeepSeek

- [Serve DeepSeek-V4.1-Flash](deepseek-v4-1-flash.md): Tune MoE, speculative decoding, and Engram tables for your deployment.
- [Configure adaptive DSpark verification for DeepSeek-V4.1](../guides/dsv41-adaptive-dspark.md): Estimate startup costs and verify runtime behavior for a supported DSpark deployment.

### GLM

- <a id="glm-5-3"></a>[Serve GLM-5.3 on NVIDIA or AMD](glm-5-3.md): Enable MTP from the base checkpoint.
- <a id="glm-5-3-flash"></a>[Serve GLM-5.3-Flash](glm-5-3-flash.md): Configure KDA/DSA, MTP, and multimodal serving on NVIDIA or AMD.

### gpt-oss

[Serve gpt-oss-20b or gpt-oss-120b](gpt-oss.md): Scale from one GPU to tensor parallelism or an AMD Gluon Petit MegaMoE deployment.

### Inkling

- <a id="Inkling"></a>[Serve Inkling on NVIDIA or AMD](inkling.md): Set up Docker and launch a four-GPU FP4 configuration with multi-token prediction (MTP).
- <a id="inkling-2"></a><a id="inkling-2-mini"></a>[Serve Inkling 2 Small or Mini](inkling-2.md): Use validated four-GPU configurations and bundled DSpark drafts.

### Kimi

- [Serve Kimi K2.5, K2.6, or K2.7 Code](kimi-k2-5-k2-6.md): Use one NVFP4 configuration for every checkpoint, with an optional DFlash draft.
- <a id="kimi-k3"></a>[Serve Kimi K3 on NVIDIA or AMD](kimi-k3.md): Configure hybrid attention, MoE serving, and speculative decoding for your hardware.
- [Deploy Kimi K3 on Hopper with PD, DeepEP, and DSpark](../guides/kimi-k3-hopper-pd.md): Configure and validate the 64-GPU H200 deployment.
- <a id="kimi-k3-1-pro"></a>[Serve Kimi K3.1 Pro with DSpark](kimi-k3-1-pro.md): Use DSA on NVIDIA Blackwell or AMD gfx950, including multi-node and prefill/decode deployments.

### MiniMax

- [Serve MiniMax-M3 with EAGLE3 or DSpark](minimax-m3.md): Run the NVFP4 checkpoint on four NVIDIA GPUs.
- <a id="minimax-m3-1"></a>[Serve MiniMax-M3.1-Flash with DSpark](minimax-m3-1.md): Run it on four Blackwell GPUs.

### Muse Spark Open

[Serve Muse Spark Open on AMD or NVIDIA](muse-spark-open.md): Use MXFP4 on
MI355X GPUs or NVFP4 on B300 GPUs.

### Nemotron

[Serve Nemotron 3 Super](nemotron-3-super.md): Serve the NVFP4 checkpoint with an FP8 KV cache and optional MTP.

### Qwen

- <a id="qwen3-8"></a>[Serve Qwen3.8](qwen3-8.md): Deploy 2.4T-A95B on two nodes or 27B on one GPU.
- <a id="qwen3-8-flash-next"></a>[Serve Qwen3.8-Flash-Next](qwen3-8-flash-next.md): Configure NVIDIA or AMD serving with MTP and optional PLE and QSA.
- <a id="qwen4-35b-a3b"></a>[Serve Qwen4](qwen4.md): Use FP8 or BF16 weights on NVIDIA, or MXFP4 weights on AMD.

## MI355X agentic configurations

The MI355X commands for GLM-5.3, GLM-5.3-Flash, Kimi K3.1 Pro, Muse Spark
Open, and Qwen3.8-Flash-Next follow the TokenSpeed recipes that
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks) benchmarks for multi-turn agentic traffic with long cached
prefixes. Their **Agentic concurrency** option selects the benchmarked
settings for that many concurrent sessions. The following settings mean the
same in each of them:

- `--max-num-seqs` caps the running requests, and decode graphs are captured
  up to it. A cap below the concurrency queues the extra sessions, which
  lowers TPOT at the cost of time to first token.
- `--sampling-backend triton` samples with per-request `temperature`, `top_p`,
  and `top_k`. Without it, AMD defaults to greedy sampling, which ignores them.
- `GPU_MAX_HW_QUEUES=2` gives each stream priority one hardware queue per
  compute pipe. With ROCm's default of 4, two queues share a pipe, so
  prefill's high-priority side kernels can wait behind the forward's GEMMs.
- `HSA_USERPTR_FOR_PAGED_MEM=0` takes the pinned host KV tier from the amdgpu
  GTT pool instead of registering pageable memory page by page, which can take
  longer than the distributed startup timeout. The pool is about half the
  node's memory, so keep the sum of the GPUs' `--kvstore-size` below it.
- With `--prefill-decode-interval` N, the scheduler runs up to N decode rounds
  after each prefill chunk. `--prefill-decode-min-interval` keeps at least
  that many decode rounds after every chunk, also for a prompt that has waited
  the full interval. `--max-consecutive-prefill-rounds` bounds the
  back-to-back prefill rounds for such a prompt, and with
  `--prefill-interval-min-decoding` M, a prompt waits for the interval only
  while at least M requests are ready to decode. These flags need a
  `tokenspeed-scheduler` release that includes them.
- `--enable-short-prefill-first` admits prompts with less uncached work first.
  `--enable-mixed-batch` runs a prefill chunk in the same forward as the
  running requests' decode step instead of in a separate round that stalls
  them.
- With `--enable-state-checkpoint-in-forward`, the prefill forward that
  crosses a prompt's last prefix-page boundary also writes the recurrent state
  there, so a later turn that resends or extends the prompt resumes from it.
- `--decode-monokernel` runs each decoder layer's decode step as one
  persistent kernel launch while few requests are running.
- With `--stream-interval` N, the server streams tokens to the client N at a
  time.

## NVIDIA agentic configurations

The following NVIDIA commands follow the TokenSpeed recipes that InferenceX
benchmarks for the same agentic traffic:

- DeepSeek-V4.1-Flash on GB200: one tray, and prefill/decode disaggregation
  over trays.
- Kimi K3.1 Pro on GB300: prefill/decode disaggregation over eight trays.
- Qwen3.8-Flash-Next on GB300 and B300: one GPU per replica.

Their **Agentic concurrency** or **Node layout and concurrency** option
selects the benchmarked settings for that many concurrent sessions.
`--max-num-seqs`, `--enable-mixed-batch`, `--prefill-decode-interval`,
`--enable-state-checkpoint-in-forward`, and `--stream-interval` mean the same
as in the [MI355X agentic configurations](#mi355x-agentic-configurations).
The commands also share the following settings:

- `--max-concurrent-requests` on a `ts serve` command goes to the SMG gateway,
  which runs at most that many requests at a time and queues the rest.
- A prefill/decode deployment runs one SMG gateway and headless engines. The
  **Role** option gives the gateway's command and each engine's. An engine
  that spans several trays runs the same command on each of them with its own
  `--node-rank`. With `--disaggregation-layerwise-interval 0`, a prefill engine
  sends a request's KV to its decode engine after the whole prompt. For the
  worker addresses and handshake ports, see
  [Disaggregated serving](../serving/disaggregation.md).
- The two `TOKENSPEED_DISAGGREGATION_*_TIMEOUT` values bound the engines' own
  waits for long prompts behind deep queues.

The commands leave out settings that only the InferenceX harness needs, such
as checkpoint revision pins, metrics listeners, seeds, and its cluster's
cache paths.

## Tuning order

1. Set model ID, trust policy, tokenizer mode, and served model name.
2. Set context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and only then `--max-total-tokens`.
5. Set attention, MoE, and sampling backends explicitly for benchmark runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the model and workload need them.
