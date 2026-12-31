# Model recipes

Choose a model, your hardware, and the features you need to generate a launch
command. Each model's recipe page explains what is specific to the model, and
most have the same builder for that model.

<RecipeBuilder default-model="deepseek-v4-1-flash" />

## Use the builder

Every recipe assumes a TokenSpeed installation from
[Get started with TokenSpeed](../guides/getting-started.md), access to the checkpoints
that its command names, and `curl` for the verification requests.

- The builder offers only the hardware that has a command for the selected
  model.
- Run the **Prepare**, **Launch**, and **Verify** blocks in that order.
  Replace each highlighted `<placeholder>`. To serve a local checkpoint,
  replace the checkpoint ID with its directory.
- The commands are templates. Validate exact model IDs, checkpoint formats,
  and backend choices against the build you deploy.
- The first start on a machine autotunes kernels and can take much longer
  than later starts, which reuse the saved results.
- The readiness request succeeds with HTTP `200` after the engine registers
  with the gateway. Run it from another terminal on the server host. If you
  changed `--host` or `--port`, or run it from another host, replace
  `127.0.0.1:8000` with the server's address.

To confirm that the model generates a response, send a chat completion.
Replace `<model>` with the launch command's `--served-model-name`, or with the
checkpoint ID or directory if the command sets none:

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
A GB200, GB300, or Vera Rubin tray has four GPUs, and a B200 or B300 node has
eight. For example, two GB200 trays and one B200 node both provide eight GPUs,
but each tray runs its own launch command with the distributed-launch flags.

Other hardware has fixed procedures instead of builder commands:
[Kimi K3 on Hopper](kimi-k3.md#deploy-on-hopper-with-pd-deepep-and-dspark)
and [Qwen3-0.6B on Ascend NPU](../guides/getting-started.md#ascend-npu).

## Multi-node deployments

A command that spans several trays or nodes runs once on each of them:

- Select each node in the builder and run its command on that node. Only
  `--node-rank` differs between the commands.
- Every node points `--dist-init-addr` at node 0. Replace the host
  placeholder, such as `<node0-host>` or `<first-node>`, with node 0's
  hostname or IP address, and `<port>` with a free port on it. Use the same
  values on every node.
- Only node 0 serves the HTTP API, so send the verification requests to
  node 0.

For the parallelism rules, see
[Multi-node](../serving/parallelism.md#multi-node).

## Prefill/decode deployments

A prefill/decode (PD) configuration runs one SMG gateway and headless prefill
and decode engines. KV pages move from the prefill engines to the decode
engines over RDMA with Mooncake. To start one, follow these steps:

1. On the gateway host, select the **Gateway** role and run its command. It
   registers one `--prefill` URL per prefill engine and one `--decode` URL
   per decode engine.
2. On each prefill node, select the prefill role and run its command.
3. On each decode node, select the decode role and run its command.
4. On the gateway host, run the readiness request.

An engine that spans several trays runs the same command on each of them,
with its own `--node-rank`. With `--disaggregation-layerwise-interval 0`, a
prefill engine sends a request's KV to its decode engine after the whole
prompt. The two `TOKENSPEED_DISAGGREGATION_*_TIMEOUT` values bound the
engines' own waits for long prompts behind deep queues. For worker addresses,
handshake ports, and transport requirements, see
[Disaggregated serving](../serving/disaggregation.md) and
[PD transport](../configuration/pd-transport.md).

## Agentic configurations

Some commands follow the TokenSpeed recipes that
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks)
benchmarks for multi-turn agentic traffic with long cached prefixes:

- On MI355X: GLM-5.3, GLM-5.3-Flash, Kimi K3.1 Pro, Muse Spark Open, and
  Qwen3.8-Flash-Next.
- On GB200: DeepSeek-V4.1-Flash, on one tray and with PD over trays.
- On GB300: Kimi K3.1 Pro, with PD over trays.
- On GB300 and B300: Qwen3.8-Flash-Next, with one GPU per replica.

Their **Agentic concurrency** or **Node layout and concurrency** option
selects the benchmarked settings for that many concurrent sessions. The NVIDIA
commands leave out settings that only the InferenceX harness needs, such as
checkpoint revision pins, metrics listeners, seeds, and its cluster's cache
paths.

### Shared settings

The following settings mean the same in every agentic configuration:

- `--max-num-seqs` caps the running requests, and decode graphs are captured
  up to it. A cap below the concurrency queues the extra sessions, which
  lowers time per output token (TPOT) at the cost of time to first token
  (TTFT).
- `--max-concurrent-requests` on a `ts serve` command goes to the SMG gateway,
  which runs at most that many requests at a time and queues the rest.
- With `--prefill-decode-interval` N, the scheduler runs up to N decode rounds
  after each prefill chunk. `--prefill-decode-min-interval` keeps at least
  that many decode rounds after every chunk, also for a prompt that has waited
  the full interval. `--max-consecutive-prefill-rounds` bounds the
  back-to-back prefill rounds for such a prompt, and with
  `--prefill-interval-min-decoding` M, a prompt waits for the interval only
  while at least M requests are ready to decode. These flags need a
  `tokenspeed-engine` release that includes them.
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

### AMD settings

Where an MI355X command sets the following settings, they mean the same:

- `--sampling-backend triton` samples with per-request `temperature`, `top_p`,
  and `top_k`. Without it, AMD defaults to greedy sampling, which ignores them.
- `GPU_MAX_HW_QUEUES=2` gives each stream priority one hardware queue per
  compute pipe. With ROCm's default of 4, two queues share a pipe, so
  prefill's high-priority side kernels can wait behind the forward's GEMMs.
- `HSA_USERPTR_FOR_PAGED_MEM=0` takes the pinned host KV cache from the amdgpu
  GTT pool instead of registering pageable memory page by page, which can take
  longer than the distributed startup timeout. GTT pages never move, so the
  kernel's compaction cannot suspend the GPU queues to revalidate them (see
  [pinned-memory registration](../configuration/scheduler-memory.md#pinned-memory-registration)).
  The pool is about half the node's memory, so keep the sum of the GPUs'
  `--kvstore-size` below it: with the variable set, the default
  `--host-pinned-memory auto` keeps that placement and checks nothing. To have
  startup check the pools, replace the variable with
  `--host-pinned-memory gtt`, which takes the same pool and stops startup when
  the pools do not fit. Without the variable, `auto` takes GTT memory where
  the Host pools fit in it and registers them where they do not, on hosts that
  meet its conditions.

## All recipes

<!-- Published model cards link to the <a id> anchors below and to #beam (the
Beam heading). Keep them when you edit this list. -->

### Amazon Ergo

- [Amazon Ergo](ergo.md): Serve BF16 or MXFP4 routed experts with an optional
  DSpark drafter.

### Beam

- [Beam](beam.md): Serve BF16, FP8, or NVFP4 checkpoints on NVIDIA or AMD with
  an optional DFlash2 drafter.

### DeepSeek

- [DeepSeek-V4.1-Flash](deepseek-v4-1-flash.md): Serve on NVIDIA or AMD, with
  agentic and PD configurations on GB200, DSpark, and shared Engram tables.

### GLM

- <a id="glm-5-3"></a>[GLM-5.3](glm-5-3.md): Serve on NVIDIA or AMD with MTP
  from the base checkpoint.
- <a id="glm-5-3-flash"></a>[GLM-5.3-Flash](glm-5-3-flash.md): Serve on NVIDIA
  or AMD with MTP and optional multimodal requests.
- <a id="glm-5-4"></a>[GLM-5.4](glm-5-4.md): Serve the MXFP8 checkpoint
  with native MTP on four B300 GPUs using attention DP4 and MegaMoE EP4,
  or on eight AMD GPUs.

### gpt-oss

- [gpt-oss-20b and gpt-oss-120b](gpt-oss.md): Scale from one GPU to tensor
  parallelism or an AMD Gluon Petit MegaMoE deployment.

### Inkling

- <a id="Inkling"></a>[Inkling](inkling.md): Serve the FP4 checkpoints on four
  NVIDIA or AMD GPUs with MTP.
- <a id="inkling-2"></a><a id="inkling-2-mini"></a>[Inkling 2](inkling-2.md):
  Serve Inkling 2 Small or Mini on four GPUs with the bundled DSpark draft.

### Kimi

- [Kimi K2.5, K2.6, and K2.7 Code](kimi-k2-5-k2-6.md): Serve every checkpoint
  with one NVFP4 configuration and an optional DFlash draft.
- <a id="kimi-k3"></a>[Kimi K3](kimi-k3.md): Serve on NVIDIA or AMD with
  optional speculative decoding.
- <a id="kimi-k3-1-pro"></a>[Kimi K3.1 Pro](kimi-k3-1-pro.md): Serve on NVIDIA
  Blackwell or AMD gfx950 with DSpark, including multi-node and PD
  deployments.

### MiniMax

- [MiniMax-M3](minimax-m3.md): Serve the NVFP4 checkpoint on four NVIDIA GPUs
  with an EAGLE3 or DSpark draft.
- <a id="minimax-m3-1"></a>[MiniMax-M3.1-Flash](minimax-m3-1.md): Serve on
  four Blackwell GPUs with the bundled DSpark draft.

### Muse Spark Open

- [Muse Spark Open](muse-spark-open.md): Serve MXFP4 on MI355X GPUs or NVFP4
  on B300 GPUs.

### Nemotron

- [Nemotron 3 Super](nemotron-3-super.md): Serve the NVFP4 checkpoint on one
  GPU with an FP8 KV cache and optional MTP.

### Qwen

- <a id="qwen3-8"></a>[Qwen3.8](qwen3-8.md): Serve 2.4T-A95B on two nodes or
  27B on one GPU.
- <a id="qwen3-8-flash-next"></a>[Qwen3.8-Flash-Next](qwen3-8-flash-next.md):
  Serve on NVIDIA or AMD with MTP and optional PLE and QSA.
- <a id="qwen4-35b-a3b"></a>[Qwen4](qwen4.md): Serve FP8 or BF16 weights on
  NVIDIA, or MXFP4 weights on AMD.

## Tune a configuration

To adapt a command to your deployment, change its settings in the following
order:

1. Set the model ID, trust policy, and served model name.
2. Set the context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set the scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and
   only then `--max-total-tokens`.
5. Set the attention, MoE, and sampling backends explicitly for benchmark
   runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the
   model and workload need them.
