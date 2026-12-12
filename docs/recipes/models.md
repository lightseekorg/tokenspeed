# Model recipes

Choose a model, your hardware, and the features you need to generate a launch
command. Hardware without a command for the selected model is unavailable.
Each model's recipe page has the same builder for that model and explains the
configuration and its tuning options.

<RecipeBuilder />

The commands are templates. Validate exact model IDs, checkpoint formats, and
backend choices against the build you deploy.

## Supported hardware

The builder offers four hardware platforms. A command for one platform also
applies to the GPUs that share its architecture:

| Hardware | Vendor | Also applies to |
| --- | --- | --- |
| GB200 | NVIDIA | B200 (SM100) |
| GB300 | NVIDIA | B300 (SM103) |
| Vera Rubin | NVIDIA | SM107 GPUs |
| MI355X | AMD | MI350X (gfx950) |

Each configuration states the GPU count and node layout that its command
expects. Recipes for other hardware, such as
[Kimi K3 on Hopper](../guides/kimi-k3-hopper-pd.md) and
[Qwen3-0.6B on Ascend NPU](qwen3.md#qwen3-06b-on-ascend-npu), are fixed
procedures on their own pages.

## All recipes

<!-- Published model cards link to the <a id> anchors below and to #beam (the
Beam heading). Keep them when you edit this list. -->

### Amazon Ergo

[Serve Ergo with BF16 or MXFP4 routed experts and an optional DSpark drafter](ergo.md).

### Muse Spark Open

[Serve Muse Spark Open on AMD or NVIDIA](muse-spark-open.md): Use MXFP4 on
MI355X GPUs or NVFP4 on B300 GPUs.

### Inkling

- <a id="Inkling"></a>[Serve Inkling on NVIDIA or AMD](inkling.md): Set up Docker and launch a four-GPU FP4 configuration with multi-token prediction (MTP).
- <a id="inkling-2"></a><a id="inkling-2-mini"></a>[Serve Inkling 2 Small or Mini](inkling-2.md): Use validated four-GPU configurations and bundled DSpark drafts.

### MiniMax

- [Serve MiniMax M3 with EAGLE3 or DSpark](minimax-m3.md): Run the NVFP4 checkpoint on four NVIDIA GPUs.
- <a id="minimax-m3-1"></a>[Serve MiniMax M3.1](minimax-m3-1.md): Serve M3.1 Flash with DSpark on four Blackwell GPUs or the target alone on four/eight AMD MI350X/MI355X GPUs.

### Kimi

- [Serve Kimi K2.5 or K2.6](kimi-k2-5-k2-6.md): Configure NVFP4, long context, reasoning and tool parsers, and optional DFlash for K2.6.
- <a id="kimi-k3"></a>[Serve Kimi K3 on NVIDIA or AMD](kimi-k3.md): Configure hybrid attention, MoE serving, and speculative decoding for your hardware.
- [Deploy Kimi K3 on Hopper with PD, DeepEP, and DSpark](../guides/kimi-k3-hopper-pd.md): Configure and validate the 64-GPU H200 deployment.
- <a id="kimi-k3-1-pro"></a>[Serve Kimi K3.1 Pro with DSpark](kimi-k3-1-pro.md): Use DSA on NVIDIA Blackwell or AMD gfx950, including multi-node NVIDIA deployments.

### GLM

- [Serve GLM5 or GLM5.2](glm5-glm5-2.md): Run FP8 checkpoints with tensor and expert parallelism.
- <a id="glm-5-3"></a>[Serve GLM 5.3 on NVIDIA or AMD](glm-5-3.md): Enable MTP from the base checkpoint.
- <a id="glm-5-3-flash"></a>[Serve GLM 5.3 Flash](glm-5-3-flash.md): Configure KDA/DSA, MTP, and multimodal serving on NVIDIA or AMD.

### Qwen

- [Serve Qwen3 dense or Qwen3 30B-A3B](qwen3.md): Choose the Ascend NPU recipe for Qwen3-0.6B or MoE with expert parallelism for 30B-A3B.
- <a id="qwen3-8"></a>[Serve Qwen3.8](qwen3-8.md): Deploy 2.4T-A95B on two nodes or 27B on one GPU.
- <a id="qwen4-35b-a3b"></a>[Serve Qwen4](qwen4.md): Use FP8 or BF16 weights on NVIDIA, or MXFP4 weights on AMD.
- <a id="qwen3-8-flash-next"></a>[Serve Qwen3.8 Flash Next](qwen3-8-flash-next.md): Configure NVIDIA or AMD serving with MTP and optional PLE and QSA.

### DeepSeek

- [Serve DeepSeek V4.1-Flash](deepseek-v4-1-flash.md): Tune MoE, speculative decoding, and Engram tables for your deployment.
- [Configure adaptive DSpark verification for DeepSeek V4.1](../guides/dsv41-adaptive-dspark.md): Estimate startup costs and verify runtime behavior for a supported DSpark deployment.

### GPT-OSS

[Serve GPT-OSS 20B or 120B](gpt-oss.md): Scale from one GPU to tensor parallelism or an AMD Gluon Petit MegaMoE deployment.

### Nemotron

[Serve Nemotron-3 Super](nemotron-3-super.md): Serve the NVFP4 checkpoint with an FP8 KV cache and optional MTP.

### Beam

[Serve Beam on NVIDIA or AMD](beam.md): Choose a checkpoint quantization, hardware topology, and optional DFlash2 drafting.

## Tuning order

1. Set model ID, trust policy, tokenizer mode, and served model name.
2. Set context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and only then `--max-total-tokens`.
5. Set attention, MoE, and sampling backends explicitly for benchmark runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the model and workload need them.
