# Model recipes

Choose a model, your hardware, and the features you need to generate a launch
command. Each command starts from a validated configuration in the model's
recipe page, which also explains the configuration and its tuning options.

<RecipeBuilder />

The commands are templates. Validate exact model IDs, checkpoint formats, and
backend choices against the build you deploy.

## All recipes

### Muse Spark Open

<a id="mi355x-mxfp4"></a><a id="blackwell-nvfp4"></a>[Serve Muse Spark Open on AMD or NVIDIA](muse-spark-open.md) with MXFP4 on
MI355X GPUs or NVFP4 on B300 GPUs.

### Inkling

- <a id="Inkling"></a><a id="docker"></a><a id="launch-command"></a>[Serve Inkling on NVIDIA or AMD](inkling.md): Set up Docker and launch a four-GPU FP4 configuration with multi-token prediction (MTP).
- <a id="inkling-2"></a><a id="inkling-2-mini"></a>[Serve Inkling 2 Small or Mini](inkling-2.md): Use validated four-GPU configurations and bundled DSpark drafts.

### MiniMax

- <a id="minimax-m3"></a><a id="eagle3-draft"></a><a id="dspark-draft"></a>[Serve MiniMax M3 with EAGLE3 or DSpark](minimax-m3.md): Run the NVFP4 checkpoint on four NVIDIA GPUs.
- <a id="minimax-m3-1"></a>[Serve MiniMax M3.1 with DSpark](minimax-m3-1.md): Serve M3.1 Flash on four Blackwell GPUs.

### Kimi

- <a id="kimi-k25-k26"></a><a id="kimi-k2-5-k2-6"></a>[Serve Kimi K2.5 or K2.6](kimi-k2-5-k2-6.md): Configure NVFP4, long context, reasoning and tool parsers, and optional DFlash for K2.6.
- <a id="kimi-k3"></a><a id="nvidia"></a><a id="amd"></a>[Serve Kimi K3 on NVIDIA or AMD](kimi-k3.md): Configure hybrid attention, MoE serving, and speculative decoding for your hardware.
- [Deploy Kimi K3 on Hopper with PD, DeepEP, and DSpark](../guides/kimi-k3-hopper-pd.md): Configure and validate the 64-GPU H200 deployment.
- <a id="kimi-k3-1-pro"></a><a id="nvidia-1"></a><a id="amd-1"></a>[Serve Kimi K3.1 Pro with DSpark](kimi-k3-1-pro.md): Use DSA on NVIDIA Blackwell or AMD gfx950, including multi-node NVIDIA deployments.

### GLM

- <a id="glm5-glm52"></a><a id="glm5-glm5-2"></a>[Serve GLM5 or GLM5.2](glm5-glm5-2.md): Run FP8 checkpoints with tensor and expert parallelism.
- <a id="glm-53"></a><a id="glm-5-3"></a><a id="nvidia-2"></a><a id="amd-2"></a>[Serve GLM 5.3 on NVIDIA or AMD](glm-5-3.md): Enable MTP from the base checkpoint.
- <a id="glm-53-flash"></a><a id="glm-5-3-flash"></a><a id="nvidia-3"></a><a id="amd-3"></a>[Serve GLM 5.3 Flash](glm-5-3-flash.md): Configure KDA/DSA, MTP, and multimodal serving on NVIDIA or AMD.

### Qwen

- <a id="qwen3-dense-qwen3-30b-a3b"></a><a id="qwen3-06b-on-ascend-npu"></a><a id="qwen3-0-6b-on-ascend-npu"></a>[Serve Qwen3 dense or Qwen3 30B-A3B](qwen3.md): Choose the Ascend NPU recipe for Qwen3-0.6B or MoE with expert parallelism for 30B-A3B.
- <a id="qwen38"></a><a id="qwen3-8"></a><a id="qwen3-8-2-4t-a95b"></a><a id="tp16"></a><a id="tp8-dp2-ep16-deepep"></a><a id="choosing-a-layout"></a><a id="qwen3-8-27b"></a>[Serve Qwen3.8](qwen3-8.md): Deploy 2.4T-A95B on two nodes or 27B on one GPU.
- <a id="qwen4"></a><a id="qwen4-35b-a3b"></a><a id="fp8-weights"></a><a id="bf16-weights"></a><a id="amd-4"></a>[Serve Qwen4](qwen4.md): Use FP8 or BF16 weights on NVIDIA, or MXFP4 weights on AMD.
- <a id="qwen38-flash-next"></a><a id="qwen3-8-flash-next"></a><a id="nvidia-4"></a><a id="amd-5"></a><a id="one-gpu"></a><a id="two-gpus"></a><a id="optional-hf-overrides"></a><a id="optional-ple-hot-cache"></a><a id="flatkv-cache"></a>[Serve Qwen3.8 Flash Next](qwen3-8-flash-next.md): Configure NVIDIA or AMD serving with MTP and optional PLE and QSA.

<a id="other-model-families"></a>

### DeepSeek

- <a id="deepseek-v41-flash"></a><a id="deepseek-v4-1-flash"></a><a id="gb300-slurm-1p1d-ci"></a>[Serve DeepSeek V4.1-Flash](deepseek-v4-1-flash.md): Tune MoE, speculative decoding, and Engram tables for your deployment.
- [Configure adaptive DSpark verification for DeepSeek V4.1](../guides/dsv41-adaptive-dspark.md): Estimate startup costs and verify runtime behavior for a supported DSpark deployment.

### GPT-OSS

<a id="gpt-oss-20b-120b"></a><a id="gluon-petit-megamoe-on-amd-cdna4"></a>[Serve GPT-OSS 20B or 120B](gpt-oss.md): Scale from one GPU to tensor parallelism or an AMD Gluon Petit MegaMoE deployment.

### Nemotron

<a id="nemotron-3-super"></a>[Serve Nemotron-3 Super](nemotron-3-super.md): Serve the NVFP4 checkpoint with an FP8 KV cache and optional MTP.

### Beam

<a id="amd-gfx950"></a>[Serve Beam on NVIDIA or AMD](beam.md): Choose a checkpoint quantization, hardware topology, and optional DFlash2 drafting.

## Tuning order

1. Set model ID, trust policy, tokenizer mode, and served model name.
2. Set context length and KV cache dtype.
3. Set tensor, data, and expert parallelism to match the node topology.
4. Set scheduler budgets: `--chunked-prefill-size`, `--max-num-seqs`, and only then `--max-total-tokens`.
5. Set attention, MoE, and sampling backends explicitly for benchmark runs.
6. Add reasoning, tool-call, grammar, or speculative decoding only when the model and workload need them.
