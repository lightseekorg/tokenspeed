# GLM-5.3-Flash

This recipe serves GLM-5.3-Flash on NVIDIA or AMD GPUs. TokenSpeed configures
the Kimi Delta Attention (KDA) and DeepSeek Sparse Attention (DSA) backends
automatically and runs multi-token prediction (MTP) from the base checkpoint.
On platforms without DeepGEMM, the four-stream manifold hyper-connections
(mHC) use a portable Triton path.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one of the following hardware and checkpoint configurations:
  - NVIDIA: eight GPUs and access to `zai-org/GLM-5.3-Flash`.
  - AMD: four MI355X GPUs and access to the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4)
    or `zai-org/GLM-5.3-Flash`.
- To serve multimodal requests, install `ffmpeg`. The builder prints the
  installation command.

## Launch the server

Select your hardware, and turn on **Multimodal requests** if you serve images,
audio, or video. On MI355X, also select the checkpoint and the concurrency of
your agentic workload.

<RecipeBuilder :models="['glm-5-3-flash']" />

On MI355X, with **Multimodal requests** off, `--language-model-only` skips
loading the vision encoder.

## Serve on AMD GPUs

The AMD Quark checkpoint mixes MXFP4 and block-FP8 layers, and its MXFP4
routed experts run the clamped SwiGLU on the gfx950 Gluon kernel. The base
`zai-org/GLM-5.3-Flash` checkpoint serves its FP8 block-scale weights as they
ship. Both run on four GPUs with expert parallelism disabled and the full
1,048,576-token context.

The commands are [agentic configurations](models.md#agentic-configurations)
from the InferenceX GLM-5.3-Flash recipes
([MXFP4](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/tokenspeed/mi355x-fp4/agentx),
[FP8](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/tokenspeed/mi355x-fp8/agentx)).
The selected concurrency sets the following:

- `--max-num-seqs` is twice the concurrency, because sub-agent branches put
  more requests in flight than the session count.
- MTP drafts per step: five up to a concurrency of 8, four at 16, and three
  from 24. Each draft adds a verify row per request to every decode step, so
  deeper drafting pays off only while decode batches are small.
- Mixed batches from a concurrency of 8.
- No host KV cache, except with the FP8 checkpoint at a concurrency of 40 or
  48, where `--kvstore-size 160` keeps evicted prefixes in 160 GB of pinned
  host memory per GPU.
