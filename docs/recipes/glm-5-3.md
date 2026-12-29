# GLM-5.3

This recipe serves GLM-5.3 with multi-token prediction (MTP) on NVIDIA or AMD
GPUs. GLM-5.3 follows the GLM-5.2 DeepSeek Sparse Attention (DSA) serving
path. Its base checkpoint includes the NextN draft layer, so MTP doesn't need
a separate draft checkpoint.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one of the following hardware and checkpoint configurations:
  - NVIDIA: eight GPUs of one supported platform and access to
    `zai-org/GLM-5.3`.
  - AMD: four or eight MI355X GPUs and access to the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8).

## Launch the server

Select your hardware. On MI355X, also select the GPU count and the concurrency
of your agentic workload.

<RecipeBuilder :models="['glm-5-3']" />

## Serve on AMD GPUs

The AMD Quark MXFP4 checkpoint stores the MLPs and experts in MXFP4 and the
attention projections in block FP8. TokenSpeed serves it as it ships, with
expert parallelism disabled (the default), the full 1,048,576-token
context, and no host KV cache.

The commands are [agentic configurations](models.md#agentic-configurations)
from the
[InferenceX GLM-5.3 recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/tokenspeed/mi355x-fp4/agentx).
`--max-num-seqs` is twice the selected concurrency, because sub-agent
branches put more requests in flight than the session count. The GPU count
sets the rest:

- **Four GPUs**, for a concurrency of 4 to 16: three MTP drafts per step.
  `--prefill-graph-max-tokens 2048` replays captured graphs for prefill chunks
  of up to 2,048 tokens. With `--allreduce-quantization int8` and
  `--comm-fusion-max-num-tokens 256`, fused all-reduces of more than 256 rows,
  which are prefill chunks, send INT8 codes with an FP32 scale per 32
  elements. Forwards of up to 256 rows, including every decode step, keep the
  exact fused all-reduce.
- **Eight GPUs**, for a concurrency of 1 to 4: five MTP drafts per step, with
  the default prefill graphs up to the 8,192-token chunk and exact
  all-reduces.
